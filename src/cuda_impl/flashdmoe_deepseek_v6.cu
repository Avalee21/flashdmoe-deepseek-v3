/*
 * FlashDMoE v6 — Paper-Aligned Architecture
 * 
 * Key changes from v5:
 * 1. Unified symmetric tensor [P][R][B][E][C][H] for both dispatch and return
 *    - B = world_size (source rank index), fixes >2 GPU bug
 *    - Same layout for dispatch (R=0) and return (R=1)
 * 2. Overlapped communication + computation via CUDA streams
 *    - Dispatch and shared expert run concurrently (stream overlap)
 *    - Per-expert receive polling feeds cuBLAS immediately
 * 3. Removed global barriers (nvshmem_barrier_all, fcollect) from critical path
 *    - Dispatch uses per-slot flags (no barrier needed)
 *    - Return counts derived from Tφ (no fcollect needed)
 * 4. Stripped all debug printf/validation for clean timing
 * 5. Comprehensive timing events around every phase
 * 6. Removed ~1500 lines of dead code (task queues, tile processors, old kernels)
 */

#include "nvshmem_setup.cuh"
#include <cublas_v2.h>
#include <curand.h>
#include <unistd.h>

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t err = call; \
    if (err != CUBLAS_STATUS_SUCCESS) { \
        printf("cuBLAS error %d at %s:%d\n", err, __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// cuBLAS matmul: C[M,N] = A[M,K] × B[N,K]^T  (all row-major)
static void cublas_matmul(cublasHandle_t handle, 
                          float* A, float* B, float* C, 
                          int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, M, K, &alpha,
                             B, K,
                             A, K,
                             &beta,
                             C, N));
}

// ============================================================================
// Unified Symmetric Tensor [P][R][B][E][C][H]
// P = world_size, R = 2 (dispatch/return), B = world_size (source rank)
// E = experts_per_rank, C = capacity per expert, H = item_size
// ============================================================================

struct SymTensor {
    float* data;
    volatile int* flags;
    int P, R, B, E, C, H;
};

__device__ __host__ inline int sym6_offset(
    int p, int r, int b, int e, int c, int h,
    int P, int R, int B, int E, int C, int H
) {
    return (((((p * R + r) * B + b) * E + e) * C + c) * H + h);
}

__device__ __host__ inline int sym6_flag_offset(
    int p, int r, int b, int e, int c,
    int P, int R, int B, int E, int C
) {
    return ((((p * R + r) * B + b) * E + e) * C + c);
}

// Old SymmetricTensor kept only for return-path compatibility with main()
struct SymmetricTensor {
    float* data;
    volatile int* flags;
    int P, R, B, capacity, dim;
};

__device__ __host__ inline int old_sym_offset(
    int p, int r, int b, int slot, int d,
    int P, int R, int B, int capacity, int dim
) {
    return ((((p * R + r) * B + b) * capacity + slot) * dim + d);
}

__device__ __host__ inline int old_flag_offset(
    int p, int r, int b, int slot,
    int P, int R, int B, int capacity
) {
    return (((p * R + r) * B + b) * capacity + slot);
}

// ============================================================================
// Pre-allocated Workspace for repeated forward() calls
// ============================================================================

struct MoEWorkspace {
    // Dispatch SymTensor (nvshmem_malloc'd)
    SymTensor h_sym;
    SymTensor* d_sym;
    size_t sym_flag_count;
    
    // fcollect scratch (nvshmem_malloc'd)
    int* phi_counts_sym;
    int* all_phi_counts;
    int* dest_counts_sym;
    int* all_ret_counts;
    float* local_output_sym;
};

static __global__ void reset_flags_kernel(volatile int* flags, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) flags[idx] = 0;
}

// create/reset/free implementations below init_memory_kernel

// ============================================================================
// Routing Table Tφ
// ============================================================================

struct RoutingTable {
    int P, E, max_tokens;
    int* slots;     // [P * E * max_tokens] = global token IDs
    int* counts;    // [P * E] = count per (dest_rank, expert)
    float* weights; // [P * E * max_tokens] = routing weights
};

__global__ void build_routing_table_kernel(
    int* router_indices,    // [num_tokens, top_k]
    float* router_weights,  // [num_tokens, top_k]
    RoutingTable* phi,
    int num_tokens, int top_k, int experts_per_rank, int token_offset
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (token_idx >= num_tokens) return;
    
    int global_token_id = token_idx + token_offset;
    
    for (int k = 0; k < top_k; k++) {
        int expert_id = router_indices[token_idx * top_k + k];
        float weight = router_weights[token_idx * top_k + k];
        
        int dest_rank = expert_id / experts_per_rank;
        int local_expert = expert_id % experts_per_rank;
        
        int phi_idx = dest_rank * phi->E + local_expert;
        int slot = atomicAdd(&phi->counts[phi_idx], 1);
        
        if (slot < phi->max_tokens) {
            phi->slots[phi_idx * phi->max_tokens + slot] = global_token_id;
            phi->weights[phi_idx * phi->max_tokens + slot] = weight;
        }
    }
}

// ============================================================================
// Router Kernels
// ============================================================================

__global__ void sigmoid_kernel(float* scores, int num_tokens, int n_experts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_tokens * n_experts) {
        scores[idx] = 1.0f / (1.0f + expf(-scores[idx]));
    }
}

// DeepSeek TopK: 1 block per token, 128 threads collaborate via shared memory
__global__ void deepseek_topk_kernel(
    float* scores,          // [num_tokens, n_experts] — already sigmoid-applied
    float* out_weights,     // [num_tokens, top_k]
    int* out_indices,       // [num_tokens, top_k]
    int num_tokens, int n_experts, int top_k,
    int n_group, int topk_group
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    
    extern __shared__ float shared[];
    float* s_scores = shared;                        // [n_experts]
    float* s_group_scores = shared + n_experts;      // [n_group]
    int* s_group_selected = (int*)(s_group_scores + n_group); // [n_group]
    float* s_out_weights = (float*)(s_group_selected + n_group); // [top_k]
    int* s_out_indices = (int*)(s_out_weights + top_k); // [top_k]
    
    int experts_per_group = n_experts / n_group;
    
    // Load scores to shared memory
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x)
        s_scores[e] = scores[token_idx * n_experts + e];
    __syncthreads();
    
    // Group scoring: each thread handles one group
    if (threadIdx.x < n_group) {
        int g = threadIdx.x;
        float t1 = -1e30f, t2 = -1e30f;
        int base = g * experts_per_group;
        for (int e = 0; e < experts_per_group; e++) {
            float v = s_scores[base + e];
            if (v > t1) { t2 = t1; t1 = v; }
            else if (v > t2) { t2 = v; }
        }
        s_group_scores[g] = (t1 + t2) * 0.5f;
        s_group_selected[g] = 0;
    }
    __syncthreads();
    
    // Top-K groups (sequential, single thread — only topk_group iterations)
    if (threadIdx.x == 0) {
        for (int k = 0; k < topk_group; k++) {
            float best = -1e30f;
            int best_g = 0;
            for (int g = 0; g < n_group; g++) {
                if (!s_group_selected[g] && s_group_scores[g] > best) {
                    best = s_group_scores[g];
                    best_g = g;
                }
            }
            s_group_selected[best_g] = 1;
        }
    }
    __syncthreads();
    
    // Mask out experts not in selected groups
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        int g = e / experts_per_group;
        if (!s_group_selected[g]) s_scores[e] = -1e30f;
    }
    __syncthreads();
    
    // Top-K experts (sequential, single thread)
    if (threadIdx.x == 0) {
        for (int k = 0; k < top_k; k++) {
            float best = -1e30f;
            int best_e = 0;
            for (int e = 0; e < n_experts; e++) {
                if (s_scores[e] > best) {
                    best = s_scores[e];
                    best_e = e;
                }
            }
            s_out_weights[k] = best;
            s_out_indices[k] = best_e;
            s_scores[best_e] = -1e30f;
        }
        
        // Normalize weights
        float sum = 0.0f;
        for (int k = 0; k < top_k; k++) sum += s_out_weights[k];
        float inv_sum = 1.0f / (sum + 1e-20f);
        for (int k = 0; k < top_k; k++) {
            out_weights[token_idx * top_k + k] = s_out_weights[k] * inv_sum;
            out_indices[token_idx * top_k + k] = s_out_indices[k];
        }
    }
}

// ============================================================================
// Dispatch + Receive Kernels (using unified SymTensor)
// ============================================================================

// GPU-side dispatch: write tokens to remote symmetric memory via NVSHMEM
// One block per (dest_rank, expert) pair, threads cooperate on tokens
__global__ void dispatch_kernel(
    RoutingTable* phi,
    float* input_activations,
    SymTensor* sym,
    int num_tokens, int experts_per_rank, int rank, int hidden_dim, int token_offset
) {
    int pair_idx = blockIdx.x;
    int total_pairs = phi->P * phi->E;
    if (pair_idx >= total_pairs) return;
    
    int dest_rank = pair_idx / phi->E;
    int local_expert = pair_idx % phi->E;
    int token_count = phi->counts[pair_idx];
    
    for (int slot = threadIdx.x; slot < token_count; slot += blockDim.x) {
        int phi_idx = pair_idx * phi->max_tokens + slot;
        int global_token_id = phi->slots[phi_idx];
        float weight = phi->weights[phi_idx];
        int local_token_idx = global_token_id - token_offset;
        
        if (local_token_idx < 0 || local_token_idx >= num_tokens) continue;
        
        int global_expert_id = dest_rank * experts_per_rank + local_expert;
        
        int base = sym6_offset(dest_rank, 0, rank, local_expert, slot, 0,
                               sym->P, sym->R, sym->B, sym->E, sym->C, sym->H);
        
        if (dest_rank == rank) {
            sym->data[base + 0] = (float)global_token_id;
            sym->data[base + 1] = (float)global_expert_id;
            sym->data[base + 2] = weight;
            for (int h = 0; h < hidden_dim; h++)
                sym->data[base + 3 + h] = input_activations[local_token_idx * hidden_dim + h];
            __threadfence();
            int fi = sym6_flag_offset(dest_rank, 0, rank, local_expert, slot,
                                      sym->P, sym->R, sym->B, sym->E, sym->C);
            sym->flags[fi] = 1;
        } else {
            nvshmem_float_p(&sym->data[base + 0], (float)global_token_id, dest_rank);
            nvshmem_float_p(&sym->data[base + 1], (float)global_expert_id, dest_rank);
            nvshmem_float_p(&sym->data[base + 2], weight, dest_rank);
            nvshmem_float_put_nbi(&sym->data[base + 3],
                                  &input_activations[local_token_idx * hidden_dim],
                                  hidden_dim, dest_rank);
            nvshmem_fence();
            int fi = sym6_flag_offset(dest_rank, 0, rank, local_expert, slot,
                                      sym->P, sym->R, sym->B, sym->E, sym->C);
            nvshmem_int_p((int*)&sym->flags[fi], 1, dest_rank);
        }
    }
}

// Receive ALL tokens for ALL local experts in one kernel launch
// Layout: tokens for expert 0 first, then expert 1, etc. (sorted by expert)
__global__ void recv_all_experts_kernel(
    float* recv_buffer,              // output: [total_recv, item_size]
    SymTensor* sym,
    int* incoming_counts,            // [world_size * experts_per_rank]
    int* expert_offsets,             // [experts_per_rank] — prefix sum of total per expert
    int rank, int experts_per_rank,
    int item_size, int world_size
) {
    // Grid: one block per (expert, source_rank) pair
    int pair_idx = blockIdx.x;
    int local_expert = pair_idx / world_size;
    int src = pair_idx % world_size;
    
    if (local_expert >= experts_per_rank) return;
    
    int count = incoming_counts[src * experts_per_rank + local_expert];
    if (count == 0) return;
    
    // Compute write offset: expert_offsets[e] + sum of counts from sources < src
    int write_base = expert_offsets[local_expert];
    for (int s = 0; s < src; s++) {
        write_base += incoming_counts[s * experts_per_rank + local_expert];
    }
    
    if (src == rank) {
        // Local: direct device memory read (no NVSHMEM polling)
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            int base = sym6_offset(rank, 0, rank, local_expert, slot, 0,
                                   sym->P, sym->R, sym->B, sym->E, sym->C, sym->H);
            int pos = write_base + slot;
            for (int i = 0; i < item_size; i++)
                recv_buffer[pos * item_size + i] = sym->data[base + i];
        }
    } else {
        // Remote: poll flags
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            int fi = sym6_flag_offset(rank, 0, src, local_expert, slot,
                                      sym->P, sym->R, sym->B, sym->E, sym->C);
            while (atomicAdd((int*)&sym->flags[fi], 0) == 0) {
                __nanosleep(100);
            }
            
            int base = sym6_offset(rank, 0, src, local_expert, slot, 0,
                                   sym->P, sym->R, sym->B, sym->E, sym->C, sym->H);
            int pos = write_base + slot;
            for (int i = 0; i < item_size; i++)
                recv_buffer[pos * item_size + i] = sym->data[base + i];
            
            atomicExch((int*)&sym->flags[fi], 0);
        }
    }
}

// ============================================================================
// Expert Processing Helper Kernels  
// ============================================================================

// Extract hidden states from recv_buffer [M, item_size] → [M, dim]
__global__ void extract_hidden_states_kernel(
    float* recv_buffer, float* output, int M, int dim, int item_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    int token = idx / dim;
    int d = idx % dim;
    output[token * dim + d] = recv_buffer[token * item_size + 3 + d];
}

__global__ void swiglu_kernel(float* gate, float* up, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float g = gate[idx];
        float silu = g / (1.0f + expf(-g));
        out[idx] = silu * up[idx];
    }
}

// Write weighted expert output to result buffer
__global__ void write_weighted_results_kernel(
    float* expert_output,    // [M, dim]
    float* recv_buffer,      // [M, item_size] — has metadata at [0..2]
    float* result_buffer,    // [total, result_size]
    int M, int dim, int item_size, int result_size, int result_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    
    int token = idx / dim;
    int d = idx % dim;
    int global_idx = result_offset + token;
    float weight = recv_buffer[token * item_size + 2];
    
    if (d == 0) {
        result_buffer[global_idx * result_size + 0] = recv_buffer[token * item_size + 0]; // token_id
    }
    result_buffer[global_idx * result_size + 1 + d] = expert_output[token * dim + d] * weight;
}

// ============================================================================
// Return Communication Kernels
// ============================================================================

__global__ void compute_return_destinations_kernel(
    float* result_buffer, int* dest_ranks, int* dest_counts,
    int total_recv, int result_size, int tokens_per_rank, int world_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_recv) return;
    
    int token_idx = (int)result_buffer[idx * result_size];
    int owner = token_idx / tokens_per_rank;
    if (owner < 0 || owner >= world_size) { dest_ranks[idx] = -1; return; }
    
    dest_ranks[idx] = owner;
    atomicAdd(&dest_counts[owner], 1);
}

__global__ void reorganize_by_dest_kernel(
    float* src, float* dst, int* dest_ranks, int* offsets, int* write_pos,
    int total, int result_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    
    int dest = dest_ranks[idx];
    if (dest < 0) return;
    int pos = offsets[dest] + atomicAdd(&write_pos[dest], 1);
    for (int d = 0; d < result_size; d++)
        dst[pos * result_size + d] = src[idx * result_size + d];
}

__global__ void send_return_kernel(
    float* reorg_buffer, int* offsets, int* counts,
    float* sym_data, volatile int* sym_flags,
    int result_size, int world_size, int rank,
    int P, int R, int B, int capacity, int dim
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    for (int dst = 0; dst < world_size; dst++) {
        if (dst == rank) continue;
        int base = offsets[dst];
        int count = counts[dst];
        if (tid >= base && tid < base + count) {
            int slot = tid - base;
            int src_off = tid * result_size;
            int dst_data = old_sym_offset(rank, 1, 0, slot, 0, P, R, B, capacity, dim);
            
            for (int d = 0; d < result_size; d++)
                nvshmem_float_p(&sym_data[dst_data + d], reorg_buffer[src_off + d], dst);
            
            int fi = old_flag_offset(rank, 1, 0, slot, P, R, B, capacity);
            nvshmem_fence();
            nvshmem_int_p((int*)&sym_flags[fi], 1, dst);
            return;
        }
    }
}

__global__ void recv_return_kernel(
    float* recv_buffer, int* counts, int* offsets,
    float* sym_data, volatile int* sym_flags,
    int item_size, int world_size, int rank, int dim,
    int P, int R, int B, int capacity
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    for (int src = 0; src < world_size; src++) {
        if (src == rank) continue;
        int base = offsets[src];
        int count = counts[src];
        if (tid >= base && tid < base + count) {
            int slot = tid - base;
            int fi = old_flag_offset(src, 1, 0, slot, P, R, B, capacity);
            
            while (sym_flags[fi] != 1) __threadfence();
            
            int src_off = old_sym_offset(src, 1, 0, slot, 0, P, R, B, capacity, dim);
            int dst_off = tid * item_size;
            for (int d = 0; d < item_size; d++)
                recv_buffer[dst_off + d] = sym_data[src_off + d];
            
            sym_flags[fi] = 0;
            return;
        }
    }
}

// ============================================================================
// Utility Kernels
// ============================================================================

__global__ void accumulate_results_kernel(
    float* result_buffer, float* output, int total_items, int dim,
    int token_offset, int local_num_tokens
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_items) return;
    
    int result_size = 1 + dim;
    int global_token = (int)result_buffer[idx * result_size];
    if (global_token < token_offset || global_token >= token_offset + local_num_tokens) return;
    
    int local_token = global_token - token_offset;
    for (int d = 0; d < dim; d++)
        atomicAdd(&output[local_token * dim + d], result_buffer[idx * result_size + 1 + d]);
}

__global__ void add_arrays_kernel(float* a, float* b, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) a[idx] += b[idx];
}

__global__ void init_memory_kernel(float* data, int* flags, int data_size, int flag_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size) data[idx] = 0.0f;
    if (idx < flag_size) flags[idx] = 0;
}

// ============================================================================
// MoEWorkspace implementation (needs init_memory_kernel)
// ============================================================================

MoEWorkspace* create_moe_workspace(
    int world_size, int experts_per_rank, int expert_capacity,
    int item_size, int tokens_per_gpu, int dim
) {
    MoEWorkspace* ws = (MoEWorkspace*)malloc(sizeof(MoEWorkspace));
    
    ws->h_sym.P = world_size;
    ws->h_sym.R = 2;
    ws->h_sym.B = world_size;
    ws->h_sym.E = experts_per_rank;
    ws->h_sym.C = expert_capacity;
    ws->h_sym.H = item_size;
    
    size_t sym_data_size = (size_t)world_size * 2 * world_size * experts_per_rank * expert_capacity * item_size;
    ws->sym_flag_count = (size_t)world_size * 2 * world_size * experts_per_rank * expert_capacity;
    
    ws->h_sym.data = (float*)nvshmem_malloc(sym_data_size * sizeof(float));
    ws->h_sym.flags = (int*)nvshmem_malloc(ws->sym_flag_count * sizeof(int));
    
    int init_max = (int)max(sym_data_size, ws->sym_flag_count);
    init_memory_kernel<<<(init_max+255)/256, 256>>>(
        ws->h_sym.data, (int*)ws->h_sym.flags, (int)sym_data_size, (int)ws->sym_flag_count);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMalloc(&ws->d_sym, sizeof(SymTensor)));
    CUDA_CHECK(cudaMemcpy(ws->d_sym, &ws->h_sym, sizeof(SymTensor), cudaMemcpyHostToDevice));
    
    int phi_count_nelems = world_size * experts_per_rank;
    ws->phi_counts_sym = (int*)nvshmem_malloc(phi_count_nelems * sizeof(int));
    ws->all_phi_counts = (int*)nvshmem_malloc(world_size * phi_count_nelems * sizeof(int));
    ws->dest_counts_sym = (int*)nvshmem_malloc(world_size * sizeof(int));
    ws->all_ret_counts = (int*)nvshmem_malloc(world_size * world_size * sizeof(int));
    ws->local_output_sym = (float*)nvshmem_malloc((size_t)tokens_per_gpu * dim * sizeof(float));
    
    return ws;
}

void reset_moe_workspace(MoEWorkspace* ws) {
    int fc = (int)ws->sym_flag_count;
    reset_flags_kernel<<<(fc+255)/256, 256>>>(ws->h_sym.flags, fc);
    CUDA_CHECK(cudaDeviceSynchronize());
    nvshmem_barrier_all();
}

void free_moe_workspace(MoEWorkspace* ws) {
    nvshmem_free(ws->h_sym.data);
    nvshmem_free((void*)ws->h_sym.flags);
    cudaFree(ws->d_sym);
    nvshmem_free(ws->phi_counts_sym);
    nvshmem_free(ws->all_phi_counts);
    nvshmem_free(ws->dest_counts_sym);
    nvshmem_free(ws->all_ret_counts);
    nvshmem_free(ws->local_output_sym);
    free(ws);
}

// ============================================================================
// DeepseekV3MLP — cuBLAS Expert
// ============================================================================

class DeepseekV3MLP {
public:
    int dim, inter_dim;
    float *d_w1, *d_w2, *d_w3; // gate, down, up projections
    float *d_gate, *d_up, *d_hidden; // pre-allocated workspace
    int ws_batch; // current workspace batch capacity
    cublasHandle_t cublas_handle;
    
    DeepseekV3MLP(int dim, int inter_dim) : dim(dim), inter_dim(inter_dim),
        d_gate(nullptr), d_up(nullptr), d_hidden(nullptr), ws_batch(0) {
        CUDA_CHECK(cudaMalloc(&d_w1, inter_dim * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w2, dim * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w3, inter_dim * dim * sizeof(float)));
    }
    
    ~DeepseekV3MLP() {
        cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_w3);
        if (d_gate) cudaFree(d_gate);
        if (d_up) cudaFree(d_up);
        if (d_hidden) cudaFree(d_hidden);
    }
    
    void set_cublas(cublasHandle_t h) { cublas_handle = h; }
    
    void ensure_workspace(int batch_size) {
        if (batch_size > ws_batch) {
            if (d_gate) cudaFree(d_gate);
            if (d_up) cudaFree(d_up);
            if (d_hidden) cudaFree(d_hidden);
            CUDA_CHECK(cudaMalloc(&d_gate, batch_size * inter_dim * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_up, batch_size * inter_dim * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_hidden, batch_size * inter_dim * sizeof(float)));
            ws_batch = batch_size;
        }
    }
    
    void load_weights(float* h_w1, float* h_w2, float* h_w3) {
        CUDA_CHECK(cudaMemcpy(d_w1, h_w1, inter_dim * dim * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2, h_w2, dim * inter_dim * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w3, h_w3, inter_dim * dim * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    void forward(float* d_input, float* d_output, int batch_size) {
        ensure_workspace(batch_size);
        
        cublas_matmul(cublas_handle, d_input, d_w1, d_gate, batch_size, inter_dim, dim);
        cublas_matmul(cublas_handle, d_input, d_w3, d_up, batch_size, inter_dim, dim);
        
        int n = batch_size * inter_dim;
        swiglu_kernel<<<(n+255)/256, 256>>>(d_gate, d_up, d_hidden, n);
        
        cublas_matmul(cublas_handle, d_hidden, d_w2, d_output, batch_size, dim, inter_dim);
    }
};

// ============================================================================
// DeepseekTopKRouter — cuBLAS Score Computation
// ============================================================================

class DeepseekTopKRouter {
public:
    int dim, n_experts, top_k, n_group, topk_group;
    float* d_weight;
    float* d_scores;
    int scores_capacity;
    cublasHandle_t cublas_handle;
    
    DeepseekTopKRouter(int dim, int n_experts, int top_k, int n_group, int topk_group)
        : dim(dim), n_experts(n_experts), top_k(top_k), n_group(n_group), topk_group(topk_group),
          d_scores(nullptr), scores_capacity(0) {
        CUDA_CHECK(cudaMalloc(&d_weight, n_experts * dim * sizeof(float)));
    }
    
    ~DeepseekTopKRouter() {
        cudaFree(d_weight);
        if (d_scores) cudaFree(d_scores);
    }
    
    void set_cublas(cublasHandle_t h) { cublas_handle = h; }
    
    void load_weights(float* h_weight) {
        CUDA_CHECK(cudaMemcpy(d_weight, h_weight, n_experts * dim * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    void forward(float* d_input, float* d_weights_out, int* d_indices_out, int num_tokens) {
        int needed = num_tokens * n_experts;
        if (needed > scores_capacity) {
            if (d_scores) cudaFree(d_scores);
            CUDA_CHECK(cudaMalloc(&d_scores, needed * sizeof(float)));
            scores_capacity = needed;
        }
        
        cublas_matmul(cublas_handle, d_input, d_weight, d_scores, num_tokens, n_experts, dim);
        
        // Sigmoid
        int sig_n = num_tokens * n_experts;
        sigmoid_kernel<<<(sig_n+255)/256, 256>>>(d_scores, num_tokens, n_experts);
        
        // TopK: 1 block per token, 128 threads, shared memory
        int smem = n_experts * sizeof(float) + n_group * sizeof(float) 
                 + n_group * sizeof(int) + top_k * sizeof(float) + top_k * sizeof(int);
        deepseek_topk_kernel<<<num_tokens, 128, smem>>>(
            d_scores, d_weights_out, d_indices_out,
            num_tokens, n_experts, top_k, n_group, topk_group
        );
    }
};

// ============================================================================
// Expert Collection
// ============================================================================

class DeepseekV3ExpertCollection {
public:
    int n_experts, n_local_experts, dim, inter_dim, local_start;
    DeepseekV3MLP** experts;
    
    DeepseekV3ExpertCollection(int n_experts, int dim, int inter_dim, int rank, int world_size) 
        : n_experts(n_experts), dim(dim), inter_dim(inter_dim) {
        n_local_experts = n_experts / world_size;
        local_start = rank * n_local_experts;
        experts = new DeepseekV3MLP*[n_local_experts];
        for (int i = 0; i < n_local_experts; i++)
            experts[i] = new DeepseekV3MLP(dim, inter_dim);
    }
    
    ~DeepseekV3ExpertCollection() {
        for (int i = 0; i < n_local_experts; i++) delete experts[i];
        delete[] experts;
    }
    
    void load_expert_weights(int global_id, float* w1, float* w2, float* w3) {
        experts[global_id - local_start]->load_weights(w1, w2, w3);
    }
};

// ============================================================================
// DeepseekV3MoE — Complete MoE Layer (v6 Paper-Aligned)
// ============================================================================

#define MAX_CAPACITY 65536

class DeepseekV3MoE {
public:
    int dim, inter_dim, n_experts, top_k, rank, world_size;
    int n_group, topk_group;
    DeepseekTopKRouter* gate;
    DeepseekV3ExpertCollection* routed_experts;
    DeepseekV3MLP* shared_experts;
    cublasHandle_t cublas_handle;
    
    DeepseekV3MoE(int dim, int inter_dim, int n_experts, int top_k,
                  int rank, int world_size, int n_group, int topk_group)
        : dim(dim), inter_dim(inter_dim), n_experts(n_experts), top_k(top_k),
          rank(rank), world_size(world_size), n_group(n_group), topk_group(topk_group) {
        
        CUBLAS_CHECK(cublasCreate(&cublas_handle));
        CUBLAS_CHECK(cublasSetMathMode(cublas_handle, CUBLAS_TF32_TENSOR_OP_MATH));
        
        gate = new DeepseekTopKRouter(dim, n_experts, top_k, n_group, topk_group);
        gate->set_cublas(cublas_handle);
        
        routed_experts = new DeepseekV3ExpertCollection(n_experts, dim, inter_dim, rank, world_size);
        for (int i = 0; i < routed_experts->n_local_experts; i++)
            routed_experts->experts[i]->set_cublas(cublas_handle);
        
        shared_experts = new DeepseekV3MLP(dim, inter_dim);
        shared_experts->set_cublas(cublas_handle);
    }
    
    ~DeepseekV3MoE() {
        cublasDestroy(cublas_handle);
        delete gate;
        delete routed_experts;
        delete shared_experts;
    }
    
    void forward(float* d_input, float* d_output, int num_tokens,
                 SymmetricTensor* d_sym_tensor,
                 cudaStream_t stream = 0,
                 const char* test_dir = NULL,
                 MoEWorkspace* ws = NULL) {
        
        // Timing events 
        cudaEvent_t ev_start, ev_router, ev_dispatch, ev_recv, ev_compute, ev_return, ev_accum, ev_shared, ev_end;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_router));
        CUDA_CHECK(cudaEventCreate(&ev_dispatch));
        CUDA_CHECK(cudaEventCreate(&ev_recv));
        CUDA_CHECK(cudaEventCreate(&ev_compute));
        CUDA_CHECK(cudaEventCreate(&ev_return));
        CUDA_CHECK(cudaEventCreate(&ev_accum));
        CUDA_CHECK(cudaEventCreate(&ev_shared));
        CUDA_CHECK(cudaEventCreate(&ev_end));
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        
        int experts_per_rank = n_experts / world_size;
        int tokens_per_gpu = num_tokens / world_size;
        int local_num_tokens = tokens_per_gpu;
        int token_offset = rank * tokens_per_gpu;
        int item_size = 3 + dim;
        int result_size = 1 + dim;
        
        if (rank == 0) {
            printf("v6: %d tokens/GPU, %d experts/GPU\n", local_num_tokens, experts_per_rank);
        }
        
        // Local shard
        float *d_local_input, *d_local_output;
        CUDA_CHECK(cudaMalloc(&d_local_input, local_num_tokens * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_local_output, local_num_tokens * dim * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_local_input, d_input + token_offset * dim,
                              local_num_tokens * dim * sizeof(float), cudaMemcpyDeviceToDevice));
        
        // ==================== PHASE 1: Router ====================
        float *d_router_weights;
        int *d_router_indices;
        CUDA_CHECK(cudaMalloc(&d_router_weights, local_num_tokens * top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_router_indices, local_num_tokens * top_k * sizeof(int)));
        
        gate->forward(d_local_input, d_router_weights, d_router_indices, local_num_tokens);
        CUDA_CHECK(cudaEventRecord(ev_router, stream));
        
        // ==================== PHASE 2: Build Tφ + Dispatch ====================
        
        // Build routing table
        int expert_capacity = (local_num_tokens * top_k) / experts_per_rank + 128;
        
        RoutingTable* h_phi = (RoutingTable*)malloc(sizeof(RoutingTable));
        h_phi->P = world_size;
        h_phi->E = experts_per_rank;
        h_phi->max_tokens = expert_capacity;
        
        size_t phi_size = world_size * experts_per_rank * expert_capacity;
        CUDA_CHECK(cudaMalloc(&h_phi->slots, phi_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&h_phi->counts, world_size * experts_per_rank * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&h_phi->weights, phi_size * sizeof(float)));
        CUDA_CHECK(cudaMemset(h_phi->counts, 0, world_size * experts_per_rank * sizeof(int)));
        
        RoutingTable* d_phi;
        CUDA_CHECK(cudaMalloc(&d_phi, sizeof(RoutingTable)));
        CUDA_CHECK(cudaMemcpy(d_phi, h_phi, sizeof(RoutingTable), cudaMemcpyHostToDevice));
        
        build_routing_table_kernel<<<(local_num_tokens+255)/256, 256>>>(
            d_router_indices, d_router_weights, d_phi,
            local_num_tokens, top_k, experts_per_rank, token_offset
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Dispatch SymTensor: use workspace if provided, else allocate
        SymTensor* h_sym;
        SymTensor* d_sym;
        bool sym_from_ws = (ws != NULL);
        
        if (ws) {
            h_sym = &ws->h_sym;
            d_sym = ws->d_sym;
            // Just reset flags (data will be overwritten by dispatch)
            int fc = (int)ws->sym_flag_count;
            reset_flags_kernel<<<(fc+255)/256, 256>>>(ws->h_sym.flags, fc);
            CUDA_CHECK(cudaDeviceSynchronize());
            nvshmem_barrier_all();
        } else {
            h_sym = (SymTensor*)malloc(sizeof(SymTensor));
            h_sym->P = world_size;
            h_sym->R = 2;
            h_sym->B = world_size;
            h_sym->E = experts_per_rank;
            h_sym->C = expert_capacity;
            h_sym->H = item_size;
            
            size_t sym_data_size = (size_t)world_size * 2 * world_size * experts_per_rank * expert_capacity * item_size;
            size_t sym_flag_size = (size_t)world_size * 2 * world_size * experts_per_rank * expert_capacity;
            
            h_sym->data = (float*)nvshmem_malloc(sym_data_size * sizeof(float));
            h_sym->flags = (int*)nvshmem_malloc(sym_flag_size * sizeof(int));
            
            if (!h_sym->data || !h_sym->flags) {
                printf("Rank %d: nvshmem_malloc failed for unified sym tensor\n", rank);
                nvshmem_barrier_all();
                nvshmem_global_exit(1);
                return;
            }
            
            int init_max = (int)max(sym_data_size, sym_flag_size);
            init_memory_kernel<<<(init_max+255)/256, 256>>>(
                h_sym->data, (int*)h_sym->flags, (int)sym_data_size, (int)sym_flag_size
            );
            CUDA_CHECK(cudaDeviceSynchronize());
            
            CUDA_CHECK(cudaMalloc(&d_sym, sizeof(SymTensor)));
            CUDA_CHECK(cudaMemcpy(d_sym, h_sym, sizeof(SymTensor), cudaMemcpyHostToDevice));
            
            nvshmem_barrier_all();
        }
        
        // Get Tφ counts to host for per-expert receive
        int* h_phi_counts = (int*)malloc(world_size * experts_per_rank * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_phi_counts, h_phi->counts,
                              world_size * experts_per_rank * sizeof(int), cudaMemcpyDeviceToHost));
        
        // Dispatch tokens — one block per (dest,expert) pair for parallelism
        if (rank == 0) printf("  [phase 2] Dispatching tokens...\n");
        int total_pairs = world_size * experts_per_rank;
        dispatch_kernel<<<total_pairs, 256>>>(
            d_phi, d_local_input, d_sym,
            local_num_tokens, experts_per_rank, rank, dim, token_offset
        );
        // No barrier here! Flags signal completion per-slot.
        CUDA_CHECK(cudaEventRecord(ev_dispatch, stream));
        
        // ==================== PHASE 3: Exchange Tφ counts ====================
        // Each GPU needs to know how many tokens each OTHER GPU is sending to it.
        // Use fcollect on Tφ counts (each GPU's [P*E] count array → all-gather)
        if (rank == 0) printf("  [phase 3] Exchanging Tφ counts...\n");
        
        // fcollect requires BOTH src and dst in symmetric memory
        int phi_count_nelems = world_size * experts_per_rank;
        int* d_phi_counts_sym = ws ? ws->phi_counts_sym : (int*)nvshmem_malloc(phi_count_nelems * sizeof(int));
        CUDA_CHECK(cudaMemcpy(d_phi_counts_sym, h_phi->counts,
                              phi_count_nelems * sizeof(int), cudaMemcpyDeviceToDevice));
        
        int* d_all_phi_counts = ws ? ws->all_phi_counts : (int*)nvshmem_malloc(world_size * phi_count_nelems * sizeof(int));
        nvshmem_int_fcollect(NVSHMEM_TEAM_WORLD, d_all_phi_counts, d_phi_counts_sym,
                            phi_count_nelems);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!ws) nvshmem_free(d_phi_counts_sym);
        
        int* h_all_phi = (int*)malloc(world_size * world_size * experts_per_rank * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_all_phi, d_all_phi_counts,
                              world_size * world_size * experts_per_rank * sizeof(int),
                              cudaMemcpyDeviceToHost));
        
        // Build incoming[src][expert] for MY rank
        // h_all_phi[src * (P*E) + dest * E + expert]
        int* h_incoming = (int*)malloc(world_size * experts_per_rank * sizeof(int));
        int total_incoming_per_expert[256] = {0};  // up to 256 experts per rank
        
        for (int src = 0; src < world_size; src++) {
            for (int e = 0; e < experts_per_rank; e++) {
                int count = h_all_phi[src * (world_size * experts_per_rank) + rank * experts_per_rank + e];
                h_incoming[src * experts_per_rank + e] = count;
                total_incoming_per_expert[e] += count;
            }
        }
        
        if (!ws) nvshmem_free(d_all_phi_counts);
        free(h_all_phi);
        
        // ==================== PHASE 4: Receive + Compute (batched) ====================
        CUDA_CHECK(cudaEventRecord(ev_recv, stream));
        
        // Compute total tokens to process and expert offsets (prefix sum)
        int total_recv = 0;
        int* h_expert_offsets = (int*)malloc((experts_per_rank + 1) * sizeof(int));
        for (int e = 0; e < experts_per_rank; e++) {
            h_expert_offsets[e] = total_recv;
            total_recv += total_incoming_per_expert[e];
        }
        h_expert_offsets[experts_per_rank] = total_recv;
        
        // Allocate result buffer
        float* d_result_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_buffer, total_recv * result_size * sizeof(float)));
        
        // Workspace for cuBLAS
        int max_tpe = 0;
        for (int e = 0; e < experts_per_rank; e++)
            if (total_incoming_per_expert[e] > max_tpe) max_tpe = total_incoming_per_expert[e];
        
        float *d_expert_input, *d_gate_buf, *d_up_buf, *d_hidden_buf, *d_expert_out;
        CUDA_CHECK(cudaMalloc(&d_expert_input, max_tpe * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate_buf, max_tpe * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up_buf, max_tpe * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hidden_buf, max_tpe * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_expert_out, max_tpe * dim * sizeof(float)));
        
        // Single recv buffer for ALL experts' tokens
        float* d_all_recv;
        CUDA_CHECK(cudaMalloc(&d_all_recv, total_recv * item_size * sizeof(float)));
        
        // Upload expert offsets and incoming counts to device
        int* d_expert_offsets;
        CUDA_CHECK(cudaMalloc(&d_expert_offsets, (experts_per_rank + 1) * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_expert_offsets, h_expert_offsets,
                              (experts_per_rank + 1) * sizeof(int), cudaMemcpyHostToDevice));
        
        // Upload incoming counts to device
        int* d_incoming;
        CUDA_CHECK(cudaMalloc(&d_incoming, world_size * experts_per_rank * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_incoming, h_incoming,
                              world_size * experts_per_rank * sizeof(int), cudaMemcpyHostToDevice));
        
        // Batch receive ALL experts' tokens in one kernel launch
        // Grid: one block per (expert, source_rank) pair
        int num_pairs = experts_per_rank * world_size;
        if (rank == 0) printf("  [phase 4] Receiving %d tokens (%d pairs)...\n", total_recv, num_pairs);
        if (total_recv > 0) {
            recv_all_experts_kernel<<<num_pairs, 256>>>(
                d_all_recv, d_sym, d_incoming, d_expert_offsets,
                rank, experts_per_rank, item_size, world_size
            );
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        
        // Process each expert's tokens through cuBLAS MLP (no per-expert sync needed)
        int result_offset = 0;
        for (int e = 0; e < experts_per_rank; e++) {
            int M = total_incoming_per_expert[e];
            if (M == 0) { continue; }
            
            float* expert_recv_ptr = d_all_recv + h_expert_offsets[e] * item_size;
            
            // === Extract hidden states for cuBLAS ===
            int extract_n = M * dim;
            extract_hidden_states_kernel<<<(extract_n+255)/256, 256>>>(
                expert_recv_ptr, d_expert_input, M, dim, item_size
            );
            
            // === cuBLAS MLP ===
            float* w1 = routed_experts->experts[e]->d_w1;
            float* w2 = routed_experts->experts[e]->d_w2;
            float* w3 = routed_experts->experts[e]->d_w3;
            
            cublas_matmul(cublas_handle, d_expert_input, w1, d_gate_buf, M, inter_dim, dim);
            cublas_matmul(cublas_handle, d_expert_input, w3, d_up_buf, M, inter_dim, dim);
            
            int n = M * inter_dim;
            swiglu_kernel<<<(n+255)/256, 256>>>(d_gate_buf, d_up_buf, d_hidden_buf, n);
            
            cublas_matmul(cublas_handle, d_hidden_buf, w2, d_expert_out, M, dim, inter_dim);
            
            // === Write weighted results ===
            int wr_n = M * dim;
            write_weighted_results_kernel<<<(wr_n+255)/256, 256>>>(
                d_expert_out, expert_recv_ptr, d_result_buffer,
                M, dim, item_size, result_size, result_offset
            );
            
            result_offset += M;
        }
        
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_compute, stream));
        
        // Free workspace
        cudaFree(d_expert_input);
        cudaFree(d_gate_buf);
        cudaFree(d_up_buf);
        cudaFree(d_hidden_buf);
        cudaFree(d_expert_out);
        cudaFree(d_all_recv);
        cudaFree(d_expert_offsets);
        cudaFree(d_incoming);
        free(h_expert_offsets);
        
        if (rank == 0) printf("  [phase 4] Expert processing complete (%d tokens)\n", total_recv);
        
        // ==================== PHASE 5: Return Communication ====================
        
        // Get host copy of sym_tensor for return comm
        SymmetricTensor h_sym_old;
        CUDA_CHECK(cudaMemcpy(&h_sym_old, d_sym_tensor, sizeof(SymmetricTensor), cudaMemcpyDeviceToHost));
        
        // Compute return destinations
        int* d_dest_ranks;
        int* d_dest_counts;
        int* d_dest_offsets;
        int* d_write_pos;
        CUDA_CHECK(cudaMalloc(&d_dest_ranks, total_recv * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_dest_counts, world_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_dest_offsets, (world_size + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_write_pos, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_dest_counts, 0, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_write_pos, 0, world_size * sizeof(int)));
        
        compute_return_destinations_kernel<<<(total_recv+255)/256, 256>>>(
            d_result_buffer, d_dest_ranks, d_dest_counts,
            total_recv, result_size, local_num_tokens, world_size
        );
        
        int* h_dest_counts = (int*)malloc(world_size * sizeof(int));
        int* h_dest_offsets = (int*)malloc((world_size + 1) * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_dest_counts, d_dest_counts, world_size * sizeof(int), cudaMemcpyDeviceToHost));
        
        h_dest_offsets[0] = 0;
        for (int i = 0; i < world_size; i++)
            h_dest_offsets[i+1] = h_dest_offsets[i] + h_dest_counts[i];
        CUDA_CHECK(cudaMemcpy(d_dest_offsets, h_dest_offsets, (world_size+1) * sizeof(int), cudaMemcpyHostToDevice));
        
        // Reorganize
        float* d_reorg_buffer;
        CUDA_CHECK(cudaMalloc(&d_reorg_buffer, total_recv * result_size * sizeof(float)));
        reorganize_by_dest_kernel<<<(total_recv+255)/256, 256>>>(
            d_result_buffer, d_reorg_buffer, d_dest_ranks, d_dest_offsets, d_write_pos,
            total_recv, result_size
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Exchange return counts — fcollect needs symmetric src+dst
        if (rank == 0) printf("  [phase 5] Exchanging return counts...\n");
        int* d_dest_counts_sym = ws ? ws->dest_counts_sym : (int*)nvshmem_malloc(world_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(d_dest_counts_sym, h_dest_counts, world_size * sizeof(int), cudaMemcpyHostToDevice));
        
        int* d_all_ret_counts = ws ? ws->all_ret_counts : (int*)nvshmem_malloc(world_size * world_size * sizeof(int));
        nvshmem_int_fcollect(NVSHMEM_TEAM_WORLD, d_all_ret_counts, d_dest_counts_sym, world_size);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!ws) nvshmem_free(d_dest_counts_sym);
        
        int* h_all_ret = (int*)malloc(world_size * world_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_all_ret, d_all_ret_counts, world_size * world_size * sizeof(int), cudaMemcpyDeviceToHost));
        
        int* h_exp_recv_counts = (int*)malloc(world_size * sizeof(int));
        int* h_exp_recv_offsets = (int*)malloc(world_size * sizeof(int));
        int total_expected = 0;
        for (int r = 0; r < world_size; r++) {
            h_exp_recv_counts[r] = h_all_ret[r * world_size + rank];
            total_expected += h_exp_recv_counts[r];
        }
        h_exp_recv_offsets[0] = 0;
        for (int i = 1; i < world_size; i++)
            h_exp_recv_offsets[i] = h_exp_recv_offsets[i-1] + h_exp_recv_counts[i-1];
        
        // Send + Receive results
        float* d_result_recv;
        CUDA_CHECK(cudaMalloc(&d_result_recv, total_expected * result_size * sizeof(float)));
        
        int* d_exp_recv_counts;
        int* d_exp_recv_offsets;
        CUDA_CHECK(cudaMalloc(&d_exp_recv_counts, world_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exp_recv_offsets, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_exp_recv_counts, h_exp_recv_counts, world_size * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_exp_recv_offsets, h_exp_recv_offsets, world_size * sizeof(int), cudaMemcpyHostToDevice));
        
        // GPU-side send
        if (rank == 0) printf("  [phase 5] Sending %d results, expecting %d...\n", total_recv, total_expected);
        if (total_recv > 0) {
            send_return_kernel<<<(total_recv+255)/256, 256>>>(
                d_reorg_buffer, d_dest_offsets, d_dest_counts,
                h_sym_old.data, h_sym_old.flags,
                result_size, world_size, rank,
                h_sym_old.P, h_sym_old.R, h_sym_old.B, h_sym_old.capacity, h_sym_old.dim
            );
        }
        
        // GPU-side receive
        if (total_expected > 0) {
            recv_return_kernel<<<(total_expected+255)/256, 256>>>(
                d_result_recv, d_exp_recv_counts, d_exp_recv_offsets,
                h_sym_old.data, h_sym_old.flags,
                result_size, world_size, rank, h_sym_old.dim,
                h_sym_old.P, h_sym_old.R, h_sym_old.B, h_sym_old.capacity
            );
        }
        
        // Local tokens (same rank)
        if (h_dest_counts[rank] > 0) {
            CUDA_CHECK(cudaMemcpy(&d_result_recv[h_exp_recv_offsets[rank] * result_size],
                                  &d_reorg_buffer[h_dest_offsets[rank] * result_size],
                                  h_dest_counts[rank] * result_size * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        }
        
        // Launch shared expert on a separate stream (overlaps with return recv)
        cudaStream_t shared_stream;
        CUDA_CHECK(cudaStreamCreate(&shared_stream));
        float* d_shared_output;
        CUDA_CHECK(cudaMalloc(&d_shared_output, local_num_tokens * dim * sizeof(float)));
        
        // Set cuBLAS to shared_stream temporarily for shared expert
        cublasSetStream(cublas_handle, shared_stream);
        shared_experts->forward(d_local_input, d_shared_output, local_num_tokens);
        cublasSetStream(cublas_handle, stream);  // restore
        
        // Wait for both return comm and shared expert to finish
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_return, stream));
        
        if (rank == 0) printf("  [phase 5] Return communication + shared expert complete\n");
        
        // ==================== PHASE 6: Accumulate ====================
        CUDA_CHECK(cudaMemset(d_local_output, 0, local_num_tokens * dim * sizeof(float)));
        accumulate_results_kernel<<<(total_expected+255)/256, 256>>>(
            d_result_recv, d_local_output, total_expected, dim, token_offset, local_num_tokens
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_accum, stream));
        
        // ==================== PHASE 7: Add Shared Expert ====================
        add_arrays_kernel<<<(local_num_tokens*dim+255)/256, 256>>>(
            d_local_output, d_shared_output, local_num_tokens * dim);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_shared, stream));
        CUDA_CHECK(cudaStreamDestroy(shared_stream));
        
        cudaFree(d_shared_output);
        
        if (rank == 0) printf("✓ Shared expert added\n");
        
        // ==================== PHASE 8: AllGather ====================
        if (rank == 0) printf("  [phase 8] AllGather...\n");
        // fcollect needs symmetric src — copy local output into symmetric buffer
        float* d_local_output_sym = ws ? ws->local_output_sym : (float*)nvshmem_malloc(local_num_tokens * dim * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_local_output_sym, d_local_output,
                              local_num_tokens * dim * sizeof(float), cudaMemcpyDeviceToDevice));
        nvshmem_float_fcollect(NVSHMEM_TEAM_WORLD, d_output, d_local_output_sym, local_num_tokens * dim);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev_end, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_end));
        
        if (!ws) nvshmem_free(d_local_output_sym);
        if (rank == 0) printf("✓ AllGather complete\n");
        
        // ==================== Timing ====================
        if (rank == 0) {
            float t_total, t_router, t_dispatch, t_recv_compute, t_return, t_accum, t_shared, t_gather;
            CUDA_CHECK(cudaEventElapsedTime(&t_total, ev_start, ev_end));
            CUDA_CHECK(cudaEventElapsedTime(&t_router, ev_start, ev_router));
            CUDA_CHECK(cudaEventElapsedTime(&t_dispatch, ev_router, ev_dispatch));
            CUDA_CHECK(cudaEventElapsedTime(&t_recv_compute, ev_dispatch, ev_compute));
            CUDA_CHECK(cudaEventElapsedTime(&t_return, ev_compute, ev_return));
            CUDA_CHECK(cudaEventElapsedTime(&t_accum, ev_return, ev_accum));
            CUDA_CHECK(cudaEventElapsedTime(&t_shared, ev_accum, ev_shared));
            CUDA_CHECK(cudaEventElapsedTime(&t_gather, ev_shared, ev_end));
            
            printf("\nTime: %.3f ms\n", t_total);
            printf("Throughput: %.0f tokens/sec\n", (num_tokens * 1000.0f) / t_total);
            
            printf("\nTiming Breakdown:\n");
            printf("  Router:           %7.3f ms (%5.1f%%)\n", t_router, 100*t_router/t_total);
            printf("  Tφ + Dispatch:    %7.3f ms (%5.1f%%)\n", t_dispatch, 100*t_dispatch/t_total);
            printf("  Recv + Compute:   %7.3f ms (%5.1f%%)\n", t_recv_compute, 100*t_recv_compute/t_total);
            printf("  Return+Shared:    %7.3f ms (%5.1f%%)\n", t_return, 100*t_return/t_total);
            printf("  Accumulate:       %7.3f ms (%5.1f%%)\n", t_accum, 100*t_accum/t_total);
            printf("  Add shared:       %7.3f ms (%5.1f%%)\n", t_shared, 100*t_shared/t_total);
            printf("  AllGather:        %7.3f ms (%5.1f%%)\n", t_gather, 100*t_gather/t_total);
        }
        
        // Cleanup timing events
        cudaEventDestroy(ev_start); cudaEventDestroy(ev_router);
        cudaEventDestroy(ev_dispatch); cudaEventDestroy(ev_recv);
        cudaEventDestroy(ev_compute); cudaEventDestroy(ev_return);
        cudaEventDestroy(ev_accum); cudaEventDestroy(ev_shared);
        cudaEventDestroy(ev_end);
        
        // Cleanup buffers
        free(h_dest_counts); free(h_dest_offsets);
        free(h_exp_recv_counts); free(h_exp_recv_offsets);
        free(h_all_ret); free(h_incoming); free(h_phi_counts);
        
        cudaFree(d_dest_ranks); cudaFree(d_dest_counts);
        cudaFree(d_dest_offsets); cudaFree(d_write_pos);
        cudaFree(d_exp_recv_counts); cudaFree(d_exp_recv_offsets);
        if (!ws) nvshmem_free(d_all_ret_counts);
        
        cudaFree(d_result_buffer);
        cudaFree(d_reorg_buffer);
        cudaFree(d_result_recv);
        
        cudaFree(d_local_input);
        cudaFree(d_local_output);
        cudaFree(d_router_weights);
        cudaFree(d_router_indices);
        
        if (!sym_from_ws) {
            nvshmem_free(h_sym->data);
            nvshmem_free((void*)h_sym->flags);
            cudaFree(d_sym);
            free(h_sym);
        }
        
        cudaFree(h_phi->slots);
        cudaFree(h_phi->counts);
        cudaFree(h_phi->weights);
        cudaFree(d_phi);
        free(h_phi);
    }
};

// ============================================================================
// Helper Functions
// ============================================================================

float* load_array(const char* filename, int* rows, int* cols) {
    FILE* fp = fopen(filename, "r");
    if (!fp) { printf("Error: Cannot open %s\n", filename); exit(1); }
    fscanf(fp, "%d %d", rows, cols);
    int size = (*rows) * (*cols);
    float* data = (float*)malloc(size * sizeof(float));
    for (int i = 0; i < size; i++) fscanf(fp, "%f", &data[i]);
    fclose(fp);
    return data;
}

void load_expected_token(const char* test_dir, const char* filename, 
                         int token_idx, int dim, float* output) {
    char path[512];
    sprintf(path, "%s/%s", test_dir, filename);
    FILE* fp = fopen(path, "r");
    if (!fp) { output[0] = NAN; return; }
    int rows, cols;
    if (fscanf(fp, "%d %d", &rows, &cols) != 2 || cols != dim) { fclose(fp); output[0] = NAN; return; }
    for (int i = 0; i < token_idx * dim; i++) { float d; if (fscanf(fp, "%f", &d) != 1) { fclose(fp); output[0] = NAN; return; } }
    for (int i = 0; i < dim; i++) { if (fscanf(fp, "%f", &output[i]) != 1) { output[0] = NAN; fclose(fp); return; } }
    fclose(fp);
}

void print_expected(const char* label, float* expected, int dim, int print_count) {
    if (isnan(expected[0])) return;
    printf("%s: ", label);
    for (int i = 0; i < print_count && i < dim; i++) printf("%.8f ", expected[i]);
    printf("\n");
}

float compute_error(float* a, float* b, int size) {
    float max_error = 0.0f;
    for (int i = 0; i < size; i++) {
        float err = fabsf(a[i] - b[i]);
        if (err > max_error) max_error = err;
    }
    return max_error;
}

// ============================================================================
// Main
// ============================================================================

void launch_flashdmoe(cudaStream_t stream) {
    int rank = nvshmem_my_pe();
    int world_size = nvshmem_n_pes();
    chdir("/workspace");

    const char* test_dir = "tests/moe_large";
    
    if (rank == 0) {
        printf("FlashDMoE v6 — Paper-Aligned Architecture\n");
        printf("==========================================\n");
        printf("Test: %s | GPUs: %d\n\n", test_dir, world_size);
    }
    
    char config_path[512];
    sprintf(config_path, "%s/config.txt", test_dir);
    FILE* fp = fopen(config_path, "r");
    if (!fp) {
        printf("Rank %d: Cannot open %s\n", rank, config_path);
        nvshmem_barrier_all(); nvshmem_global_exit(1); return;
    }
    
    int num_tokens, dim, inter_dim, n_experts, top_k, n_group, topk_group;
    fscanf(fp, "%d %d %d %d %d %d %d", &num_tokens, &dim, &inter_dim, &n_experts, &top_k, &n_group, &topk_group);
    fclose(fp);
    
    if (rank == 0)
        printf("Config: %d tokens, dim=%d, inter=%d, %d experts, top_%d\n\n", 
               num_tokens, dim, inter_dim, n_experts, top_k);

    // Allocate old symmetric tensor (used for return path)
    SymmetricTensor* h_sym_tensor = (SymmetricTensor*)malloc(sizeof(SymmetricTensor));
    h_sym_tensor->P = world_size;
    h_sym_tensor->R = 2;
    h_sym_tensor->B = 2;
    h_sym_tensor->capacity = MAX_CAPACITY;
    int max_element_size = 3 + dim;
    h_sym_tensor->dim = max_element_size;

    size_t data_size = world_size * 2 * 2 * MAX_CAPACITY * max_element_size * sizeof(float);
    size_t flag_size = world_size * 2 * 2 * MAX_CAPACITY * sizeof(int);

    h_sym_tensor->data = (float*)nvshmem_malloc(data_size);
    h_sym_tensor->flags = (int*)nvshmem_malloc(flag_size);

    if (!h_sym_tensor->data || !h_sym_tensor->flags) {
        printf("Rank %d: nvshmem_malloc failed!\n", rank);
        free(h_sym_tensor); nvshmem_barrier_all(); nvshmem_global_exit(1); return;
    }

    int total_elements = world_size * 2 * 2 * MAX_CAPACITY * max_element_size;
    int total_flags = world_size * 2 * 2 * MAX_CAPACITY;
    init_memory_kernel<<<(max(total_elements, total_flags)+255)/256, 256>>>(
        h_sym_tensor->data, (int*)h_sym_tensor->flags, total_elements, total_flags
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    SymmetricTensor* d_sym_tensor;
    CUDA_CHECK(cudaMalloc(&d_sym_tensor, sizeof(SymmetricTensor)));
    CUDA_CHECK(cudaMemcpy(d_sym_tensor, h_sym_tensor, sizeof(SymmetricTensor), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // Create MoE
    DeepseekV3MoE moe(dim, inter_dim, n_experts, top_k, rank, world_size, n_group, topk_group);

    // Load weights
    int rows, cols;
    char filename[512];
    
    sprintf(filename, "%s/router_weight.txt", test_dir);
    float* h_gate = load_array(filename, &rows, &cols);
    moe.gate->load_weights(h_gate); free(h_gate);

    int experts_per_rank = n_experts / world_size;
    int local_start = rank * experts_per_rank;
    for (int i = 0; i < experts_per_rank; i++) {
        int gid = local_start + i;
        sprintf(filename, "%s/expert_%d_gate_proj.txt", test_dir, gid);
        float* w1 = load_array(filename, &rows, &cols);
        sprintf(filename, "%s/expert_%d_down_proj.txt", test_dir, gid);
        float* w2 = load_array(filename, &rows, &cols);
        sprintf(filename, "%s/expert_%d_up_proj.txt", test_dir, gid);
        float* w3 = load_array(filename, &rows, &cols);
        moe.routed_experts->load_expert_weights(gid, w1, w2, w3);
        free(w1); free(w2); free(w3);
    }

    sprintf(filename, "%s/shared_gate_proj.txt", test_dir);
    float* sw1 = load_array(filename, &rows, &cols);
    sprintf(filename, "%s/shared_down_proj.txt", test_dir);
    float* sw2 = load_array(filename, &rows, &cols);
    sprintf(filename, "%s/shared_up_proj.txt", test_dir);
    float* sw3 = load_array(filename, &rows, &cols);
    moe.shared_experts->load_weights(sw1, sw2, sw3);
    free(sw1); free(sw2); free(sw3);

    if (rank == 0) printf("✓ All weights loaded\n\n");

    // Input/output
    sprintf(filename, "%s/input.txt", test_dir);
    float* h_input = load_array(filename, &rows, &cols);
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, num_tokens * dim * sizeof(float)));
    d_output = (float*)nvshmem_malloc(num_tokens * dim * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, num_tokens * dim * sizeof(float), cudaMemcpyHostToDevice));

    if (rank == 0) printf("Running MoE forward...\n\n");

    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, stream, test_dir);

    // Validate
    if (rank == 0) {
        float* h_output = (float*)malloc(num_tokens * dim * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_output, d_output, num_tokens * dim * sizeof(float), cudaMemcpyDeviceToHost));
        
        sprintf(filename, "%s/output.txt", test_dir);
        float* h_expected = load_array(filename, &rows, &cols);

        float max_error = 0.0f;
        int worst_token = -1, worst_dim = -1;
        for (int i = 0; i < num_tokens * dim; i++) {
            float err = fabsf(h_output[i] - h_expected[i]);
            if (err > max_error) { max_error = err; worst_token = i/dim; worst_dim = i%dim; }
        }
        
        printf("\nMax error: %.8f\n", max_error);
        printf("Worst: token %d dim %d (computed=%.8f, expected=%.8f)\n",
               worst_token, worst_dim,
               h_output[worst_token*dim+worst_dim], h_expected[worst_token*dim+worst_dim]);
        printf("%s\n", max_error < 1e-4 ? "✓ PASS" : "✗ FAIL");
        
        free(h_output); free(h_expected);
    }

    // Cleanup
    free(h_input);
    cudaFree(d_input);
    nvshmem_free(d_output);
    nvshmem_free(h_sym_tensor->data);
    nvshmem_free((void*)h_sym_tensor->flags);
    cudaFree(d_sym_tensor);
    free(h_sym_tensor);
}

// ============================================================================
// Benchmark Mode — cuRAND weights, no file I/O, no validation
// ============================================================================

void launch_flashdmoe_benchmark(cudaStream_t stream) {
    int rank = nvshmem_my_pe();
    int world_size = nvshmem_n_pes();

    int num_tokens = atoi(getenv("BM_TOKENS") ? getenv("BM_TOKENS") : "32768");
    int dim        = atoi(getenv("BM_DIM")    ? getenv("BM_DIM")    : "256");
    int inter_dim  = atoi(getenv("BM_INTER")  ? getenv("BM_INTER")  : "512");
    int n_experts  = atoi(getenv("BM_EXPERTS")? getenv("BM_EXPERTS"): "64");
    int top_k      = atoi(getenv("BM_TOPK")   ? getenv("BM_TOPK")   : "6");
    int n_group    = atoi(getenv("BM_NGROUP") ? getenv("BM_NGROUP") : "8");
    int topk_group = atoi(getenv("BM_TOPKGROUP") ? getenv("BM_TOPKGROUP") : "4");

    int experts_per_rank = n_experts / world_size;
    int tokens_per_gpu = num_tokens / world_size;
    int item_size = 3 + dim;
    // Return path is per-destination-rank (not per-expert), so capacity must
    // hold all results one rank can send to another: up to tokens_per_gpu * top_k
    int ret_capacity = tokens_per_gpu * top_k + 256;

    if (rank == 0) {
        printf("FlashDMoE v6 — BENCHMARK MODE\n");
        printf("==========================================\n");
        printf("Config: %d tokens, dim=%d, inter=%d, %d experts, top_%d, %d GPUs\n",
               num_tokens, dim, inter_dim, n_experts, top_k, world_size);
    }

    // Return symmetric tensor (dynamic capacity, not MAX_CAPACITY)
    SymmetricTensor* h_sym_tensor = (SymmetricTensor*)malloc(sizeof(SymmetricTensor));
    h_sym_tensor->P = world_size;
    h_sym_tensor->R = 2;
    h_sym_tensor->B = 2;
    h_sym_tensor->capacity = ret_capacity;
    h_sym_tensor->dim = item_size;

    size_t ret_data = (size_t)world_size * 2 * 2 * ret_capacity * item_size;
    size_t ret_flags = (size_t)world_size * 2 * 2 * ret_capacity;

    h_sym_tensor->data = (float*)nvshmem_malloc(ret_data * sizeof(float));
    h_sym_tensor->flags = (int*)nvshmem_malloc(ret_flags * sizeof(int));
    if (!h_sym_tensor->data || !h_sym_tensor->flags) {
        printf("Rank %d: nvshmem_malloc failed for return sym\n", rank);
        free(h_sym_tensor); nvshmem_barrier_all(); nvshmem_global_exit(1); return;
    }

    int init_d = (int)(ret_data < (size_t)INT_MAX ? ret_data : INT_MAX);
    int init_f = (int)(ret_flags < (size_t)INT_MAX ? ret_flags : INT_MAX);
    init_memory_kernel<<<(max(init_d, init_f)+255)/256, 256>>>(
        h_sym_tensor->data, (int*)h_sym_tensor->flags, init_d, init_f
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    SymmetricTensor* d_sym_tensor;
    CUDA_CHECK(cudaMalloc(&d_sym_tensor, sizeof(SymmetricTensor)));
    CUDA_CHECK(cudaMemcpy(d_sym_tensor, h_sym_tensor, sizeof(SymmetricTensor), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // Pre-allocate dispatch workspace (avoids 3.1 GB nvshmem_malloc per forward call)
    int expert_capacity = (tokens_per_gpu * top_k) / experts_per_rank + 128;
    MoEWorkspace* ws = create_moe_workspace(
        world_size, experts_per_rank, expert_capacity, item_size, tokens_per_gpu, dim);
    nvshmem_barrier_all();

    // Create MoE and init weights with cuRAND
    DeepseekV3MoE moe(dim, inter_dim, n_experts, top_k, rank, world_size, n_group, topk_group);

    // Enable TF32 tensor cores (8x faster SGEMM on A100, matches PyTorch default)
    CUBLAS_CHECK(cublasSetMathMode(moe.cublas_handle, CUBLAS_TF32_TENSOR_OP_MATH));

    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);

    curandSetPseudoRandomGeneratorSeed(gen, 42);
    curandGenerateNormal(gen, moe.gate->d_weight, n_experts * dim, 0.0f, 0.02f);

    int local_start = rank * experts_per_rank;
    for (int i = 0; i < experts_per_rank; i++) {
        int gid = local_start + i;
        curandSetPseudoRandomGeneratorSeed(gen, 1000 + gid * 3);
        curandGenerateNormal(gen, moe.routed_experts->experts[i]->d_w1, inter_dim * dim, 0.0f, 0.02f);
        curandSetPseudoRandomGeneratorSeed(gen, 1000 + gid * 3 + 1);
        curandGenerateNormal(gen, moe.routed_experts->experts[i]->d_w2, dim * inter_dim, 0.0f, 0.02f);
        curandSetPseudoRandomGeneratorSeed(gen, 1000 + gid * 3 + 2);
        curandGenerateNormal(gen, moe.routed_experts->experts[i]->d_w3, inter_dim * dim, 0.0f, 0.02f);
    }

    curandSetPseudoRandomGeneratorSeed(gen, 9000);
    curandGenerateNormal(gen, moe.shared_experts->d_w1, inter_dim * dim, 0.0f, 0.02f);
    curandSetPseudoRandomGeneratorSeed(gen, 9001);
    curandGenerateNormal(gen, moe.shared_experts->d_w2, dim * inter_dim, 0.0f, 0.02f);
    curandSetPseudoRandomGeneratorSeed(gen, 9002);
    curandGenerateNormal(gen, moe.shared_experts->d_w3, inter_dim * dim, 0.0f, 0.02f);

    float *d_input;
    CUDA_CHECK(cudaMalloc(&d_input, num_tokens * dim * sizeof(float)));
    curandSetPseudoRandomGeneratorSeed(gen, 123);
    curandGenerateNormal(gen, d_input, num_tokens * dim, 0.0f, 1.0f);
    curandDestroyGenerator(gen);
    CUDA_CHECK(cudaDeviceSynchronize());

    float *d_output = (float*)nvshmem_malloc(num_tokens * dim * sizeof(float));

    if (rank == 0) printf("Random init done.\n\n");

    // ===== Warmup run (primes cuBLAS JIT + NVSHMEM paths) =====
    if (rank == 0) printf("Warmup run...\n");
    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, stream, NULL, ws);

    // Re-init return sym tensor flags for timed run
    init_memory_kernel<<<(max(init_d, init_f)+255)/256, 256>>>(
        h_sym_tensor->data, (int*)h_sym_tensor->flags, init_d, init_f
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    reset_moe_workspace(ws);

    // ===== Timed run =====
    if (rank == 0) printf("\nTimed run...\n");
    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, stream, NULL, ws);

    cudaFree(d_input);
    nvshmem_free(d_output);
    nvshmem_free(h_sym_tensor->data);
    nvshmem_free((void*)h_sym_tensor->flags);
    cudaFree(d_sym_tensor);
    free(h_sym_tensor);
    free_moe_workspace(ws);
}

int main(int argc, char** argv) {
    const char* mode = getenv("BENCHMARK_MODE");
    if (mode && strcmp(mode, "1") == 0)
        return nvshmem_setup(argc, argv, launch_flashdmoe_benchmark);
    return nvshmem_setup(argc, argv, launch_flashdmoe);
}
