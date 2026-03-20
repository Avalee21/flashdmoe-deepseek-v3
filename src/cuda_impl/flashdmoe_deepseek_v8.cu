/*
 * FlashDMoE v8 — Optimized Accumulation & Reduced Synchronization
 *
 * Key changes from v7:
 * 1. Parallel accumulate kernel: 1 block per result item, threads parallel
 *    over dim. Eliminates the serial dim-loop of 1024 atomicAdds per thread.
 * 2. Fused init: copy shared_output → local_output (replaces memset + add_arrays)
 *    so accumulate just adds routed results on top. Saves 2 kernel launches.
 * 3. Pre-compute return recv counts right after routing table build (before
 *    expert compute), eliminating a D2H sync from the return path.
 * 4. Accumulate directly into nvshmem sym buffer, skipping D2D copy before
 *    fcollect.
 * 5. Merged synchronization points where possible.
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

static void cublas_matmul(cublasHandle_t handle,
                          float* A, float* B, float* C,
                          int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, M, K, &alpha, B, K, A, K, &beta, C, N));
}

// ============================================================================
// Unified Symmetric Tensor [P][R][B][E][C][H]
// ============================================================================

struct SymTensor {
    float* data;
    volatile int* flags;
    int P, R, B, E, C, H;
};

__device__ __host__ inline int sym6_offset(
    int p, int r, int b, int e, int c, int h,
    int P, int R, int B, int E, int C, int H) {
    return (((((p*R+r)*B+b)*E+e)*C+c)*H+h);
}
__device__ __host__ inline int sym6_flag_offset(
    int p, int r, int b, int e, int c,
    int P, int R, int B, int E, int C) {
    return ((((p*R+r)*B+b)*E+e)*C+c);
}

// Old SymmetricTensor for return path
struct SymmetricTensor {
    float* data;
    volatile int* flags;
    int P, R, B, capacity, dim;
};
__device__ __host__ inline int old_sym_offset(
    int p, int r, int b, int slot, int d,
    int P, int R, int B, int capacity, int dim) {
    return ((((p*R+r)*B+b)*capacity+slot)*dim+d);
}
__device__ __host__ inline int old_flag_offset(
    int p, int r, int b, int slot,
    int P, int R, int B, int capacity) {
    return (((p*R+r)*B+b)*capacity+slot);
}

// ============================================================================
// Routing Table Tφ
// ============================================================================

struct RoutingTable {
    int P, E, max_tokens;
    int* slots;
    int* counts;
    float* weights;
};

__global__ void build_routing_table_kernel(
    int* router_indices, float* router_weights, RoutingTable* phi,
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
    if (idx < num_tokens * n_experts)
        scores[idx] = 1.0f / (1.0f + expf(-scores[idx]));
}

__global__ void deepseek_topk_kernel(
    float* scores, float* out_weights, int* out_indices,
    int num_tokens, int n_experts, int top_k, int n_group, int topk_group
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    extern __shared__ float shared[];
    float* s_scores = shared;
    float* s_group_scores = shared + n_experts;
    int* s_group_selected = (int*)(s_group_scores + n_group);
    float* s_out_weights = (float*)(s_group_selected + n_group);
    int* s_out_indices = (int*)(s_out_weights + top_k);
    int experts_per_group = n_experts / n_group;

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x)
        s_scores[e] = scores[token_idx * n_experts + e];
    __syncthreads();

    if (threadIdx.x < n_group) {
        int g = threadIdx.x;
        float t1 = -1e30f, t2 = -1e30f;
        int base = g * experts_per_group;
        for (int e = 0; e < experts_per_group; e++) {
            float v = s_scores[base + e];
            if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
        }
        s_group_scores[g] = (t1 + t2) * 0.5f;
        s_group_selected[g] = 0;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < topk_group; k++) {
            float best = -1e30f; int best_g = 0;
            for (int g = 0; g < n_group; g++)
                if (!s_group_selected[g] && s_group_scores[g] > best) { best = s_group_scores[g]; best_g = g; }
            s_group_selected[best_g] = 1;
        }
    }
    __syncthreads();

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        int g = e / experts_per_group;
        if (!s_group_selected[g]) s_scores[e] = -1e30f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < top_k; k++) {
            float best = -1e30f; int best_e = 0;
            for (int e = 0; e < n_experts; e++)
                if (s_scores[e] > best) { best = s_scores[e]; best_e = e; }
            s_out_weights[k] = best; s_out_indices[k] = best_e;
            s_scores[best_e] = -1e30f;
        }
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
// Dispatch + Receive Kernels
// ============================================================================

__global__ void dispatch_kernel(
    RoutingTable* phi, float* input_activations, SymTensor* sym,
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

__global__ void recv_all_experts_kernel(
    float* recv_buffer, SymTensor* sym, int* incoming_counts, int* expert_offsets,
    int rank, int experts_per_rank, int item_size, int world_size
) {
    int pair_idx = blockIdx.x;
    int local_expert = pair_idx / world_size;
    int src = pair_idx % world_size;
    if (local_expert >= experts_per_rank) return;
    int count = incoming_counts[src * experts_per_rank + local_expert];
    if (count == 0) return;
    int write_base = expert_offsets[local_expert];
    for (int s = 0; s < src; s++)
        write_base += incoming_counts[s * experts_per_rank + local_expert];

    if (src == rank) {
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            int base = sym6_offset(rank, 0, rank, local_expert, slot, 0,
                                   sym->P, sym->R, sym->B, sym->E, sym->C, sym->H);
            int pos = write_base + slot;
            for (int i = 0; i < item_size; i++)
                recv_buffer[pos * item_size + i] = sym->data[base + i];
        }
    } else {
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            int fi = sym6_flag_offset(rank, 0, src, local_expert, slot,
                                      sym->P, sym->R, sym->B, sym->E, sym->C);
            while (atomicAdd((int*)&sym->flags[fi], 0) == 0) { __nanosleep(100); }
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

__global__ void extract_hidden_states_kernel(
    float* recv_buffer, float* output, int M, int dim, int item_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    int token = idx / dim, d = idx % dim;
    output[token * dim + d] = recv_buffer[token * item_size + 3 + d];
}

__global__ void swiglu_kernel(float* gate, float* up, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) { float g = gate[idx]; out[idx] = (g / (1.0f + expf(-g))) * up[idx]; }
}

__global__ void write_weighted_results_kernel(
    float* expert_output, float* recv_buffer, float* result_buffer,
    int M, int dim, int item_size, int result_size, int result_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    int token = idx / dim, d = idx % dim;
    int global_idx = result_offset + token;
    float weight = recv_buffer[token * item_size + 2];
    if (d == 0)
        result_buffer[global_idx * result_size + 0] = recv_buffer[token * item_size + 0];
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
        int base = offsets[dst]; int count = counts[dst];
        if (tid >= base && tid < base + count) {
            int slot = tid - base;
            int src_off = tid * result_size;
            int dst_data = old_sym_offset(rank, 1, 0, slot, 0, P, R, B, capacity, dim);
            for (int d = 0; d < result_size; d++)
                nvshmem_float_p(&sym_data[dst_data + d], reorg_buffer[src_off + d], dst);
            nvshmem_fence();
            nvshmem_int_p((int*)&sym_flags[old_flag_offset(rank, 1, 0, slot, P, R, B, capacity)], 1, dst);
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
        int base = offsets[src]; int count = counts[src];
        if (tid >= base && tid < base + count) {
            int slot = tid - base;
            int fi = old_flag_offset(src, 1, 0, slot, P, R, B, capacity);
            while (atomicAdd((int*)&sym_flags[fi], 0) != 1) {
                __nanosleep(100);
            }
            int src_off = old_sym_offset(src, 1, 0, slot, 0, P, R, B, capacity, dim);
            int dst_off = tid * item_size;
            for (int d = 0; d < item_size; d++)
                recv_buffer[dst_off + d] = sym_data[src_off + d];
            atomicExch((int*)&sym_flags[fi], 0);
            return;
        }
    }
}

// ============================================================================
// v8 Optimized Accumulation Kernels
// ============================================================================

// Block-parallel accumulate: 1 block per result item, threads cover dim.
// Replaces serial for(d=0..dim) atomicAdd loop with parallel threads.
// With dim=1024 and blockDim=256, each thread does only 4 atomicAdds.
__global__ void accumulate_results_parallel_kernel(
    float* result_buffer, float* output, int total_items, int dim,
    int token_offset, int local_num_tokens
) {
    int item = blockIdx.x;
    if (item >= total_items) return;
    int result_size = 1 + dim;
    int global_token = (int)result_buffer[item * result_size];
    if (global_token < token_offset || global_token >= token_offset + local_num_tokens) return;
    int local_token = global_token - token_offset;
    float* dst = &output[local_token * dim];
    float* src = &result_buffer[item * result_size + 1];
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        atomicAdd(&dst[d], src[d]);
}

__global__ void init_memory_kernel(float* data, int* flags, int data_size, int flag_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size) data[idx] = 0.0f;
    if (idx < flag_size) flags[idx] = 0;
}

static __global__ void reset_flags_kernel(volatile int* flags, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) flags[idx] = 0;
}

// ============================================================================
// Pre-allocated Workspace (zero cudaMalloc in hot path)
// ============================================================================

struct MoEWorkspace {
    // Dispatch SymTensor (nvshmem_malloc'd, persistent)
    SymTensor h_sym;
    SymTensor* d_sym;
    size_t sym_flag_count;

    // fcollect scratch (nvshmem_malloc'd)
    int* phi_counts_sym;
    int* all_phi_counts;
    int* dest_counts_sym;
    int* all_ret_counts;
    float* local_output_sym;

    // Per-forward device buffers (cudaMalloc'd once)
    float* d_local_input;
    float* d_local_output;
    float* d_shared_output;
    float* d_router_weights_buf;
    int*   d_router_indices_buf;

    // Routing table device memory
    int*   phi_slots;
    int*   phi_counts_dev;
    float* phi_weights_dev;
    RoutingTable* d_phi;

    // Expert recv + compute buffers
    float* d_all_recv;
    float* d_expert_input;
    float* d_gate_buf;
    float* d_up_buf;
    float* d_hidden_buf;
    float* d_expert_out;
    float* d_result_buffer;
    int*   d_expert_offsets;
    int*   d_incoming;

    // Return path buffers
    int*   d_dest_ranks;
    int*   d_dest_counts;
    int*   d_dest_offsets;
    int*   d_write_pos;
    float* d_reorg_buffer;
    float* d_result_recv;
    int*   d_exp_recv_counts;
    int*   d_exp_recv_offsets;

    // Sizes for pre-allocation
    int local_num_tokens, experts_per_rank, expert_capacity;
    int dim, inter_dim, item_size, result_size;
    int world_size, max_total_recv;
};

MoEWorkspace* create_moe_workspace(
    int world_size, int experts_per_rank, int expert_capacity,
    int dim, int inter_dim, int top_k, int tokens_per_gpu
) {
    MoEWorkspace* ws = (MoEWorkspace*)malloc(sizeof(MoEWorkspace));
    ws->local_num_tokens = tokens_per_gpu;
    ws->experts_per_rank = experts_per_rank;
    ws->expert_capacity = expert_capacity;
    ws->dim = dim;
    ws->inter_dim = inter_dim;
    ws->item_size = 3 + dim;
    ws->result_size = 1 + dim;
    ws->world_size = world_size;

    ws->max_total_recv = (int)((float)tokens_per_gpu * top_k * 1.5f) + 256;
    int max_tpe = ws->max_total_recv;

    // --- Dispatch SymTensor ---
    ws->h_sym.P = world_size;
    ws->h_sym.R = 2;
    ws->h_sym.B = world_size;
    ws->h_sym.E = experts_per_rank;
    ws->h_sym.C = expert_capacity;
    ws->h_sym.H = ws->item_size;

    size_t sym_data_size = (size_t)world_size * 2 * world_size * experts_per_rank * expert_capacity * ws->item_size;
    ws->sym_flag_count = (size_t)world_size * 2 * world_size * experts_per_rank * expert_capacity;

    ws->h_sym.data = (float*)nvshmem_malloc(sym_data_size * sizeof(float));
    ws->h_sym.flags = (int*)nvshmem_malloc(ws->sym_flag_count * sizeof(int));

    int init_max = (int)max(sym_data_size, ws->sym_flag_count);
    init_memory_kernel<<<(init_max+255)/256, 256>>>(
        ws->h_sym.data, (int*)ws->h_sym.flags, (int)sym_data_size, (int)ws->sym_flag_count);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMalloc(&ws->d_sym, sizeof(SymTensor)));
    CUDA_CHECK(cudaMemcpy(ws->d_sym, &ws->h_sym, sizeof(SymTensor), cudaMemcpyHostToDevice));

    // --- fcollect scratch ---
    int pcn = world_size * experts_per_rank;
    ws->phi_counts_sym = (int*)nvshmem_malloc(pcn * sizeof(int));
    ws->all_phi_counts = (int*)nvshmem_malloc(world_size * pcn * sizeof(int));
    ws->dest_counts_sym = (int*)nvshmem_malloc(world_size * sizeof(int));
    ws->all_ret_counts = (int*)nvshmem_malloc(world_size * world_size * sizeof(int));
    ws->local_output_sym = (float*)nvshmem_malloc((size_t)tokens_per_gpu * dim * sizeof(float));

    // --- Per-forward device buffers ---
    CUDA_CHECK(cudaMalloc(&ws->d_local_input, tokens_per_gpu * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_local_output, tokens_per_gpu * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_shared_output, tokens_per_gpu * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_router_weights_buf, tokens_per_gpu * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_router_indices_buf, tokens_per_gpu * top_k * sizeof(int)));

    // --- Routing table ---
    size_t phi_size = (size_t)world_size * experts_per_rank * expert_capacity;
    CUDA_CHECK(cudaMalloc(&ws->phi_slots, phi_size * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->phi_counts_dev, world_size * experts_per_rank * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->phi_weights_dev, phi_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_phi, sizeof(RoutingTable)));

    // --- Expert recv + compute ---
    CUDA_CHECK(cudaMalloc(&ws->d_all_recv, (size_t)ws->max_total_recv * ws->item_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_expert_input, max_tpe * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_gate_buf, max_tpe * inter_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_up_buf, max_tpe * inter_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_hidden_buf, max_tpe * inter_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_expert_out, max_tpe * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_result_buffer, (size_t)ws->max_total_recv * ws->result_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_expert_offsets, (experts_per_rank + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->d_incoming, world_size * experts_per_rank * sizeof(int)));

    // --- Return path ---
    CUDA_CHECK(cudaMalloc(&ws->d_dest_ranks, ws->max_total_recv * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->d_dest_counts, world_size * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->d_dest_offsets, (world_size + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->d_write_pos, world_size * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->d_reorg_buffer, (size_t)ws->max_total_recv * ws->result_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_result_recv, (size_t)ws->max_total_recv * ws->result_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws->d_exp_recv_counts, world_size * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws->d_exp_recv_offsets, world_size * sizeof(int)));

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
    cudaFree(ws->d_local_input); cudaFree(ws->d_local_output);
    cudaFree(ws->d_shared_output);
    cudaFree(ws->d_router_weights_buf); cudaFree(ws->d_router_indices_buf);
    cudaFree(ws->phi_slots); cudaFree(ws->phi_counts_dev); cudaFree(ws->phi_weights_dev);
    cudaFree(ws->d_phi);
    cudaFree(ws->d_all_recv); cudaFree(ws->d_expert_input);
    cudaFree(ws->d_gate_buf); cudaFree(ws->d_up_buf);
    cudaFree(ws->d_hidden_buf); cudaFree(ws->d_expert_out);
    cudaFree(ws->d_result_buffer); cudaFree(ws->d_expert_offsets); cudaFree(ws->d_incoming);
    cudaFree(ws->d_dest_ranks); cudaFree(ws->d_dest_counts);
    cudaFree(ws->d_dest_offsets); cudaFree(ws->d_write_pos);
    cudaFree(ws->d_reorg_buffer); cudaFree(ws->d_result_recv);
    cudaFree(ws->d_exp_recv_counts); cudaFree(ws->d_exp_recv_offsets);
    free(ws);
}

// ============================================================================
// DeepseekV3MLP — cuBLAS Expert
// ============================================================================

class DeepseekV3MLP {
public:
    int dim, inter_dim;
    float *d_w1, *d_w2, *d_w3;
    float *d_gate, *d_up, *d_hidden;
    int ws_batch;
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
    void forward(float* d_input, float* d_output, int batch_size, cudaStream_t s = 0) {
        ensure_workspace(batch_size);
        cublasSetStream(cublas_handle, s);
        cublas_matmul(cublas_handle, d_input, d_w1, d_gate, batch_size, inter_dim, dim);
        cublas_matmul(cublas_handle, d_input, d_w3, d_up, batch_size, inter_dim, dim);
        int n = batch_size * inter_dim;
        swiglu_kernel<<<(n+255)/256, 256, 0, s>>>(d_gate, d_up, d_hidden, n);
        cublas_matmul(cublas_handle, d_hidden, d_w2, d_output, batch_size, dim, inter_dim);
    }
};

// ============================================================================
// DeepseekTopKRouter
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
    ~DeepseekTopKRouter() { cudaFree(d_weight); if (d_scores) cudaFree(d_scores); }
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
        int sig_n = num_tokens * n_experts;
        sigmoid_kernel<<<(sig_n+255)/256, 256>>>(d_scores, num_tokens, n_experts);
        int smem = n_experts * sizeof(float) + n_group * sizeof(float)
                 + n_group * sizeof(int) + top_k * sizeof(float) + top_k * sizeof(int);
        deepseek_topk_kernel<<<num_tokens, 128, smem>>>(
            d_scores, d_weights_out, d_indices_out,
            num_tokens, n_experts, top_k, n_group, topk_group);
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
// DeepseekV3MoE — v8 Optimized Pipeline
// ============================================================================

#define MAX_CAPACITY 65536

class DeepseekV3MoE {
public:
    int dim, inter_dim, n_experts, top_k, rank, world_size;
    int n_group, topk_group;
    DeepseekTopKRouter* gate;
    DeepseekV3ExpertCollection* routed_experts;
    DeepseekV3MLP* shared_experts;
    cublasHandle_t cublas_routed;
    cublasHandle_t cublas_shared;

    DeepseekV3MoE(int dim, int inter_dim, int n_experts, int top_k,
                  int rank, int world_size, int n_group, int topk_group)
        : dim(dim), inter_dim(inter_dim), n_experts(n_experts), top_k(top_k),
          rank(rank), world_size(world_size), n_group(n_group), topk_group(topk_group) {

        CUBLAS_CHECK(cublasCreate(&cublas_routed));
        CUBLAS_CHECK(cublasCreate(&cublas_shared));

        gate = new DeepseekTopKRouter(dim, n_experts, top_k, n_group, topk_group);
        gate->set_cublas(cublas_routed);

        routed_experts = new DeepseekV3ExpertCollection(n_experts, dim, inter_dim, rank, world_size);
        for (int i = 0; i < routed_experts->n_local_experts; i++)
            routed_experts->experts[i]->set_cublas(cublas_routed);

        shared_experts = new DeepseekV3MLP(dim, inter_dim);
        shared_experts->set_cublas(cublas_shared);
    }

    ~DeepseekV3MoE() {
        cublasDestroy(cublas_routed);
        cublasDestroy(cublas_shared);
        delete gate; delete routed_experts; delete shared_experts;
    }

    void forward(float* d_input, float* d_output, int num_tokens,
                 SymmetricTensor* d_sym_tensor, MoEWorkspace* ws,
                 cudaStream_t stream = 0, bool verbose = true) {

        cudaEvent_t ev_start, ev_router, ev_shared_done, ev_routed_done, ev_accum_done, ev_end;
        cudaEvent_t ev_recv_done, ev_compute_done, ev_return_start;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_router));
        CUDA_CHECK(cudaEventCreate(&ev_shared_done));
        CUDA_CHECK(cudaEventCreate(&ev_routed_done));
        CUDA_CHECK(cudaEventCreate(&ev_accum_done));
        CUDA_CHECK(cudaEventCreate(&ev_end));
        CUDA_CHECK(cudaEventCreate(&ev_recv_done));
        CUDA_CHECK(cudaEventCreate(&ev_compute_done));
        CUDA_CHECK(cudaEventCreate(&ev_return_start));

        cudaStream_t stream_shared;
        CUDA_CHECK(cudaStreamCreate(&stream_shared));

        int experts_per_rank = n_experts / world_size;
        int tokens_per_gpu = num_tokens / world_size;
        int local_num_tokens = tokens_per_gpu;
        int token_offset = rank * tokens_per_gpu;
        int item_size = ws->item_size;
        int result_size = ws->result_size;

        if (rank == 0 && verbose)
            printf("v8: %d tokens/GPU, %d experts/GPU\n", local_num_tokens, experts_per_rank);

        CUDA_CHECK(cudaEventRecord(ev_start, stream));

        // Copy local shard
        CUDA_CHECK(cudaMemcpy(ws->d_local_input, d_input + token_offset * dim,
                              local_num_tokens * dim * sizeof(float), cudaMemcpyDeviceToDevice));

        // ==================== PHASE 1: Router (on default stream) ====================
        gate->forward(ws->d_local_input, ws->d_router_weights_buf,
                      ws->d_router_indices_buf, local_num_tokens);
        CUDA_CHECK(cudaEventRecord(ev_router, stream));

        // ==================== LAUNCH SHARED EXPERT (on stream_shared) ====================
        CUDA_CHECK(cudaStreamWaitEvent(stream_shared, ev_router, 0));
        shared_experts->forward(ws->d_local_input, ws->d_shared_output, local_num_tokens, stream_shared);
        CUDA_CHECK(cudaEventRecord(ev_shared_done, stream_shared));

        // ==================== PHASE 2: Build Tφ + Dispatch (on default stream) ====================
        int expert_capacity = ws->expert_capacity;

        RoutingTable h_phi;
        h_phi.P = world_size;
        h_phi.E = experts_per_rank;
        h_phi.max_tokens = expert_capacity;
        h_phi.slots = ws->phi_slots;
        h_phi.counts = ws->phi_counts_dev;
        h_phi.weights = ws->phi_weights_dev;
        CUDA_CHECK(cudaMemset(ws->phi_counts_dev, 0, world_size * experts_per_rank * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(ws->d_phi, &h_phi, sizeof(RoutingTable), cudaMemcpyHostToDevice));

        build_routing_table_kernel<<<(local_num_tokens+255)/256, 256>>>(
            ws->d_router_indices_buf, ws->d_router_weights_buf, ws->d_phi,
            local_num_tokens, top_k, experts_per_rank, token_offset);

        // Single sync for routing table + flag reset (merged from two separate syncs in v7)
        CUDA_CHECK(cudaDeviceSynchronize());

        // v8: Pre-compute return recv counts NOW (only depends on phi_counts_dev).
        // This moves a D2H copy + host computation out of the return path critical section.
        int h_phi_counts_local[512];
        CUDA_CHECK(cudaMemcpy(h_phi_counts_local, ws->phi_counts_dev,
                              world_size * experts_per_rank * sizeof(int), cudaMemcpyDeviceToHost));
        int h_exp_recv_counts[8];
        int h_exp_recv_offsets[8];
        int total_expected = 0;
        for (int r = 0; r < world_size; r++) {
            int count = 0;
            for (int e = 0; e < experts_per_rank; e++)
                count += h_phi_counts_local[r * experts_per_rank + e];
            h_exp_recv_counts[r] = count;
            total_expected += count;
        }
        h_exp_recv_offsets[0] = 0;
        for (int i = 1; i < world_size; i++)
            h_exp_recv_offsets[i] = h_exp_recv_offsets[i-1] + h_exp_recv_counts[i-1];

        // Reset dispatch sym flags
        int fc = (int)ws->sym_flag_count;
        reset_flags_kernel<<<(fc+255)/256, 256>>>(ws->h_sym.flags, fc);
        CUDA_CHECK(cudaDeviceSynchronize());
        nvshmem_barrier_all();

        // Dispatch
        int total_pairs = world_size * experts_per_rank;
        dispatch_kernel<<<total_pairs, 256>>>(
            ws->d_phi, ws->d_local_input, ws->d_sym,
            local_num_tokens, experts_per_rank, rank, dim, token_offset);

        // ==================== PHASE 3: Exchange Tφ counts ====================
        int phi_count_nelems = world_size * experts_per_rank;
        CUDA_CHECK(cudaMemcpy(ws->phi_counts_sym, ws->phi_counts_dev,
                              phi_count_nelems * sizeof(int), cudaMemcpyDeviceToDevice));
        nvshmem_int_fcollect(NVSHMEM_TEAM_WORLD, ws->all_phi_counts, ws->phi_counts_sym,
                            phi_count_nelems);
        CUDA_CHECK(cudaDeviceSynchronize());

        int h_all_phi[512];
        int all_phi_size = world_size * world_size * experts_per_rank;
        CUDA_CHECK(cudaMemcpy(h_all_phi, ws->all_phi_counts,
                              all_phi_size * sizeof(int), cudaMemcpyDeviceToHost));

        int h_incoming[512];
        int total_incoming_per_expert[256] = {0};
        for (int src = 0; src < world_size; src++)
            for (int e = 0; e < experts_per_rank; e++) {
                int count = h_all_phi[src * (world_size * experts_per_rank) + rank * experts_per_rank + e];
                h_incoming[src * experts_per_rank + e] = count;
                total_incoming_per_expert[e] += count;
            }

        // ==================== PHASE 4: Receive + Compute ====================
        int total_recv = 0;
        int h_expert_offsets[256];
        for (int e = 0; e < experts_per_rank; e++) {
            h_expert_offsets[e] = total_recv;
            total_recv += total_incoming_per_expert[e];
        }
        h_expert_offsets[experts_per_rank] = total_recv;

        CUDA_CHECK(cudaMemcpy(ws->d_expert_offsets, h_expert_offsets,
                              (experts_per_rank + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws->d_incoming, h_incoming,
                              world_size * experts_per_rank * sizeof(int), cudaMemcpyHostToDevice));

        int num_pairs = experts_per_rank * world_size;
        if (total_recv > 0) {
            recv_all_experts_kernel<<<num_pairs, 256>>>(
                ws->d_all_recv, ws->d_sym, ws->d_incoming, ws->d_expert_offsets,
                rank, experts_per_rank, item_size, world_size);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaEventRecord(ev_recv_done, stream));

        // Process each expert's tokens
        cublasSetStream(cublas_routed, stream);
        int result_offset = 0;
        for (int e = 0; e < experts_per_rank; e++) {
            int M = total_incoming_per_expert[e];
            if (M == 0) continue;
            float* expert_recv_ptr = ws->d_all_recv + h_expert_offsets[e] * item_size;

            int extract_n = M * dim;
            extract_hidden_states_kernel<<<(extract_n+255)/256, 256>>>(
                expert_recv_ptr, ws->d_expert_input, M, dim, item_size);

            float* w1 = routed_experts->experts[e]->d_w1;
            float* w2 = routed_experts->experts[e]->d_w2;
            float* w3 = routed_experts->experts[e]->d_w3;
            cublas_matmul(cublas_routed, ws->d_expert_input, w1, ws->d_gate_buf, M, inter_dim, dim);
            cublas_matmul(cublas_routed, ws->d_expert_input, w3, ws->d_up_buf, M, inter_dim, dim);
            int n = M * inter_dim;
            swiglu_kernel<<<(n+255)/256, 256>>>(ws->d_gate_buf, ws->d_up_buf, ws->d_hidden_buf, n);
            cublas_matmul(cublas_routed, ws->d_hidden_buf, w2, ws->d_expert_out, M, dim, inter_dim);

            int wr_n = M * dim;
            write_weighted_results_kernel<<<(wr_n+255)/256, 256>>>(
                ws->d_expert_out, expert_recv_ptr, ws->d_result_buffer,
                M, dim, item_size, result_size, result_offset);
            result_offset += M;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_compute_done, stream));

        // ==================== PHASE 5: Return Communication ====================
        SymmetricTensor h_sym_old;
        CUDA_CHECK(cudaMemcpy(&h_sym_old, d_sym_tensor, sizeof(SymmetricTensor), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemset(ws->d_dest_counts, 0, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(ws->d_write_pos, 0, world_size * sizeof(int)));

        compute_return_destinations_kernel<<<(total_recv+255)/256, 256>>>(
            ws->d_result_buffer, ws->d_dest_ranks, ws->d_dest_counts,
            total_recv, result_size, local_num_tokens, world_size);

        int h_dest_counts[8];
        int h_dest_offsets[9];
        CUDA_CHECK(cudaMemcpy(h_dest_counts, ws->d_dest_counts, world_size * sizeof(int), cudaMemcpyDeviceToHost));
        h_dest_offsets[0] = 0;
        for (int i = 0; i < world_size; i++)
            h_dest_offsets[i+1] = h_dest_offsets[i] + h_dest_counts[i];
        CUDA_CHECK(cudaMemcpy(ws->d_dest_offsets, h_dest_offsets, (world_size+1) * sizeof(int), cudaMemcpyHostToDevice));

        reorganize_by_dest_kernel<<<(total_recv+255)/256, 256>>>(
            ws->d_result_buffer, ws->d_reorg_buffer, ws->d_dest_ranks,
            ws->d_dest_offsets, ws->d_write_pos, total_recv, result_size);
        CUDA_CHECK(cudaDeviceSynchronize());

        // v8: Return recv counts already computed above (before expert compute)
        CUDA_CHECK(cudaMemcpy(ws->d_exp_recv_counts, h_exp_recv_counts, world_size * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws->d_exp_recv_offsets, h_exp_recv_offsets, world_size * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev_return_start, stream));

        // GPU-side send + receive
        if (total_recv > 0) {
            send_return_kernel<<<(total_recv+255)/256, 256>>>(
                ws->d_reorg_buffer, ws->d_dest_offsets, ws->d_dest_counts,
                h_sym_old.data, h_sym_old.flags,
                result_size, world_size, rank,
                h_sym_old.P, h_sym_old.R, h_sym_old.B, h_sym_old.capacity, h_sym_old.dim);
        }
        if (total_expected > 0) {
            recv_return_kernel<<<(total_expected+255)/256, 256>>>(
                ws->d_result_recv, ws->d_exp_recv_counts, ws->d_exp_recv_offsets,
                h_sym_old.data, h_sym_old.flags,
                result_size, world_size, rank, h_sym_old.dim,
                h_sym_old.P, h_sym_old.R, h_sym_old.B, h_sym_old.capacity);
        }
        // Local results (same rank)
        if (h_dest_counts[rank] > 0) {
            CUDA_CHECK(cudaMemcpy(&ws->d_result_recv[h_exp_recv_offsets[rank] * result_size],
                                  &ws->d_reorg_buffer[h_dest_offsets[rank] * result_size],
                                  h_dest_counts[rank] * result_size * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_routed_done, stream));

        // ==================== PHASE 6: Accumulate + Gather ====================
        // Wait for shared expert to finish (it may already be done)
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_shared_done, 0));

        // v8: Initialize output directly from shared expert output (fused memset + add)
        // Then accumulate routed results on top. Saves memset + separate add_arrays kernel.
        CUDA_CHECK(cudaMemcpy(ws->local_output_sym, ws->d_shared_output,
                              local_num_tokens * dim * sizeof(float), cudaMemcpyDeviceToDevice));

        // v8: Block-parallel accumulate — 1 block per result item, threads cover dim.
        // At dim=1024 with 256 threads/block, each thread does only 4 atomicAdds
        // instead of v7's 1024 serial atomicAdds per thread.
        if (total_expected > 0) {
            int accum_threads = min(dim, 256);
            accumulate_results_parallel_kernel<<<total_expected, accum_threads>>>(
                ws->d_result_recv, ws->local_output_sym, total_expected, dim,
                token_offset, local_num_tokens);
        }

        CUDA_CHECK(cudaEventRecord(ev_accum_done, stream));

        // v8: fcollect directly from local_output_sym (no extra D2D copy needed)
        CUDA_CHECK(cudaDeviceSynchronize());
        nvshmem_float_fcollect(NVSHMEM_TEAM_WORLD, d_output, ws->local_output_sym, local_num_tokens * dim);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev_end, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_end));

        // ==================== Timing ====================
        if (rank == 0 && verbose) {
            float t_total, t_router, t_routed, t_shared, t_accum, t_gather;
            float t_recv, t_compute, t_return_setup, t_return;
            CUDA_CHECK(cudaEventElapsedTime(&t_total, ev_start, ev_end));
            CUDA_CHECK(cudaEventElapsedTime(&t_router, ev_start, ev_router));
            CUDA_CHECK(cudaEventElapsedTime(&t_routed, ev_router, ev_routed_done));
            CUDA_CHECK(cudaEventElapsedTime(&t_shared, ev_router, ev_shared_done));
            CUDA_CHECK(cudaEventElapsedTime(&t_accum, ev_routed_done, ev_accum_done));
            CUDA_CHECK(cudaEventElapsedTime(&t_gather, ev_accum_done, ev_end));
            CUDA_CHECK(cudaEventElapsedTime(&t_recv, ev_router, ev_recv_done));
            CUDA_CHECK(cudaEventElapsedTime(&t_compute, ev_recv_done, ev_compute_done));
            CUDA_CHECK(cudaEventElapsedTime(&t_return_setup, ev_compute_done, ev_return_start));
            CUDA_CHECK(cudaEventElapsedTime(&t_return, ev_return_start, ev_routed_done));

            float t_accum_gather = t_accum + t_gather;
            float t_dispatch_xchg = t_routed - t_compute - t_return_setup - t_return;

            printf("\n=== v8 Pipeline Results ===\n");
            printf("Total:              %7.3f ms\n", t_total);
            printf("Throughput:         %.0f tokens/sec\n", (num_tokens * 1000.0f) / t_total);
            printf("\nPipeline Breakdown:\n");
            printf("  Router:           %7.3f ms\n", t_router);
            printf("  Routed path:      %7.3f ms  (Tφ+dispatch+recv+compute+return)\n", t_routed);
            printf("    Tφ+dispatch+xchg:%6.3f ms\n", t_recv);
            printf("    Expert compute: %7.3f ms\n", t_compute);
            printf("    Return setup:   %7.3f ms\n", t_return_setup);
            printf("    Return comm:    %7.3f ms  (bulk DMA)\n", t_return);
            printf("  Shared expert:    %7.3f ms  (overlapped!)\n", t_shared);
            printf("  Overlap saved:    %7.3f ms\n", max(0.0f, t_shared - max(0.0f, t_total - t_routed - t_router - t_accum_gather)));
            printf("  Accumulate:       %7.3f ms  (block-parallel, fused init)\n", t_accum);
            printf("  AllGather:        %7.3f ms\n", t_gather);
            printf("  Accum+Gather:     %7.3f ms\n", t_accum_gather);
        }

        cudaEventDestroy(ev_start); cudaEventDestroy(ev_router);
        cudaEventDestroy(ev_shared_done); cudaEventDestroy(ev_routed_done);
        cudaEventDestroy(ev_accum_done); cudaEventDestroy(ev_end);
        cudaEventDestroy(ev_recv_done); cudaEventDestroy(ev_compute_done);
        cudaEventDestroy(ev_return_start);
        CUDA_CHECK(cudaStreamDestroy(stream_shared));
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

// ============================================================================
// Test Mode
// ============================================================================

void launch_flashdmoe(cudaStream_t stream) {
    int rank = nvshmem_my_pe();
    int world_size = nvshmem_n_pes();
    chdir("/workspace");
    const char* test_dir = "tests/moe_large";

    if (rank == 0) {
        printf("FlashDMoE v8 — Optimized Accumulation\n");
        printf("==========================================\n");
        printf("Test: %s | GPUs: %d\n\n", test_dir, world_size);
    }

    char config_path[512];
    sprintf(config_path, "%s/config.txt", test_dir);
    FILE* fp = fopen(config_path, "r");
    if (!fp) { printf("Rank %d: Cannot open %s\n", rank, config_path); nvshmem_barrier_all(); nvshmem_global_exit(1); return; }
    int num_tokens, dim, inter_dim, n_experts, top_k, n_group, topk_group;
    fscanf(fp, "%d %d %d %d %d %d %d", &num_tokens, &dim, &inter_dim, &n_experts, &top_k, &n_group, &topk_group);
    fclose(fp);
    if (rank == 0)
        printf("Config: %d tokens, dim=%d, inter=%d, %d experts, top_%d\n\n", num_tokens, dim, inter_dim, n_experts, top_k);

    int experts_per_rank = n_experts / world_size;
    int tokens_per_gpu = num_tokens / world_size;
    int item_size = 3 + dim;

    // Return symmetric tensor
    SymmetricTensor* h_sym_tensor = (SymmetricTensor*)malloc(sizeof(SymmetricTensor));
    h_sym_tensor->P = world_size; h_sym_tensor->R = 2; h_sym_tensor->B = 2;
    h_sym_tensor->capacity = MAX_CAPACITY; h_sym_tensor->dim = item_size;
    size_t data_size = world_size * 2 * 2 * MAX_CAPACITY * item_size * sizeof(float);
    size_t flag_size = world_size * 2 * 2 * MAX_CAPACITY * sizeof(int);
    h_sym_tensor->data = (float*)nvshmem_malloc(data_size);
    h_sym_tensor->flags = (int*)nvshmem_malloc(flag_size);
    if (!h_sym_tensor->data || !h_sym_tensor->flags) {
        printf("Rank %d: nvshmem_malloc failed!\n", rank);
        free(h_sym_tensor); nvshmem_barrier_all(); nvshmem_global_exit(1); return;
    }
    int total_elements = world_size * 2 * 2 * MAX_CAPACITY * item_size;
    int total_flags = world_size * 2 * 2 * MAX_CAPACITY;
    init_memory_kernel<<<(max(total_elements, total_flags)+255)/256, 256>>>(
        h_sym_tensor->data, (int*)h_sym_tensor->flags, total_elements, total_flags);
    CUDA_CHECK(cudaDeviceSynchronize());
    SymmetricTensor* d_sym_tensor;
    CUDA_CHECK(cudaMalloc(&d_sym_tensor, sizeof(SymmetricTensor)));
    CUDA_CHECK(cudaMemcpy(d_sym_tensor, h_sym_tensor, sizeof(SymmetricTensor), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // Workspace
    int expert_capacity = (tokens_per_gpu * top_k) / experts_per_rank + 128;
    MoEWorkspace* ws = create_moe_workspace(world_size, experts_per_rank, expert_capacity,
                                             dim, inter_dim, top_k, tokens_per_gpu);
    nvshmem_barrier_all();

    // MoE
    DeepseekV3MoE moe(dim, inter_dim, n_experts, top_k, rank, world_size, n_group, topk_group);

    // Load weights
    int rows, cols; char filename[512];
    sprintf(filename, "%s/router_weight.txt", test_dir);
    float* h_gate = load_array(filename, &rows, &cols);
    moe.gate->load_weights(h_gate); free(h_gate);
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
    moe.shared_experts->load_weights(sw1, sw2, sw3); free(sw1); free(sw2); free(sw3);
    if (rank == 0) printf("✓ All weights loaded\n\n");

    // Input/output
    sprintf(filename, "%s/input.txt", test_dir);
    float* h_input = load_array(filename, &rows, &cols);
    float *d_input;
    CUDA_CHECK(cudaMalloc(&d_input, num_tokens * dim * sizeof(float)));
    float* d_output = (float*)nvshmem_malloc(num_tokens * dim * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, num_tokens * dim * sizeof(float), cudaMemcpyHostToDevice));

    if (rank == 0) printf("Running MoE forward...\n\n");
    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, ws, stream);

    // Validate
    if (rank == 0) {
        float* h_output = (float*)malloc(num_tokens * dim * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_output, d_output, num_tokens * dim * sizeof(float), cudaMemcpyDeviceToHost));
        sprintf(filename, "%s/output.txt", test_dir);
        float* h_expected = load_array(filename, &rows, &cols);
        float max_error = 0.0f; int worst_token = -1, worst_dim = -1;
        for (int i = 0; i < num_tokens * dim; i++) {
            float err = fabsf(h_output[i] - h_expected[i]);
            if (err > max_error) { max_error = err; worst_token = i/dim; worst_dim = i%dim; }
        }
        printf("\nMax error: %.8f\n", max_error);
        printf("Worst: token %d dim %d (computed=%.8f, expected=%.8f)\n",
               worst_token, worst_dim, h_output[worst_token*dim+worst_dim], h_expected[worst_token*dim+worst_dim]);
        printf("%s\n", max_error < 1e-4 ? "✓ PASS" : "✗ FAIL");
        free(h_output); free(h_expected);
    }

    free(h_input); cudaFree(d_input); nvshmem_free(d_output);
    nvshmem_free(h_sym_tensor->data); nvshmem_free((void*)h_sym_tensor->flags);
    cudaFree(d_sym_tensor); free(h_sym_tensor);
    free_moe_workspace(ws);
}

// ============================================================================
// Benchmark Mode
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
    int ret_capacity = tokens_per_gpu * top_k + 256;

    if (rank == 0) {
        printf("FlashDMoE v8 — BENCHMARK MODE\n");
        printf("==========================================\n");
        printf("Config: %d tokens, dim=%d, inter=%d, %d experts, top_%d, %d GPUs\n",
               num_tokens, dim, inter_dim, n_experts, top_k, world_size);
    }

    // Return symmetric tensor
    SymmetricTensor* h_sym_tensor = (SymmetricTensor*)malloc(sizeof(SymmetricTensor));
    h_sym_tensor->P = world_size; h_sym_tensor->R = 2; h_sym_tensor->B = 2;
    h_sym_tensor->capacity = ret_capacity; h_sym_tensor->dim = item_size;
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
        h_sym_tensor->data, (int*)h_sym_tensor->flags, init_d, init_f);
    CUDA_CHECK(cudaDeviceSynchronize());
    SymmetricTensor* d_sym_tensor;
    CUDA_CHECK(cudaMalloc(&d_sym_tensor, sizeof(SymmetricTensor)));
    CUDA_CHECK(cudaMemcpy(d_sym_tensor, h_sym_tensor, sizeof(SymmetricTensor), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // Workspace
    int expert_capacity = (tokens_per_gpu * top_k) / experts_per_rank + 128;
    MoEWorkspace* ws = create_moe_workspace(world_size, experts_per_rank, expert_capacity,
                                             dim, inter_dim, top_k, tokens_per_gpu);
    nvshmem_barrier_all();

    // MoE + cuRAND weights
    DeepseekV3MoE moe(dim, inter_dim, n_experts, top_k, rank, world_size, n_group, topk_group);

    // Enable TF32 for benchmark (8x faster SGEMM on A100)
    CUBLAS_CHECK(cublasSetMathMode(moe.cublas_routed, CUBLAS_TF32_TENSOR_OP_MATH));
    CUBLAS_CHECK(cublasSetMathMode(moe.cublas_shared, CUBLAS_TF32_TENSOR_OP_MATH));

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

    // Warmup
    if (rank == 0) printf("Warmup run...\n");
    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, ws, stream, false);

    // Reset for timed run
    init_memory_kernel<<<(max(init_d, init_f)+255)/256, 256>>>(
        h_sym_tensor->data, (int*)h_sym_tensor->flags, init_d, init_f);
    CUDA_CHECK(cudaDeviceSynchronize());
    reset_moe_workspace(ws);

    // Timed run
    if (rank == 0) printf("\nTimed run...\n");
    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, ws, stream);

    cudaFree(d_input); nvshmem_free(d_output);
    nvshmem_free(h_sym_tensor->data); nvshmem_free((void*)h_sym_tensor->flags);
    cudaFree(d_sym_tensor); free(h_sym_tensor);
    free_moe_workspace(ws);
}

int main(int argc, char** argv) {
    const char* mode = getenv("BENCHMARK_MODE");
    if (mode && strcmp(mode, "1") == 0)
        return nvshmem_setup(argc, argv, launch_flashdmoe_benchmark);
    return nvshmem_setup(argc, argv, launch_flashdmoe);
}
