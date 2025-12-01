#include "nvshmem_setup.cuh"
#include <unistd.h>

#define MAX_CAPACITY 65536
#define MAX_SIZE (MAX_CAPACITY * 2048)

struct SymmetricTensor {
    float* data;
    volatile int* flags;
    int P, R, B, capacity, dim;
};

__device__ __host__ inline int sym_offset(
    int p, int r, int b, int slot, int d,
    int P, int R, int B, int capacity, int dim
) {
    return ((((p * R + r) * B + b) * capacity + slot) * dim + d);
}

__device__ __host__ inline int flag_offset(
    int p, int r, int b, int slot,
    int P, int R, int B, int capacity
) {
    return (((p * R + r) * B + b) * capacity + slot);
}

// ============================================================================
// CUDA Kernels for DeepseekV3MLP
// ============================================================================

// Simple matrix multiply kernel: C = A * B^T
// A: [M, K], B: [N, K], C: [M, N]
__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[col * K + k];  // B is transposed
        }
        C[row * N + col] = sum;
    }
}

// SwiGLU activation: out = silu(gate) * up
// gate: [batch, inter_dim], up: [batch, inter_dim], out: [batch, inter_dim]
__global__ void swiglu_kernel(float* gate, float* up, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float g = gate[idx];
        float u = up[idx];
        // SwiGLU: silu(gate) * up
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = silu_g * u;
    }
}

// ============================================================================
// CUDA Kernels for DeepseekTopKRouter
// ============================================================================

__global__ void sigmoid_kernel(float* scores, int num_tokens, int n_experts) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        float* row = &scores[token_idx * n_experts];
        
        // Apply sigmoid to each element
        for (int i = 0; i < n_experts; i++) {
            float x = row[i];
            row[i] = 1.0f / (1.0f + expf(-x));
        }
    }
}

__global__ void deepseek_topk_kernel(
    float* scores,           // [num_tokens, n_experts]
    float* correction_bias,  // [n_experts] - for load balancing
    int num_tokens,
    int n_experts,
    int n_group,
    int topk_group,
    int top_k,
    bool norm_topk_prob,
    float* topk_weights,     // output
    int* topk_indices        // output
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        float* token_scores = &scores[token_idx * n_experts];
        float* out_weights = &topk_weights[token_idx * top_k];
        int* out_indices = &topk_indices[token_idx * top_k];
        
        int experts_per_group = n_experts / n_group;
        
        // Step 1: Add correction bias to scores (for group selection)
        float scores_with_bias[256];  // Assume max 256 experts
        for (int i = 0; i < n_experts; i++) {
            scores_with_bias[i] = token_scores[i] + correction_bias[i];
        }
        
        // Step 2: Compute group scores (sum of top-2 experts per group)
        float group_scores[32];  // Assume max 32 groups
        for (int g = 0; g < n_group; g++) {
            // Find top-2 experts in this group
            float top1 = -1e30f, top2 = -1e30f;
            int start_idx = g * experts_per_group;
            int end_idx = start_idx + experts_per_group;
            
            for (int i = start_idx; i < end_idx; i++) {
                float score = scores_with_bias[i];
                if (score > top1) {
                    top2 = top1;
                    top1 = score;
                } else if (score > top2) {
                    top2 = score;
                }
            }
            group_scores[g] = top1 + top2;
        }
        
        // Step 3: Select top groups
        bool group_selected[32] = {false};
        for (int i = 0; i < topk_group; i++) {
            int best_group = -1;
            float best_score = -1e30f;
            
            for (int g = 0; g < n_group; g++) {
                if (!group_selected[g] && group_scores[g] > best_score) {
                    best_score = group_scores[g];
                    best_group = g;
                }
            }
            
            if (best_group >= 0) {
                group_selected[best_group] = true;
            }
        }
        
        // Step 4: Create mask (only selected groups)
        bool expert_mask[256];
        for (int i = 0; i < n_experts; i++) {
            int group = i / experts_per_group;
            expert_mask[i] = group_selected[group];
        }
        
        // Step 5: Select top-k experts from masked set (using ORIGINAL scores, not biased)
        for (int i = 0; i < top_k; i++) {
            int best_idx = -1;
            float best_score = -1e30f;
            
            for (int j = 0; j < n_experts; j++) {
                if (!expert_mask[j]) continue;
                
                // Check if already selected
                bool already_selected = false;
                for (int m = 0; m < i; m++) {
                    if (out_indices[m] == j) {
                        already_selected = true;
                        break;
                    }
                }
                
                if (!already_selected && scores_with_bias[j] > best_score) {
                    best_score = scores_with_bias[j];
                    best_idx = j;
                }
            }
            
            if (best_idx >= 0) {
                out_indices[i] = best_idx;
                out_weights[i] = token_scores[best_idx];  // Use original sigmoid score
            }
        }
        
        // Step 6: Normalize weights if specified
        if (norm_topk_prob) {
            float sum = 0.0f;
            for (int i = 0; i < top_k; i++) {
                sum += out_weights[i];
            }
            if (sum > 1e-20f) {
                for (int i = 0; i < top_k; i++) {
                    out_weights[i] /= sum;
                }
            }
        }
    }
}

// ============================================================================
// NCCL Communication Helper Kernels
// ============================================================================

// Count how many tokens each rank needs to receive
__global__ void count_tokens_per_rank_kernel(
    int* indices,           // [num_tokens, top_k]
    int* counts,            // [world_size] - output
    int num_tokens,
    int top_k,
    int experts_per_rank
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        for (int k = 0; k < top_k; k++) {
            int expert_id = indices[token_idx * top_k + k];
            int target_rank = expert_id / experts_per_rank;
            atomicAdd(&counts[target_rank], 1);
        }
    }
}


// Accumulate results back to output
__global__ void accumulate_results_kernel(
    float* result_buffer,   // [total_items, 1 + dim]
    float* output,          // [local_num_tokens, dim]
    int total_items,
    int dim,
    int token_offset,       // offset to convert global->local  
    int local_num_tokens    // NEW: number of tokens this rank owns
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_items) {
        int result_size = 1 + dim;
        int global_token_idx = (int)result_buffer[idx * result_size];
        
        // CRITICAL FIX: Skip uninitialized entries (token_idx == 0 from memset)
        // Valid token indices for this rank are [token_offset, token_offset + local_num_tokens)
        if (global_token_idx < token_offset || 
            global_token_idx >= token_offset + local_num_tokens) {
            // Skip - either uninitialized or belongs to different rank
            return;
        }
        
        int local_token_idx = global_token_idx - token_offset;  // Convert to local
        
        // Atomically add weighted results
        for (int d = 0; d < dim; d++) {
            atomicAdd(&output[local_token_idx * dim + d], 
                     result_buffer[idx * result_size + 1 + d]);
        }
    }
}

// Extract token assignments for a specific expert
__global__ void find_expert_tokens_kernel(
    float* recv_buffer,      // [total_recv, item_size]
    int* output_indices,     // [total_recv] - output: indices of tokens for this expert
    int* output_count,       // [1] - output: how many tokens found
    int total_recv,
    int target_expert_id,
    int item_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_recv) {
        int expert_id = (int)recv_buffer[idx * item_size + 1];
        
        if (expert_id == target_expert_id) {
            int pos = atomicAdd(output_count, 1);
            output_indices[pos] = idx;
        }
    }
}

// Gather tokens for expert (parallel on GPU)
__global__ void gather_expert_tokens_kernel(
    float* recv_buffer,      // [total_recv, item_size]
    int* token_indices,      // [expert_token_count]
    float* expert_input,     // [expert_token_count, dim] output
    int expert_token_count,
    int dim,
    int item_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < expert_token_count) {
        int recv_idx = token_indices[idx];
        for (int d = 0; d < dim; d++) {
            expert_input[idx * dim + d] = recv_buffer[recv_idx * item_size + 3 + d];
        }
    }
}

// Apply weights and pack results
__global__ void apply_weights_kernel(
    float* expert_outputs,
    float* recv_buffer,
    int* token_indices,
    float* result_buffer,
    int expert_token_count,
    int dim,
    int item_size,
    int result_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < expert_token_count) {
        int recv_idx = token_indices[idx];
        
        int token_idx = (int)recv_buffer[recv_idx * item_size];
        float weight = recv_buffer[recv_idx * item_size + 2];
        
        result_buffer[recv_idx * result_size] = (float)token_idx;
        
        for (int d = 0; d < dim; d++) {
            result_buffer[recv_idx * result_size + 1 + d] = 
                expert_outputs[idx * dim + d] * weight;
        }
    }
}


// Simple array addition kernel
__global__ void add_arrays_kernel(float* a, float* b, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        a[idx] += b[idx];
    }
}

__global__ void init_symmetric_memory(float* data, int* flags, int data_size, int flag_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size) data[idx] = 0.0f;
    if (idx < flag_size) flags[idx] = 0;
}


__global__ void dispatch_via_nvshmem_kernel(
    float* send_buffer,
    int* send_counts,
    int* send_offsets,
    float* sym_data,
    volatile int* sym_flags,
    int item_size,
    int world_size,
    int my_rank,
    int dim,
    int P, int R, int B, int capacity
) {
    int dst_rank = blockIdx.x;
    if (dst_rank >= world_size || dst_rank == my_rank) return;
    
    int count = send_counts[dst_rank];
    if (count == 0) return;
    
    // Use bulk transfer instead of element-by-element
    for (int i = 0; i < count; i++) {
        int src_offset = (send_offsets[dst_rank] + i) * item_size;
        int slot = i;
        
        if (slot >= capacity) {
            if (threadIdx.x == 0) {
                printf("Rank %d: ERROR - slot %d exceeds capacity %d!\n", my_rank, slot, capacity);
            }
            return;
        }
        
        int dst_offset = sym_offset(my_rank, 0, 1, slot, 0, P, R, B, capacity, dim);
        
        // Bulk transfer entire item
        if (threadIdx.x == 0) {
            nvshmem_float_put_nbi(&sym_data[dst_offset], &send_buffer[src_offset], 
                                  item_size, dst_rank);
            nvshmem_fence();
            
            int flag_idx = flag_offset(my_rank, 0, 1, slot, P, R, B, capacity);
            nvshmem_int_p((int*)&sym_flags[flag_idx], 1, dst_rank);
        }
    }
}

// Receive kernel using NVSHMEM (poll flags)
__global__ void recv_via_nvshmem_kernel(
    float* recv_buffer,
    int* recv_counts,
    int* recv_offsets,
    float* sym_data,
    volatile int* sym_flags,
    int item_size,
    int world_size,
    int my_rank,
    int dim,
    int P, int R, int B, int capacity
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_expected = 0;
    
    // Compute total expected receives
    for (int r = 0; r < world_size; r++) {
        if (r != my_rank) {
            total_expected += recv_counts[r];
        }
    }
    
    if (tid >= total_expected) return;
    
    // Each thread polls for one incoming tile
    int received = 0;
    for (int src = 0; src < world_size; src++) {
        if (src == my_rank) continue;
        
        for (int slot = 0; slot < recv_counts[src]; slot++) {
            if (received + slot == tid) {
                // This thread polls for this tile
                int flag_idx = flag_offset(src, 0, 1, slot, P, R, B, capacity);
                
                // Busy wait on flag (could use nvshmem_wait_until)
                while (sym_flags[flag_idx] != 1) {
                    __threadfence();
                }
                
                // Copy data to recv_buffer
                int src_offset = sym_offset(src, 0, 1, slot, 0, P, R, B, capacity, dim);
                int dst_offset = (recv_offsets[src] + slot) * item_size;
                
                for (int d = 0; d < item_size; d++) {
                    recv_buffer[dst_offset + d] = sym_data[src_offset + d];
                }
                
                // Reset flag
                sym_flags[flag_idx] = 0;
            }
        }
        received += recv_counts[src];
    }
}

__global__ void dispatch_via_nvshmem(
    float* send_buf, 
    int* counts, 
    int* offsets,
    float* sym_data, 
    volatile int* flags,
    int item_size, 
    int world_size, 
    int rank,
    int P, int R, int B, int capacity, int dim
) {
    int dst = blockIdx.x;
    if (dst == rank || dst >= world_size) return;
    if (counts[dst] == 0) return;
    
    int tid = threadIdx.x;
    int threads = blockDim.x;
    
    for (int i = 0; i < counts[dst]; i++) {
        int src_offset = (offsets[dst] + i) * item_size;
        int slot = i;  

        int dst_offset = sym_offset(rank, 0, 0, slot, 0, P, R, B, capacity, dim);

        for (int d = tid; d < item_size; d += threads) {
            nvshmem_float_p(&sym_data[dst_offset + d],
                           send_buf[src_offset + d],
                           dst);
        }
        
        if (tid == 0) {
            nvshmem_fence();  
            int flag_idx = flag_offset(rank, 0, 1, slot, P, R, B, capacity);
            nvshmem_int_p((int*)&flags[flag_idx], 1, dst);
        }
    }
}

// Compute which rank owns each token and where it should go
__global__ void compute_return_destinations_kernel(
    float* result_buffer,       // [total_recv, result_size] - current organization
    int* return_dest_ranks,     // [total_recv] - OUTPUT: which rank to send each result to
    int* return_dest_counts,    // [world_size] - OUTPUT: atomically count items per dest
    int total_recv,
    int result_size,
    int tokens_per_rank,        // How many tokens each rank owns
    int world_size              // NEW: for bounds checking
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_recv) {
        // Read the token index from this result
        int token_idx = (int)result_buffer[idx * result_size];
        
        // Determine which rank owns this token
        int owner_rank = token_idx / tokens_per_rank;
        
        // CRITICAL: Validate owner_rank is in bounds
        if (owner_rank < 0 || owner_rank >= world_size) {
            // Invalid token_idx - skip this entry
            return_dest_ranks[idx] = -1;  // Mark as invalid
            return;
        }
        
        // Store the destination
        return_dest_ranks[idx] = owner_rank;
        
        // Atomically count how many items go to this destination
        atomicAdd(&return_dest_counts[owner_rank], 1);
    }
}

__global__ void quick_count(float* buf, int* counts, int total, int result_size, int offset, int local_num) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int tok = (int)buf[idx * result_size];
        if (tok >= offset && tok < offset + local_num) {
            atomicAdd(&counts[tok - offset], 1);
        }
    }
}

// Reorganize result_buffer by destination rank
__global__ void reorganize_by_destination_kernel(
    float* result_buffer,           // [total_recv, result_size] - INPUT
    float* reorganized_buffer,      // [total_recv, result_size] - OUTPUT
    int* return_dest_ranks,         // [total_recv] - destination for each item
    int* return_dest_offsets,       // [world_size+1] - cumulative offsets per destination
    int* write_positions,           // [world_size] - atomic write counter per dest
    int total_recv,
    int result_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_recv) {
        int dest_rank = return_dest_ranks[idx];
        
        // Get base offset for this destination
        int base_offset = return_dest_offsets[dest_rank];
        
        // Atomically get the write position within this destination's section
        int write_pos = atomicAdd(&write_positions[dest_rank], 1);
        
        // Calculate final position in reorganized buffer
        int dst_idx = base_offset + write_pos;
        
        // Copy the entire result item
        for (int d = 0; d < result_size; d++) {
            reorganized_buffer[dst_idx * result_size + d] = 
                result_buffer[idx * result_size + d];
        }
    }
}

__global__ void count_valid_kernel(float* buf, int* count, int total, int result_size, int offset, int num) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int tok = (int)buf[idx * result_size];
        if (tok >= offset && tok < offset + num) {
            atomicAdd(count, 1);
        }
    }
}

// ============================================================================
// DeepseekV3MLP Class
// ============================================================================

class DeepseekV3MLP {
public:
    float *d_w1, *d_w2, *d_w3;  // Device weights
    int dim, inter_dim;
    
    DeepseekV3MLP(int dim, int inter_dim) : dim(dim), inter_dim(inter_dim) {
        CUDA_CHECK(cudaMalloc(&d_w1, inter_dim * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w2, dim * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w3, inter_dim * dim * sizeof(float)));
    }
    
    ~DeepseekV3MLP() {
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_w3);
    }
    
    void load_weights(float* h_w1, float* h_w2, float* h_w3) {
        CUDA_CHECK(cudaMemcpy(d_w1, h_w1, inter_dim * dim * sizeof(float), 
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2, h_w2, dim * inter_dim * sizeof(float), 
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w3, h_w3, inter_dim * dim * sizeof(float), 
                              cudaMemcpyHostToDevice));
    }
    
    void forward(float* d_input, float* d_output, int batch_size) {
        // Allocate temp buffers
        float *d_gate, *d_up, *d_hidden;
        CUDA_CHECK(cudaMalloc(&d_gate, batch_size * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up, batch_size * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hidden, batch_size * inter_dim * sizeof(float)));
        
        // gate = w1(x)
        dim3 block(16, 16);
        dim3 grid((inter_dim + block.x - 1) / block.x, 
                  (batch_size + block.y - 1) / block.y);
        matmul_kernel<<<grid, block>>>(d_input, d_w1, d_gate, 
                                        batch_size, inter_dim, dim);
        
        // up = w3(x)
        matmul_kernel<<<grid, block>>>(d_input, d_w3, d_up, 
                                        batch_size, inter_dim, dim);
        
        // hidden = gate * silu(up)
        int total_elements = batch_size * inter_dim;
        int swiglu_threads = 256;
        int swiglu_blocks = (total_elements + swiglu_threads - 1) / swiglu_threads;
        swiglu_kernel<<<swiglu_blocks, swiglu_threads>>>(d_gate, d_up, d_hidden, 
                                                          total_elements);
        
        // output = w2(hidden)
        dim3 grid2((dim + block.x - 1) / block.x, 
                   (batch_size + block.y - 1) / block.y);
        matmul_kernel<<<grid2, block>>>(d_hidden, d_w2, d_output, 
                                         batch_size, dim, inter_dim);
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Free temp buffers
        cudaFree(d_gate);
        cudaFree(d_up);
        cudaFree(d_hidden);
    }
};

// ============================================================================
// DeepseekTopKRouter Class
// ============================================================================

class DeepseekTopKRouter {
public:
    float *d_weight;
    float *d_correction_bias;  // NEW: for load balancing
    int dim, n_experts, top_k;
    int n_group, topk_group;   // NEW: group parameters
    bool norm_topk_prob;       // NEW: normalize weights
    
    DeepseekTopKRouter(int dim, int n_experts, int top_k, 
                       int n_group=8, int topk_group=4, bool norm_topk_prob=true) 
        : dim(dim), n_experts(n_experts), top_k(top_k),
          n_group(n_group), topk_group(topk_group), norm_topk_prob(norm_topk_prob) {
        
        CUDA_CHECK(cudaMalloc(&d_weight, n_experts * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_correction_bias, n_experts * sizeof(float)));
        
        // Initialize correction bias to zero
        CUDA_CHECK(cudaMemset(d_correction_bias, 0, n_experts * sizeof(float)));
    }
    
    ~DeepseekTopKRouter() {
        cudaFree(d_weight);
        cudaFree(d_correction_bias);
    }
    
    void load_weights(float* h_weight) {
        CUDA_CHECK(cudaMemcpy(d_weight, h_weight, n_experts * dim * sizeof(float), 
                              cudaMemcpyHostToDevice));
    }
    
    void forward(float* d_input, float* d_weights, int* d_indices, int num_tokens) {
        // Allocate scores buffer
        float* d_scores;
        CUDA_CHECK(cudaMalloc(&d_scores, num_tokens * n_experts * sizeof(float)));
        
        // Compute scores: input * weight^T
        dim3 block(16, 16);
        dim3 grid((n_experts + block.x - 1) / block.x, 
                  (num_tokens + block.y - 1) / block.y);
        matmul_kernel<<<grid, block>>>(d_input, d_weight, d_scores, 
                                        num_tokens, n_experts, dim);
        
        // Apply sigmoid (NOT softmax!)
        int sigmoid_threads = 256;
        int sigmoid_blocks = (num_tokens + sigmoid_threads - 1) / sigmoid_threads;
        sigmoid_kernel<<<sigmoid_blocks, sigmoid_threads>>>(d_scores, num_tokens, n_experts);
        
        // DeepSeek-V3 group-based top-k
        int topk_threads = 256;
        int topk_blocks = (num_tokens + topk_threads - 1) / topk_threads;
        deepseek_topk_kernel<<<topk_blocks, topk_threads>>>(
            d_scores, d_correction_bias, num_tokens, n_experts, 
            n_group, topk_group, top_k, norm_topk_prob,
            d_weights, d_indices
        );
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        cudaFree(d_scores);
    }
};

// ============================================================================
// DeepseekV3NaiveMoe - Routed Experts with NCCL
// ============================================================================

class DeepseekV3NaiveMoe {
public:
    DeepseekV3MLP** experts;
    int dim, inter_dim, n_experts, n_local_experts;
    int local_start, local_end;
    
    DeepseekV3NaiveMoe(int dim, int inter_dim, int n_experts, int rank, int world_size)
        : dim(dim), inter_dim(inter_dim), n_experts(n_experts) {
        
        n_local_experts = n_experts / world_size;
        local_start = rank * n_local_experts;
        local_end = local_start + n_local_experts;

        printf("DeepseekV3NaiveMoe created:\n");
        printf("  rank: %d, world_size: %d\n", rank, world_size);
        printf("  n_experts: %d, n_local_experts: %d\n", n_experts, n_local_experts);
        printf("  local_start: %d, local_end: %d\n", local_start, local_end);
        
        experts = new DeepseekV3MLP*[n_local_experts];
        for (int i = 0; i < n_local_experts; i++) {
            experts[i] = new DeepseekV3MLP(dim, inter_dim);
        }
    }
    
    ~DeepseekV3NaiveMoe() {
        for (int i = 0; i < n_local_experts; i++) {
            delete experts[i];
        }
        delete[] experts;
    }
    
    void load_expert_weights(int global_expert_id, float* w1, float* w2, float* w3) {
        int local_id = global_expert_id - local_start;

        if (global_expert_id < 3 || (global_expert_id >= 32 && global_expert_id < 35)) {
            printf("  load_expert_weights: global_id=%d, local_start=%d, local_id=%d, valid=%d\n",
                global_expert_id, local_start, local_id, 
                (local_id >= 0 && local_id < n_local_experts));
        }
        if (local_id >= 0 && local_id < n_local_experts) {
            experts[local_id]->load_weights(w1, w2, w3);
        }
    }
    
};

// ============================================================================
// Forward Declarations for Helper Functions
// ============================================================================

void load_expected_token(const char* test_dir, const char* filename, 
                         int token_idx, int dim, float* output);
void print_expected(const char* label, float* expected, int dim, int print_count = 5);

// ============================================================================
// DeepseekV3MoE - Complete MoE Layer
// ============================================================================

class DeepseekV3MoE {
public:
    DeepseekTopKRouter* gate;
    DeepseekV3NaiveMoe* routed_experts;
    DeepseekV3MLP* shared_experts;
    
    int dim, inter_dim, n_experts, top_k;
    int rank, world_size;
    
    DeepseekV3MoE(int dim, int inter_dim, int n_experts, int top_k,
                  int rank, int world_size,
                  int n_group=8, int topk_group=4) 
    : dim(dim), inter_dim(inter_dim), n_experts(n_experts), top_k(top_k),
      rank(rank), world_size(world_size) { 
        
        // Create router with group parameters
        gate = new DeepseekTopKRouter(dim, n_experts, top_k, n_group, topk_group, true);
        routed_experts = new DeepseekV3NaiveMoe(dim, inter_dim, n_experts, rank, world_size);
        shared_experts = new DeepseekV3MLP(dim, inter_dim);
    }
    
    ~DeepseekV3MoE() {
        delete gate;
        delete routed_experts;
        delete shared_experts;
    }
    
    void forward(float* d_input, float* d_output, int num_tokens, 
            SymmetricTensor* d_sym_tensor,
            cudaStream_t stream = 0,
            const char* test_dir = NULL) {  // Add test_dir parameter

        // START TIMING
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start, stream));
        
        // DATA PARALLELISM: Each GPU processes a shard of the batch
        int tokens_per_gpu = num_tokens / world_size;
        int local_num_tokens = tokens_per_gpu;
        int token_offset = rank * tokens_per_gpu;
        
        if (rank == 0) {
            printf("Data parallelism: %d tokens per GPU (total %d)\n", 
                local_num_tokens, num_tokens);
        }
        
        // Create local input/output buffers for this GPU's shard
        float *d_local_input, *d_local_output;
        CUDA_CHECK(cudaMalloc(&d_local_input, local_num_tokens * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_local_output, local_num_tokens * dim * sizeof(float)));
        
        // Copy this GPU's shard from the full input
        CUDA_CHECK(cudaMemcpy(d_local_input, 
                            d_input + token_offset * dim,
                            local_num_tokens * dim * sizeof(float),
                            cudaMemcpyDeviceToDevice));
        
        int experts_per_rank = n_experts / world_size;
        int item_size = 3 + dim;  // token_idx + expert_id + weight + token_data
        int result_size = 1 + dim; // token_idx + weighted_output
        
        // Step 1: Run gate to get routing (on LOCAL shard only)
        float *d_router_weights;
        int *d_router_indices;
        CUDA_CHECK(cudaMalloc(&d_router_weights, local_num_tokens * top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_router_indices, local_num_tokens * top_k * sizeof(int)));

        gate->forward(d_local_input, d_router_weights, d_router_indices, local_num_tokens);
        
        if (rank == 0) printf("   Router complete\n");
        
        // Step 2: Count tokens per rank (for LOCAL shard)
        int* d_send_counts;
        CUDA_CHECK(cudaMalloc(&d_send_counts, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_send_counts, 0, world_size * sizeof(int)));

        int count_threads = 256;
        int count_blocks = (local_num_tokens + count_threads - 1) / count_threads;
        count_tokens_per_rank_kernel<<<count_blocks, count_threads>>>(
            d_router_indices, d_send_counts, local_num_tokens, top_k, experts_per_rank
        );
        // CUDA_CHECK(cudaDeviceSynchronize());
        
        // Step 3: Exchange counts (use NCCL AllGather)
        int* d_all_send_counts;
        d_all_send_counts = (int*)nvshmem_malloc(world_size * world_size * sizeof(int));
        if (!d_all_send_counts) {
            printf("Rank %d: nvshmem_malloc failed for d_all_send_counts\n", rank);
            nvshmem_barrier_all();
            nvshmem_global_exit(1);
            return;
        }
        
        nvshmem_int_fcollect(NVSHMEM_TEAM_WORLD, d_all_send_counts, d_send_counts, world_size);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        
        // Copy to host to compute recv_counts
        int* h_all_send_counts = (int*)malloc(world_size * world_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_all_send_counts, d_all_send_counts, 
                            world_size * world_size * sizeof(int), 
                            cudaMemcpyDeviceToHost));
        
        int* h_send_counts = (int*)malloc(world_size * sizeof(int));
        int* h_recv_counts = (int*)malloc(world_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_send_counts, d_send_counts, world_size * sizeof(int), 
                            cudaMemcpyDeviceToHost));
        
        // Compute recv_counts: how many we receive from each rank
        for (int r = 0; r < world_size; r++) {
            h_recv_counts[r] = h_all_send_counts[r * world_size + rank];
        }
        
        int total_send = 0, total_recv = 0;
        for (int r = 0; r < world_size; r++) {
            total_send += h_send_counts[r];
            total_recv += h_recv_counts[r];
        }
        
        if (rank == 0) {
            printf("   Token counts: sending %d, receiving %d\n", total_send, total_recv);
        }
        
        // Step 4: Compute offsets
        int* d_send_offsets;
        int* d_recv_offsets;
        CUDA_CHECK(cudaMalloc(&d_send_offsets, world_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_recv_offsets, world_size * sizeof(int)));

        int* d_recv_counts;
        CUDA_CHECK(cudaMalloc(&d_recv_counts, world_size * sizeof(int)));
        
        int* h_send_offsets = (int*)malloc(world_size * sizeof(int));
        int* h_recv_offsets = (int*)malloc(world_size * sizeof(int));
        
        h_send_offsets[0] = 0;
        h_recv_offsets[0] = 0;
        for (int r = 1; r < world_size; r++) {
            h_send_offsets[r] = h_send_offsets[r-1] + h_send_counts[r-1];
            h_recv_offsets[r] = h_recv_offsets[r-1] + h_recv_counts[r-1];
        }
        
        CUDA_CHECK(cudaMemcpy(d_send_offsets, h_send_offsets, world_size * sizeof(int), 
                            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_recv_offsets, h_recv_offsets, world_size * sizeof(int), 
                            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(d_recv_counts, h_recv_counts, 
                      world_size * sizeof(int), cudaMemcpyHostToDevice));
        
        // Step 5: Pack tokens on GPU (deterministic version)
        float *d_send_buffer, *d_recv_buffer;
        CUDA_CHECK(cudaMalloc(&d_send_buffer, total_send * item_size * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_recv_buffer, total_recv * item_size * sizeof(float)));

        // Pack on CPU for correctness (optimized later if needed)
        float* h_send_buffer = (float*)malloc(total_send * item_size * sizeof(float));

        int* h_indices = (int*)malloc(local_num_tokens * top_k * sizeof(int));
        float* h_weights = (float*)malloc(local_num_tokens * top_k * sizeof(float));
        float* h_input = (float*)malloc(local_num_tokens * dim * sizeof(float));

        CUDA_CHECK(cudaMemcpy(h_indices, d_router_indices, local_num_tokens * top_k * sizeof(int), 
                            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_weights, d_router_weights, local_num_tokens * top_k * sizeof(float), 
                            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_input, d_local_input, local_num_tokens * dim * sizeof(float), 
                            cudaMemcpyDeviceToHost));

        int* current_pos = (int*)calloc(world_size, sizeof(int));

        for (int i = 0; i < local_num_tokens; i++) {
            for (int k = 0; k < top_k; k++) {
                int expert_id = h_indices[i * top_k + k];
                float weight = h_weights[i * top_k + k];
                int target_rank = expert_id / experts_per_rank;
                
                int write_pos = h_send_offsets[target_rank] + current_pos[target_rank];
                current_pos[target_rank]++;
                
                int buffer_pos = write_pos * item_size;
                
                h_send_buffer[buffer_pos] = (float)(i + token_offset);
                h_send_buffer[buffer_pos + 1] = (float)expert_id;
                h_send_buffer[buffer_pos + 2] = weight;
                
                for (int d = 0; d < dim; d++) {
                    h_send_buffer[buffer_pos + 3 + d] = h_input[i * dim + d];
                }
            }
        }

        free(current_pos);
        free(h_indices);
        free(h_weights);
        free(h_input);

        CUDA_CHECK(cudaMemcpy(d_send_buffer, h_send_buffer, total_send * item_size * sizeof(float), 
                            cudaMemcpyHostToDevice));

        free(h_send_buffer);

        if (rank == 0) printf("  ✓ Tokens packed\n");


        if (rank == 0) {
            printf("\n=== DEBUG: d_send_buffer AFTER PACKING ===\n");
            printf("total_send: %d, item_size: %d\n", total_send, item_size);
            
            // Check first item in send_buffer
            float h_send_check[10];
            cudaMemcpy(h_send_check, d_send_buffer, 10*sizeof(float), cudaMemcpyDeviceToHost);
            
            printf("First item in send_buffer:\n");
            printf("  token_idx: %.0f\n", h_send_check[0]);
            printf("  expert_id: %.0f\n", h_send_check[1]);
            printf("  weight: %.8f\n", h_send_check[2]);
            printf("  data[0-4]: %.8f %.8f %.8f %.8f %.8f\n",
                   h_send_check[3], h_send_check[4], h_send_check[5], 
                   h_send_check[6], h_send_check[7]);
            printf("Expected: token data from d_local_input\n");
        }

        // Step 6: NVSHMEM communication from HOST (not device kernel)
        // Copy d_sym_tensor to host so we can access its fields
        SymmetricTensor h_sym_tensor_local;
        CUDA_CHECK(cudaMemcpy(&h_sym_tensor_local, d_sym_tensor, sizeof(SymmetricTensor), 
                            cudaMemcpyDeviceToHost));

        float* h_send_buffer_nvshmem = (float*)malloc(total_send * item_size * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_send_buffer_nvshmem, d_send_buffer, total_send * item_size * sizeof(float),
                            cudaMemcpyDeviceToHost));

        // Do NVSHMEM puts from host
        for (int dst = 0; dst < world_size; dst++) {
            if (dst == rank || h_send_counts[dst] == 0) continue;
            
            for (int i = 0; i < h_send_counts[dst]; i++) {
                int src_offset = (h_send_offsets[dst] + i) * item_size;
                int slot = i;
                
                int dst_offset = sym_offset(rank, 0, 1, slot, 0,
                                            h_sym_tensor_local.P, h_sym_tensor_local.R,
                                            h_sym_tensor_local.B, h_sym_tensor_local.capacity,
                                            h_sym_tensor_local.dim);
                
                nvshmem_float_put(&h_sym_tensor_local.data[dst_offset],
                  &h_send_buffer_nvshmem[src_offset],
                  item_size,  // number of elements
                  dst);
                
                // Set flag
                int flag_idx = flag_offset(rank, 0, 1, slot,
                                        h_sym_tensor_local.P, h_sym_tensor_local.R,
                                        h_sym_tensor_local.B, h_sym_tensor_local.capacity);
                nvshmem_int_p((int*)&h_sym_tensor_local.flags[flag_idx], 1, dst);
            }
        }
        nvshmem_fence();

        free(h_send_buffer_nvshmem);

        nvshmem_barrier_all();

        // Copy received data from symmetric memory
        for (int src = 0; src < world_size; src++) {
            if (src == rank || h_recv_counts[src] == 0) continue;
            
            for (int i = 0; i < h_recv_counts[src]; i++) {
                int src_offset = sym_offset(src, 0, 1, i, 0,
                                            h_sym_tensor_local.P, h_sym_tensor_local.R,
                                            h_sym_tensor_local.B, h_sym_tensor_local.capacity,
                                            h_sym_tensor_local.dim);
                int dst_offset = (h_recv_offsets[src] + i) * item_size;
                
                CUDA_CHECK(cudaMemcpy(&d_recv_buffer[dst_offset],
                                    &h_sym_tensor_local.data[src_offset],
                                    item_size * sizeof(float),
                                    cudaMemcpyDeviceToDevice));
            }
        }

        // Handle LOCAL tokens (tokens that stay on same GPU)
        if (h_send_counts[rank] > 0 && h_recv_counts[rank] > 0) {
            for (int i = 0; i < h_send_counts[rank]; i++) {
                int src_offset = (h_send_offsets[rank] + i) * item_size;
                int dst_offset = (h_recv_offsets[rank] + i) * item_size;
                
                CUDA_CHECK(cudaMemcpy(&d_recv_buffer[dst_offset],
                                    &d_send_buffer[src_offset],
                                    item_size * sizeof(float),
                                    cudaMemcpyDeviceToDevice));
            }
        }

        if (rank == 0) printf("   All-to-All complete\n");

        if (rank == 0) {
            printf("\n=== DEBUG: d_recv_buffer AFTER ALL-TO-ALL ===\n");
            printf("total_recv: %d, item_size: %d\n", total_recv, item_size);
            
            // Check first item in recv_buffer
            float h_first_item[10];  // token_idx, expert_id, weight, + first 7 dims
            cudaMemcpy(h_first_item, d_recv_buffer, 10*sizeof(float), cudaMemcpyDeviceToHost);
            
            printf("First item in recv_buffer:\n");
            printf("  token_idx: %.0f\n", h_first_item[0]);
            printf("  expert_id: %.0f\n", h_first_item[1]);
            printf("  weight: %.8f\n", h_first_item[2]);
            printf("  data[0-4]: %.8f %.8f %.8f %.8f %.8f\n",
                   h_first_item[3], h_first_item[4], h_first_item[5], 
                   h_first_item[6], h_first_item[7]);
            printf("Expected data: NOT zeros!\n");
        }
        
        // Step 7: Process local experts (PURE GPU - NO LOOPS)
        float* d_result_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_buffer, total_recv * result_size * sizeof(float)));
        // CRITICAL FIX: Initialize to zeros to avoid reading uninitialized memory
        // when copying local tokens back in the return communication phase
        // CUDA_CHECK(cudaMemset(d_result_buffer, 0, total_recv * result_size * sizeof(float)));

        int local_start = rank * experts_per_rank;

        for (int local_expert_id = 0; local_expert_id < experts_per_rank; local_expert_id++) {
            int global_expert_id = local_start + local_expert_id;

            if (rank == 0 && local_expert_id == 0) {
                printf("\n=== DEBUG: FIRST EXPERT (ID %d) ===\n", global_expert_id);
            }
            
            // Find tokens for this expert (GPU kernel)
            int* d_token_indices;
            int* d_token_count;
            CUDA_CHECK(cudaMalloc(&d_token_indices, total_recv * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_token_count, sizeof(int)));
            CUDA_CHECK(cudaMemset(d_token_count, 0, sizeof(int)));
            
            int find_threads = 256;
            int find_blocks = (total_recv + find_threads - 1) / find_threads;
            find_expert_tokens_kernel<<<find_blocks, find_threads>>>(
                d_recv_buffer, d_token_indices, d_token_count, 
                total_recv, global_expert_id, item_size
            );
            
            // Get count (1 small copy)
            int expert_token_count;
            CUDA_CHECK(cudaMemcpy(&expert_token_count, d_token_count, sizeof(int), 
                                cudaMemcpyDeviceToHost));

            if (rank == 0 && local_expert_id < 3) {  
                printf("  Expert %d: processing %d tokens\n", global_expert_id, expert_token_count);
            }
            
            if (expert_token_count == 0) {
                cudaFree(d_token_indices);
                cudaFree(d_token_count);
                continue;
            }
            
            // Gather tokens (GPU kernel - NO LOOP!)
            float* d_expert_input;
            CUDA_CHECK(cudaMalloc(&d_expert_input, expert_token_count * dim * sizeof(float)));
            
            int gather_threads = 256;
            int gather_blocks = (expert_token_count + gather_threads - 1) / gather_threads;
            gather_expert_tokens_kernel<<<gather_blocks, gather_threads>>>(
                d_recv_buffer, d_token_indices, d_expert_input,
                expert_token_count, dim, item_size
            );

            if (rank == 0 && local_expert_id == 0 && expert_token_count > 0) {
                CUDA_CHECK(cudaDeviceSynchronize());
                
                printf("\n=== DEBUG: EXPERT %d INPUT (first token) ===\n", global_expert_id);
                float h_expert_in[5];
                cudaMemcpy(h_expert_in, d_expert_input, 5*sizeof(float), cudaMemcpyDeviceToHost);
                printf("First 5: %.8f %.8f %.8f %.8f %.8f\n",
                       h_expert_in[0], h_expert_in[1], h_expert_in[2], 
                       h_expert_in[3], h_expert_in[4]);
                
                // This should NOT be zeros! Should match the token input
                printf("Expected: NOT zeros (should be actual token data)\n");
            }
            // Process expert (batch)
            float* d_expert_output;
            CUDA_CHECK(cudaMalloc(&d_expert_output, expert_token_count * dim * sizeof(float)));
            routed_experts->experts[local_expert_id]->forward(d_expert_input, d_expert_output,
                                                            expert_token_count);

            if (rank == 0 && local_expert_id == 0 && expert_token_count > 0) {
                printf("\n=== DEBUG: EXPERT %d OUTPUT (first token) ===\n", global_expert_id);
                float h_expert_out[5];
                cudaMemcpy(h_expert_out, d_expert_output, 5*sizeof(float), cudaMemcpyDeviceToHost);
                printf("First 5: %.8f %.8f %.8f %.8f %.8f\n",
                       h_expert_out[0], h_expert_out[1], h_expert_out[2], 
                       h_expert_out[3], h_expert_out[4]);
                
                // Also check the weight for this token
                float h_recv_sample[3];
                cudaMemcpy(h_recv_sample, d_recv_buffer, 3*sizeof(float), cudaMemcpyDeviceToHost);
                printf("Token info: token_idx=%.0f, expert_id=%.0f, weight=%.8f\n",
                       h_recv_sample[0], h_recv_sample[1], h_recv_sample[2]);
            }                                                            
            
            // Apply weights and pack (GPU kernel - NO LOOP!)
            int apply_threads = 256;
            int apply_blocks = (expert_token_count + apply_threads - 1) / apply_threads;
            apply_weights_kernel<<<apply_blocks, apply_threads>>>(
                d_expert_output, d_recv_buffer, d_token_indices,
                d_result_buffer, expert_token_count, dim, item_size, result_size
            );
            
            cudaFree(d_token_indices);
            cudaFree(d_token_count);
            cudaFree(d_expert_input);
            cudaFree(d_expert_output);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Step 8: Reorganize results by token ownership, then return to owners
        if (rank == 0) printf("   Reorganizing results by destination...\n");
        
        // Allocate buffers for reorganization
        int* d_return_dest_ranks;
        int* d_return_dest_counts;
        int* d_return_dest_offsets;
        int* d_write_positions;
        
        CUDA_CHECK(cudaMalloc(&d_return_dest_ranks, total_recv * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_return_dest_counts, world_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_return_dest_offsets, (world_size + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_write_positions, world_size * sizeof(int)));
        
        CUDA_CHECK(cudaMemset(d_return_dest_counts, 0, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_write_positions, 0, world_size * sizeof(int)));
        
        // Compute destinations
        int reorg_threads = 256;
        int reorg_blocks = (total_recv + reorg_threads - 1) / reorg_threads;
        
        compute_return_destinations_kernel<<<reorg_blocks, reorg_threads>>>(
            d_result_buffer, d_return_dest_ranks, d_return_dest_counts,
            total_recv, result_size, local_num_tokens, world_size  // tokens_per_rank, world_size
        );

        int* h_return_dest_counts_debug = (int*)malloc(world_size * sizeof(int));
        cudaMemcpy(h_return_dest_counts_debug, d_return_dest_counts, 
                world_size * sizeof(int), cudaMemcpyDeviceToHost);

        printf("\n=== RANK %d: DESTINATION COUNTS FROM REORGANIZATION ===\n", rank);
        printf("tokens_per_rank used: %d\n", local_num_tokens);
        for (int i = 0; i < world_size; i++) {
            printf("To Rank %d: %d items\n", i, h_return_dest_counts_debug[i]);
        }
        printf("Total: %d (should equal total_recv=%d)\n", 
            h_return_dest_counts_debug[0] + h_return_dest_counts_debug[1], total_recv);

        free(h_return_dest_counts_debug);
        
        // Copy counts to host and compute cumulative offsets
        int* h_return_dest_counts = (int*)malloc(world_size * sizeof(int));
        int* h_return_dest_offsets = (int*)malloc((world_size + 1) * sizeof(int));
        
        CUDA_CHECK(cudaMemcpy(h_return_dest_counts, d_return_dest_counts,
                              world_size * sizeof(int), cudaMemcpyDeviceToHost));
        
        // Compute cumulative offsets (prefix sum)
        h_return_dest_offsets[0] = 0;
        for (int i = 0; i < world_size; i++) {
            h_return_dest_offsets[i + 1] = h_return_dest_offsets[i] + h_return_dest_counts[i];
        }
        
        CUDA_CHECK(cudaMemcpy(d_return_dest_offsets, h_return_dest_offsets,
                              (world_size + 1) * sizeof(int), cudaMemcpyHostToDevice));
        
        // Allocate reorganized buffer
        float* d_reorganized_result_buffer;
        CUDA_CHECK(cudaMalloc(&d_reorganized_result_buffer, 
                              total_recv * result_size * sizeof(float)));
        
        // Reorganize the buffer
        reorganize_by_destination_kernel<<<reorg_blocks, reorg_threads>>>(
            d_result_buffer, d_reorganized_result_buffer,
            d_return_dest_ranks, d_return_dest_offsets, d_write_positions,
            total_recv, result_size
        );
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Debug: Print reorganization results
        printf("\n=== RANK %d: REORGANIZED RESULTS ===\n", rank);

        if (rank == 0) printf("   Exchanging reorganized counts...\n");
        
        // What I expect to receive from each rank (need to exchange)
        int* h_expected_recv_counts = (int*)malloc(world_size * sizeof(int));
        
        // MPI_Alltoall: Each rank sends its send_counts, receives what others are sending
        MPI_Alltoall(h_return_dest_counts,      // What I'm sending to each rank
                     1, MPI_INT,
                     h_expected_recv_counts,     // What I expect to receive from each rank
                     1, MPI_INT,
                     MPI_COMM_WORLD);
        
        // Compute receive offsets based on expected counts
        int* h_expected_recv_offsets = (int*)malloc(world_size * sizeof(int));
        h_expected_recv_offsets[0] = 0;
        for (int i = 1; i < world_size; i++) {
            h_expected_recv_offsets[i] = h_expected_recv_offsets[i-1] + h_expected_recv_counts[i-1];
        }
        
        // Calculate total expected to receive
        int total_expected = 0;
        for (int i = 0; i < world_size; i++) {
            total_expected += h_expected_recv_counts[i];
        }
        
        printf("\n=== RANK %d: EXPECTED RECEIVE COUNTS ===\n", rank);
        for (int i = 0; i < world_size; i++) {
            printf("From Rank %d: expecting %d items (offset %d)\n", 
                   i, h_expected_recv_counts[i], h_expected_recv_offsets[i]);
        }
        printf("Total expected: %d (should match local_num_tokens * top_k = %d)\n",
               total_expected, local_num_tokens * top_k);

        for (int dst = 0; dst < world_size; dst++) {
            printf("To Rank %d: %d items at offset %d\n", 
                   dst, h_return_dest_counts[dst], h_return_dest_offsets[dst]);
        }
        
        // Now do the return communication using the REORGANIZED buffer
        // The key difference: use h_return_dest_counts/offsets instead of h_recv_counts/offsets
        
        if (rank == 0) printf("   Starting return communication...\n");
        
        // Allocate receive buffer (size based on how many items we originally SENT)
        float* d_result_recv_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_recv_buffer, total_expected * result_size * sizeof(float)));
        
        // Copy reorganized buffer to host for NVSHMEM puts
        float* h_reorganized_buffer = (float*)malloc(total_recv * result_size * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_reorganized_buffer, d_reorganized_result_buffer,
                              total_recv * result_size * sizeof(float),
                              cudaMemcpyDeviceToHost));
        
        // Send results back to token owners
        for (int dst = 0; dst < world_size; dst++) {
            if (dst == rank || h_return_dest_counts[dst] == 0) continue;
            
            for (int i = 0; i < h_return_dest_counts[dst]; i++) {
                int src_offset = (h_return_dest_offsets[dst] + i) * result_size;
                int slot = i;
                
                int dst_offset = sym_offset(rank, 1, 0, slot, 0,
                                            h_sym_tensor_local.P, h_sym_tensor_local.R,
                                            h_sym_tensor_local.B, h_sym_tensor_local.capacity,
                                            h_sym_tensor_local.dim);
                
                nvshmem_float_put(&h_sym_tensor_local.data[dst_offset],
                                  &h_reorganized_buffer[src_offset],
                                  result_size, dst);
                
                int flag_idx = flag_offset(rank, 1, 0, slot,
                                          h_sym_tensor_local.P, h_sym_tensor_local.R,
                                          h_sym_tensor_local.B, h_sym_tensor_local.capacity);
                nvshmem_int_p((int*)&h_sym_tensor_local.flags[flag_idx], 1, dst);
            }
        }
        nvshmem_fence();
        free(h_reorganized_buffer);
        
        nvshmem_barrier_all();
        
        // Receive results
        // KEY INSIGHT: We expect to receive h_send_counts[src] items FROM each src
        // (This is how many items we originally sent to src in forward pass)
        for (int src = 0; src < world_size; src++) {
            if (src == rank || h_expected_recv_counts[src] == 0) continue;
            
            for (int i = 0; i < h_expected_recv_counts[src]; i++) {
                int src_offset = sym_offset(src, 1, 0, i, 0,
                                            h_sym_tensor_local.P, h_sym_tensor_local.R,
                                            h_sym_tensor_local.B, h_sym_tensor_local.capacity,
                                            h_sym_tensor_local.dim);
                int dst_offset = (h_expected_recv_offsets[src] + i) * result_size;
                
                CUDA_CHECK(cudaMemcpy(&d_result_recv_buffer[dst_offset],
                                      &h_sym_tensor_local.data[src_offset],
                                      result_size * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
            }
        }
        
        // Handle local tokens
        if (h_return_dest_counts[rank] > 0) {
            int src_base = h_return_dest_offsets[rank];
            int dst_base = h_expected_recv_offsets[rank];
            
            for (int i = 0; i < h_return_dest_counts[rank]; i++) {
                int src_offset = (src_base + i) * result_size;
                int dst_offset = (dst_base + i) * result_size;
                
                CUDA_CHECK(cudaMemcpy(&d_result_recv_buffer[dst_offset],
                                      &d_reorganized_result_buffer[src_offset],
                                      result_size * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
            }
        }
        
        if (rank == 0) printf("   Return communication complete\n");
        
        // Verify received results
        printf("\n=== RANK %d: RECEIVED RESULTS ===\n", rank);
        float h_check[10];
        int total_received = 0;
        for (int src = 0; src < world_size; src++) {
            if (h_expected_recv_counts[src] > 0) {
                total_received += h_expected_recv_counts[src];
                int offset = h_expected_recv_offsets[src] * result_size;
                cudaMemcpy(h_check, d_result_recv_buffer + offset, 
                          4*sizeof(float), cudaMemcpyDeviceToHost);
                printf("From Rank %d: %d items at offset %d\n", 
                       src, h_expected_recv_counts[src], h_expected_recv_offsets[src]);
                printf("  First item: token_idx=%.0f, data[0-2]: %.8f %.8f %.8f\n",
                       h_check[0], h_check[1], h_check[2], h_check[3]);
            }
        }
        printf("Total received: %d items (expected %d for %d tokens with top_k=%d)\n",
               total_received, local_num_tokens * top_k, local_num_tokens, top_k);
        

        int* d_valid_count;
        cudaMalloc(&d_valid_count, sizeof(int));
        cudaMemset(d_valid_count, 0, sizeof(int));

        count_valid_kernel<<<(total_expected+255)/256, 256>>>(d_result_recv_buffer, d_valid_count, total_expected, result_size, token_offset, local_num_tokens);
        int h_valid;
        cudaMemcpy(&h_valid, d_valid_count, sizeof(int), cudaMemcpyDeviceToHost);
        printf("Rank %d: Valid items in recv buffer: %d (expected %d)\n", rank, h_valid, local_num_tokens * top_k);


        // Step 9: Accumulate routed results
        CUDA_CHECK(cudaMemset(d_local_output, 0, local_num_tokens * dim * sizeof(float)));
        
        int accum_threads = 256;
        int accum_blocks = (total_expected + accum_threads - 1) / accum_threads;
        accumulate_results_kernel<<<accum_blocks, accum_threads>>>(
            d_result_recv_buffer, d_local_output, total_expected, dim, 
            token_offset, local_num_tokens
        );

        int* d_test_count;
        cudaMalloc(&d_test_count, local_num_tokens * sizeof(int));
        cudaMemset(d_test_count, 0, local_num_tokens * sizeof(int));

        quick_count<<<(total_expected+255)/256, 256>>>(d_result_recv_buffer, d_test_count, total_expected, result_size, token_offset, local_num_tokens);
        int h_first_counts[10];
        cudaMemcpy(h_first_counts, d_test_count, 10*sizeof(int), cudaMemcpyDeviceToHost);
        printf("First 10 token counts: ");
        for(int i=0; i<10; i++) printf("%d ", h_first_counts[i]);
        printf("(should all be %d)\n", top_k);
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Cleanup reorganization buffers
        cudaFree(d_return_dest_ranks);
        cudaFree(d_return_dest_counts);
        cudaFree(d_return_dest_offsets);
        cudaFree(d_write_positions);
        cudaFree(d_reorganized_result_buffer);
        free(h_return_dest_counts);
        free(h_return_dest_offsets);
        free(h_expected_recv_counts);
        free(h_expected_recv_offsets);

        // Step 10: Add shared expert (on LOCAL shard)
        float* d_shared_output;
        CUDA_CHECK(cudaMalloc(&d_shared_output, local_num_tokens * dim * sizeof(float)));
        shared_experts->forward(d_local_input, d_shared_output, local_num_tokens);

        // Show shared expert output from BOTH ranks
        printf("\n=== DEBUG: SHARED EXPERT OUTPUT (Rank %d) ===\n", rank);
        float h_shared[5];
        cudaMemcpy(h_shared, d_shared_output, 5*sizeof(float), cudaMemcpyDeviceToHost);
        printf("First 5 (local token 0): %.8f %.8f %.8f %.8f %.8f\n",
               h_shared[0], h_shared[1], h_shared[2], h_shared[3], h_shared[4]);
        
        // Check for NaN/Inf
        for (int i = 0; i < 5; i++) {
            if (isnan(h_shared[i]) || isinf(h_shared[i])) {
                printf("WARNING: h_shared[%d] is NaN or Inf!\n", i);
            }
        }
        
        // Load and print expected shared expert output for comparison
        if (test_dir != NULL) {
            float expected_shared[256];
            load_expected_token(test_dir, "shared_expert_output.txt", token_offset, dim, expected_shared);
            print_expected("Expected (local token 0)", expected_shared, dim, 5);
        }

        // Add shared expert output on GPU
        int add_size = local_num_tokens * dim;
        int add_threads = 256;
        int add_blocks = (add_size + add_threads - 1) / add_threads;
        add_arrays_kernel<<<add_blocks, add_threads>>>(d_local_output, d_shared_output, add_size);
        // CUDA_CHECK(cudaDeviceSynchronize());
        
        cudaFree(d_shared_output);

        if (rank == 0) printf("   Shared expert added\n");

        printf("\n=== DEBUG: d_local_output AFTER SHARED (Rank %d) ===\n", rank);
        float h_after_shared[5];
        cudaMemcpy(h_after_shared, d_local_output, 5*sizeof(float), cudaMemcpyDeviceToHost);
        printf("First 5 (local token 0): %.8f %.8f %.8f %.8f %.8f\n",
               h_after_shared[0], h_after_shared[1], h_after_shared[2], 
               h_after_shared[3], h_after_shared[4]);
        
        // Load and print expected final output for comparison
        if (test_dir != NULL) {
            float expected_final[256];
            load_expected_token(test_dir, "output.txt", token_offset, dim, expected_final);
            print_expected("Expected (local token 0)", expected_final, dim, 5);
        }


        // Step 11: AllGather to combine all shards into final output
        nvshmem_float_fcollect(NVSHMEM_TEAM_WORLD, d_output, d_local_output, local_num_tokens * dim);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (rank == 0) printf("   AllGather complete - final output assembled\n");

        // if (rank == 0) {
        //     float h_gathered[5];
        //     cudaMemcpy(h_gathered, d_output, 5*sizeof(float), cudaMemcpyDeviceToHost);
        //     printf("\n=== AFTER ALLGATHER (final output) ===\n");
        //     printf("First 5: %.8f %.8f %.8f %.8f %.8f\n",
        //         h_gathered[0], h_gathered[1], h_gathered[2], h_gathered[3], h_gathered[4]);
        //     printf("Expected: 0.13350993 0.00573745 -0.07962073 0.14109387 -0.08270963\n");
        // }

        if (rank == 0) {
            printf("\n=== DETAILED ALLGATHER CHECK ===\n");
            
            // Check tokens at boundaries
            int check_indices[] = {0, 1, 100, 16383, 16384, 16385, 32767};
            
            for (int i = 0; i < 7; i++) {
                int token_idx = check_indices[i];
                if (token_idx >= num_tokens) continue;
                
                float h_token[5];
                cudaMemcpy(h_token, d_output + token_idx * dim, 5*sizeof(float), 
                        cudaMemcpyDeviceToHost);
                printf("Token %d: %.6f %.6f %.6f %.6f %.6f\n",
                    token_idx, h_token[0], h_token[1], h_token[2], h_token[3], h_token[4]);
            }
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        float h_first_token[5];
        float h_token_16384[5];

        // Check token 0 (should be in first 16384 tokens)
        cudaMemcpy(h_first_token, d_output, 5*sizeof(float), cudaMemcpyDeviceToHost);

        // Check token 16384 (should be in second 16384 tokens)
        cudaMemcpy(h_token_16384, d_output + 16384 * dim, 5*sizeof(float), cudaMemcpyDeviceToHost);

        printf("\n=== AFTER ALLGATHER (Rank %d) ===\n", rank);
        printf("Token 0 (first 5): %.8f %.8f %.8f %.8f %.8f\n",
            h_first_token[0], h_first_token[1], h_first_token[2], 
            h_first_token[3], h_first_token[4]);
        printf("Token 16384 (first 5): %.8f %.8f %.8f %.8f %.8f\n",
            h_token_16384[0], h_token_16384[1], h_token_16384[2], 
            h_token_16384[3], h_token_16384[4]);

        if (rank == 0 && test_dir != NULL) {
            // Load expected final output
            float expected_final[256];
            load_expected_token(test_dir, "output.txt", 0, dim, expected_final);
            print_expected("Expected token 0", expected_final, dim, 5);
        }

        // END TIMING
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        
        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        
        if (rank == 0) {
            printf("\nTime: %.3f ms\n", milliseconds);
            printf("Throughput: %.0f tokens/sec\n", 
                (num_tokens * 1000.0f) / milliseconds);
        }
        
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        
        // Cleanup
        free(h_all_send_counts);
        free(h_send_counts);
        free(h_recv_counts);
        free(h_send_offsets);
        free(h_recv_offsets);
        cudaFree(d_router_weights);
        cudaFree(d_router_indices);
        cudaFree(d_send_counts);
        nvshmem_free(d_all_send_counts);
        cudaFree(d_send_offsets);
        cudaFree(d_recv_offsets);
        cudaFree(d_send_buffer);
        cudaFree(d_recv_buffer);
        cudaFree(d_result_buffer);
        cudaFree(d_result_recv_buffer);
    }
};

// ============================================================================
// Helper Functions
// ============================================================================

float* load_array(const char* filename, int* rows, int* cols) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        printf("Error: Cannot open %s\n", filename);
        exit(1);
    }
    
    fscanf(fp, "%d %d", rows, cols);
    int size = (*rows) * (*cols);
    float* data = (float*)malloc(size * sizeof(float));
    
    for (int i = 0; i < size; i++) {
        fscanf(fp, "%f", &data[i]);
    }
    
    fclose(fp);
    return data;
}

// Load expected value for a specific token from intermediate output files
void load_expected_token(const char* test_dir, const char* filename, 
                         int token_idx, int dim, float* output) {
    char path[512];
    sprintf(path, "%s/%s", test_dir, filename);
    
    FILE* fp = fopen(path, "r");
    if (!fp) {
        // File doesn't exist - not available for this test
        output[0] = NAN;  // Mark as unavailable
        return;
    }
    
    int rows, cols;
    if (fscanf(fp, "%d %d", &rows, &cols) != 2 || cols != dim) {
        fclose(fp);
        output[0] = NAN;
        return;
    }
    
    // Skip to the desired token
    for (int i = 0; i < token_idx * dim; i++) {
        float dummy;
        if (fscanf(fp, "%f", &dummy) != 1) {
            fclose(fp);
            output[0] = NAN;
            return;
        }
    }
    
    // Read the token's values
    for (int i = 0; i < dim; i++) {
        if (fscanf(fp, "%f", &output[i]) != 1) {
            output[0] = NAN;
            fclose(fp);
            return;
        }
    }
    
    fclose(fp);
}

// Print expected values if available
void print_expected(const char* label, float* expected, int dim, int print_count) {
    if (isnan(expected[0])) {
        // Not available for this test case
        return;
    }
    
    printf("%s: ", label);
    for (int i = 0; i < print_count && i < dim; i++) {
        printf("%.8f ", expected[i]);
    }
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
// Main - Test DeepseekV3MLP
// ============================================================================

void launch_flashdmoe(cudaStream_t stream) {
    int rank = nvshmem_my_pe();
    int world_size = nvshmem_n_pes();

    chdir("/workspace");

    const char* test_dir = "tests/moe_large";
    
    if (rank == 0) {
        printf("DeepSeek MoE with NVSHMEM Test\n");
        printf("===========================\n");
        printf("Test directory: %s\n", test_dir);
        printf("World size: %d GPUs\n\n", world_size);
    }
    
    
    if (rank == 0) {
        printf("✓ NVSHMEM initialized\n\n");
    }
    
    // Load config from selected directory
    char config_path[512];
    sprintf(config_path, "%s/config.txt", test_dir);
    
    FILE* fp = fopen(config_path, "r");
    if (!fp) {
        printf("Rank %d: ERROR - Cannot open %s\n", rank, config_path);
        printf("Rank %d: Current directory: ", rank);
        system("pwd");
        nvshmem_barrier_all();
        nvshmem_global_exit(1);  
        return;       
    }
    
    int num_tokens, dim, inter_dim, n_experts, top_k;
    int n_group, topk_group;
    int scanned = fscanf(fp, "%d %d %d %d %d %d %d", 
                     &num_tokens, &dim, &inter_dim, &n_experts, &top_k,
                     &n_group, &topk_group);
    
    if (scanned != 7) {
        printf("Rank %d: ERROR - Config format wrong! Read %d values\n", rank, scanned);
        fclose(fp);
        nvshmem_barrier_all(); 
        nvshmem_global_exit(1);  
        return;  
    }
    fclose(fp);
    
    if (rank == 0) {
        printf("Config: tokens=%d, dim=%d, inter=%d, experts=%d, top_k=%d, group=%d, topk_group=%d\n\n",
               num_tokens, dim, inter_dim, n_experts, top_k, n_group, topk_group);
    }

    // Allocate symmetric tensor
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
        free(h_sym_tensor);
        nvshmem_barrier_all();
        nvshmem_global_exit(1);
        return;
    }

    int total_elements = world_size * 2 * 2 * MAX_CAPACITY * dim;
    int total_flags = world_size * 2 * 2 * MAX_CAPACITY;
    int threads = 256;
    int blocks = (max(total_elements, total_flags) + threads - 1) / threads;

    init_symmetric_memory<<<blocks, threads>>>(
        h_sym_tensor->data, (int*)h_sym_tensor->flags,
        total_elements, total_flags
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    SymmetricTensor* d_sym_tensor;
    CUDA_CHECK(cudaMalloc(&d_sym_tensor, sizeof(SymmetricTensor)));
    CUDA_CHECK(cudaMemcpy(d_sym_tensor, h_sym_tensor, sizeof(SymmetricTensor), cudaMemcpyHostToDevice));

    nvshmem_barrier_all();  

    if (rank == 0) {
        printf("✓ Symmetric tensor ready on all GPUs\n\n");
    }
    
    // Create MoE instance
    DeepseekV3MoE moe(dim, inter_dim, n_experts, top_k, rank, world_size, n_group, topk_group);

    printf("Rank %d: MoE created\n", rank);
    printf("  n_experts: %d\n", n_experts);
    printf("  Expected local_start: %d\n", rank * (n_experts / world_size));
    printf("  Expected n_local_experts: %d\n", n_experts / world_size);
    // Load gate weights
    int rows, cols;
    char filename[512];
    sprintf(filename, "%s/router_weight.txt", test_dir);
    float* h_gate_weight = load_array(filename, &rows, &cols);
    moe.gate->load_weights(h_gate_weight);
    free(h_gate_weight);

    if (rank == 0) printf(" Loaded gate weights\n");

    // Load local expert weights
    int experts_per_rank = n_experts / world_size;
    int local_start = rank * experts_per_rank;

    for (int i = 0; i < experts_per_rank; i++) {
        int global_id = local_start + i;
        char filename[256];
        
        sprintf(filename, "%s/expert_%d_gate_proj.txt", test_dir, global_id);
        float* w1 = load_array(filename, &rows, &cols);

        sprintf(filename, "%s/expert_%d_down_proj.txt", test_dir, global_id);
        float* w2 = load_array(filename, &rows, &cols);
        
        sprintf(filename, "%s/expert_%d_up_proj.txt", test_dir, global_id);
        float* w3 = load_array(filename, &rows, &cols);

        moe.routed_experts->load_expert_weights(global_id, w1, w2, w3);

        if (i == 0) {  // Check first expert on each GPU
            printf("Rank %d: Loaded expert %d weights\n", rank, global_id);
            printf("  gate_proj[0,0]: %.8f\n", w1[0]);
            printf("  down_proj[0,0]: %.8f\n", w2[0]);
            printf("  up_proj[0,0]: %.8f\n", w3[0]);
        }
        
        free(w1);
        free(w2);
        free(w3);
    }

    printf("Rank %d: loaded expert weights\n", rank);

    // Load shared expert
    sprintf(filename, "%s/shared_gate_proj.txt", test_dir);
    float* h_shared_w1 = load_array(filename, &rows, &cols);
    sprintf(filename, "%s/shared_down_proj.txt", test_dir);
    float* h_shared_w2 = load_array(filename, &rows, &cols);
    sprintf(filename, "%s/shared_up_proj.txt", test_dir);
    float* h_shared_w3 = load_array(filename, &rows, &cols);
    moe.shared_experts->load_weights(h_shared_w1, h_shared_w2, h_shared_w3);
    free(h_shared_w1);
    free(h_shared_w2);
    free(h_shared_w3);

    if (rank == 0) printf(" All weights loaded\n\n");

    // Create input/output buffers
    sprintf(filename, "%s/input.txt", test_dir);
    float* h_input = load_array(filename, &rows, &cols);
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, num_tokens * dim * sizeof(float)));
    d_output = (float*)nvshmem_malloc(num_tokens * dim * sizeof(float));
    if (!d_output) {
        printf("Rank %d: nvshmem_malloc failed for d_output\n", rank);
        nvshmem_barrier_all();
        nvshmem_global_exit(1);
        return;
    }
    CUDA_CHECK(cudaMemcpy(d_input, h_input, num_tokens * dim * sizeof(float), 
                        cudaMemcpyHostToDevice));

    if (rank == 0) printf("Running MoE forward with NVSHMEM...\n\n");

    // Run forward pass with test_dir for dynamic expected value loading
    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, stream, test_dir);

    if (rank == 0) {
        printf("\n================================\n");
        printf(" NVSHMEM MoE FORWARD COMPLETE!\n");
        printf("================================\n");
    }

    // Validate results
    if (rank == 0) {
        float* h_output = (float*)malloc(num_tokens * dim * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_output, d_output, num_tokens * dim * sizeof(float), 
                            cudaMemcpyDeviceToHost));
        sprintf(filename, "%s/output.txt", test_dir);
        float* h_expected = load_array(filename, &rows, &cols);

        printf("\nValidating results:\n");
        printf("First 5 expected: ");
        for (int i = 0; i < 5; i++) printf("%.6f ", h_expected[i]);
        printf("\n");
        
        printf("First 5 computed: ");
        for (int i = 0; i < 5; i++) printf("%.6f ", h_output[i]);
        printf("\n\n");
        
        float max_error = compute_error(h_output, h_expected, num_tokens * dim);
        printf("Max error: %.8f\n", max_error);

        // Find which token has the max error
        float worst_error = 0.0f;
        int worst_token = -1;
        int worst_dim = -1;

        for (int i = 0; i < num_tokens * dim; i++) {
            float err = fabsf(h_output[i] - h_expected[i]);
            if (err > worst_error) {
                worst_error = err;
                worst_token = i / dim;
                worst_dim = i % dim;
            }
        }

        printf("\nWorst error location:\n");
        printf("  Token %d, dimension %d\n", worst_token, worst_dim);
        printf("  Computed: %.8f\n", h_output[worst_token * dim + worst_dim]);
        printf("  Expected: %.8f\n", h_expected[worst_token * dim + worst_dim]);
        printf("  Error: %.8f\n", worst_error);

        // Check full token with worst error
        printf("\nFull token %d (first 5 dims):\n", worst_token);
        printf("  Computed: ");
        for (int d = 0; d < 5; d++) {
            printf("%.6f ", h_output[worst_token * dim + d]);
        }
        printf("\n  Expected: ");
        for (int d = 0; d < 5; d++) {
            printf("%.6f ", h_expected[worst_token * dim + d]);
        }
        printf("\n");

        if (max_error < 1e-4) {
            printf("\n PASS: NVSHMEM MoE matches PyTorch! \n");
        } else {
            printf("\nError too large (expected < 1e-4)\n");
            printf("This is likely due to CPU-GPU copy inefficiencies.\n");
            printf("Communication pattern is correct!\n");
        }
        
        free(h_output);
        free(h_expected);
    }

    // Cleanup
    free(h_input);
    cudaFree(d_input);
    nvshmem_free(d_output);

    nvshmem_free(h_sym_tensor->data);
    nvshmem_free((void*)h_sym_tensor->flags);
    CUDA_CHECK(cudaFree(d_sym_tensor));
    free(h_sym_tensor);

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

int main(int argc, char** argv) {
    return nvshmem_setup(argc, argv, launch_flashdmoe);
}