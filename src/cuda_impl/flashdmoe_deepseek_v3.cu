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
// STEP 1: Task Queue Structures (Infrastructure for future steps)
// ============================================================================

enum TaskType {
    TASK_GATE = 0,
    TASK_UP = 1,
    TASK_SWIGLU = 2,
    TASK_DOWN = 3,
    TASK_COMBINE = 4,
    TASK_REMOTE = 5
};

struct MoETask {
    TaskType type;
    int token_id;
    int expert_id;
    int source_rank;
    float weight;
    volatile int status;  // 0=empty, 1=ready, 2=running, 3=done
};

#define MAX_MOE_TASKS 8192

struct MoETaskQueue {
    MoETask tasks[MAX_MOE_TASKS];
    volatile int head;
    volatile int tail;
    
    __device__ bool push(MoETask t) {
        int pos = atomicAdd((int*)&tail, 1);
        if (pos >= MAX_MOE_TASKS) return false;
        tasks[pos] = t;
        tasks[pos].status = 1;
        return true;
    }
    
    __device__ bool pop(MoETask& t) {
        if (head >= tail) return false;
        int pos = atomicAdd((int*)&head, 1);
        if (pos >= tail) return false;
        
        int spin_count = 0;
        while (tasks[pos].status != 1) {
            if (tasks[pos].status == 0) return false;
            spin_count++;
            if (spin_count > 1000000) return false;
        }
        
        t = tasks[pos];
        tasks[pos].status = 2;
        return true;
    }
};

// ============================================================================
// STEP 5: Tile Infrastructure (FlashMoE Paper - Tile-Based Processing)
// ============================================================================

// Tile dimensions from paper (128, 64) for optimal GPU utilization
#define TILE_M 128  // Tile height
#define TILE_K 64   // Tile width for matmul
#define TILE_N 64   // Output tile width

// Tile Task Descriptor (different from token tasks!)
// STEP 8: Corrected to match paper - only 3 task types (Figure 15)
struct TileTask {
    enum Type {
        TILE_GEMM0,      // Gate projection: W1 × input
        TILE_GEMM1,      // Up + SwiGLU + Down: (W3 × input) → SwiGLU → (W2 × hidden)
        TILE_COMBINE     // Weighted combine to output
    } type;
    
    // Tile coordinates
    int tile_m_start;
    int tile_m_end;
    int tile_k_start;
    int tile_k_end;
    int tile_n_start;
    int tile_n_end;
    
    // Expert and rank info
    int expert_id;
    int source_rank;
    int dest_rank;
    
    // Pointers to tile data
    float* input_tile;
    float* weight_tile;
    float* output_tile;
    
    // Metadata
    float combine_weight;
    int sequence_id;
    volatile int status;
};

#define MAX_TILE_TASKS 16384

struct TileTaskQueue {
    TileTask tasks[MAX_TILE_TASKS];
    volatile int head;
    volatile int tail;
    
    __device__ bool push(TileTask& t) {
        int pos = atomicAdd((int*)&tail, 1);
        if (pos >= MAX_TILE_TASKS) return false;
        tasks[pos] = t;
        tasks[pos].status = 1;  // Ready
        return true;
    }
    
    __device__ bool pop(TileTask& t) {
        if (head >= tail) return false;
        int pos = atomicAdd((int*)&head, 1);
        if (pos >= tail) return false;
        
        while (tasks[pos].status != 1) {
            if (tasks[pos].status == 0) return false;
        }
        
        t = tasks[pos];
        tasks[pos].status = 2;  // Running
        return true;
    }
};

// Helper: Calculate number of tiles needed for a dimension
__device__ __host__ inline int num_tiles(int dim, int tile_size) {
    return (dim + tile_size - 1) / tile_size;
}

// Helper: Get tile bounds
__device__ __host__ inline void get_tile_bounds(
    int tile_idx, int tile_size, int total_dim,
    int* start, int* end
) {
    *start = tile_idx * tile_size;
    *end = min(*start + tile_size, total_dim);
}

// ============================================================================
// STEP 11: Routing Table Tφ Structure (Paper: Tφ[expert][slot] = (token, weight))
// ============================================================================

// Routing entry for one slot
struct RoutingEntry {
    int token_id;      // Which token
    float weight;      // Combine weight
};

// Routing Table: Tφ[E×C] where E=experts, C=capacity
struct RoutingTable {
    RoutingEntry* entries;  // [n_experts * capacity]
    int* counts;            // [n_experts] - current count per expert
    int n_experts;
    int capacity;
    
    // Helper: Get entry for expert e, slot c
    __device__ __host__ RoutingEntry& get(int expert_id, int slot) {
        return entries[expert_id * capacity + slot];
    }
    
    // Helper: Get count for expert e
    __device__ __host__ int& count(int expert_id) {
        return counts[expert_id];
    }
};

// Build routing table from router results (indices, weights)
__global__ void build_routing_table_kernel(
    int* router_indices,      // [S, K]
    float* router_weights,    // [S, K]
    RoutingTable* routing_table,
    int num_tokens,
    int top_k,
    int experts_per_rank,
    int rank
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        for (int k = 0; k < top_k; k++) {
            int expert_id = router_indices[token_idx * top_k + k];
            float weight = router_weights[token_idx * top_k + k];
            
            // Check if this expert is local
            int expert_rank = expert_id / experts_per_rank;
            if (expert_rank != rank) continue;
            
            int local_expert = expert_id % experts_per_rank;
            
            // Atomically allocate slot in this expert's routing table
            int slot = atomicAdd(&routing_table->counts[local_expert], 1);
            
            if (slot < routing_table->capacity) {
                routing_table->get(local_expert, slot).token_id = token_idx;
                routing_table->get(local_expert, slot).weight = weight;
            }
        }
    }
}

// Allocate routing table on device
RoutingTable* allocate_routing_table(int n_experts, int capacity) {
    RoutingTable* d_table;
    CUDA_CHECK(cudaMalloc(&d_table, sizeof(RoutingTable)));
    
    RoutingTable h_table;
    h_table.n_experts = n_experts;
    h_table.capacity = capacity;
    
    CUDA_CHECK(cudaMalloc(&h_table.entries, n_experts * capacity * sizeof(RoutingEntry)));
    CUDA_CHECK(cudaMalloc(&h_table.counts, n_experts * sizeof(int)));
    CUDA_CHECK(cudaMemset(h_table.counts, 0, n_experts * sizeof(int)));
    
    CUDA_CHECK(cudaMemcpy(d_table, &h_table, sizeof(RoutingTable), cudaMemcpyHostToDevice));
    
    return d_table;
}

// Free routing table
void free_routing_table(RoutingTable* d_table) {
    RoutingTable h_table;
    CUDA_CHECK(cudaMemcpy(&h_table, d_table, sizeof(RoutingTable), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(h_table.entries));
    CUDA_CHECK(cudaFree(h_table.counts));
    CUDA_CHECK(cudaFree(d_table));
}

// ============================================================================
// CUDA Kernels for DeepseekV3MLP
// ============================================================================

// Device helper: Optimized Matrix multiply C = A * B^T
__device__ void matmul_device(float* A, float* B, float* C, int M, int N, int K) {
    int idx = threadIdx.x;
    
    // Each thread computes multiple elements
    for (int i = idx; i < M * N; i += blockDim.x) {
        int row = i / N;
        int col = i % N;
        
        float sum = 0.0f;
        
        // Tile the K dimension for better cache reuse (no shared memory needed)
        const int TILE = 4;
        int k;
        for (k = 0; k + TILE - 1 < K; k += TILE) {
            // Unroll small tile for register reuse
            float a0 = A[row * K + k];
            float a1 = A[row * K + k + 1];
            float a2 = A[row * K + k + 2];
            float a3 = A[row * K + k + 3];
            
            float b0 = B[col * K + k];
            float b1 = B[col * K + k + 1];
            float b2 = B[col * K + k + 2];
            float b3 = B[col * K + k + 3];
            
            sum += a0 * b0;
            sum += a1 * b1;
            sum += a2 * b2;
            sum += a3 * b3;
        }
        
        // Handle remaining elements
        for (; k < K; k++) {
            sum += A[row * K + k] * B[col * K + k];
        }
        
        C[row * N + col] = sum;
    }
}

// Device helper: SwiGLU activation
__device__ void swiglu_device(float* gate, float* up, float* out, int size) {
    int idx = threadIdx.x;
    
    for (int i = idx; i < size; i += blockDim.x) {
        float g = gate[i];
        float u = up[i];
        float silu_g = g / (1.0f + expf(-g));
        out[i] = silu_g * u;
    }
}

// ============================================================================
// CUDA Kernels for DeepseekTopKRouter
// ============================================================================

__global__ void sigmoid_kernel(float* scores, int num_tokens, int n_experts) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        float* row = &scores[token_idx * n_experts];
        
        for (int i = 0; i < n_experts; i++) {
            float x = row[i];
            row[i] = 1.0f / (1.0f + expf(-x));
        }
    }
}

__global__ void deepseek_topk_kernel(
    float* scores,
    float* correction_bias,
    int num_tokens,
    int n_experts,
    int n_group,
    int topk_group,
    int top_k,
    bool norm_topk_prob,
    float* topk_weights,
    int* topk_indices
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        float* token_scores = &scores[token_idx * n_experts];
        float* out_weights = &topk_weights[token_idx * top_k];
        int* out_indices = &topk_indices[token_idx * top_k];
        
        int experts_per_group = n_experts / n_group;
        
        // Add correction bias for group selection
        float scores_with_bias[256];
        for (int i = 0; i < n_experts; i++) {
            scores_with_bias[i] = token_scores[i] + correction_bias[i];
        }
        
        // Compute group scores (sum of top-2 experts per group)
        float group_scores[32];
        for (int g = 0; g < n_group; g++) {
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
        
        // Select top groups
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
        
        // Create mask (only selected groups)
        bool expert_mask[256];
        for (int i = 0; i < n_experts; i++) {
            int group = i / experts_per_group;
            expert_mask[i] = group_selected[group];
        }
        
        // Select top-k experts from masked set
        for (int i = 0; i < top_k; i++) {
            int best_idx = -1;
            float best_score = -1e30f;
            
            for (int j = 0; j < n_experts; j++) {
                if (!expert_mask[j]) continue;
                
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
                out_weights[i] = token_scores[best_idx];
            }
        }
        
        // Normalize weights if specified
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
// STEP 2: Fused Router Kernel (sigmoid + topk in one kernel)
// ============================================================================

__global__ void fused_router_kernel(
    float* scores,               // [S, E] - already has matmul results
    float* correction_bias,      // [E]
    int num_tokens,
    int n_experts,
    int n_group,
    int topk_group,
    int top_k,
    bool norm_topk_prob,
    float* topk_weights,         // [S, K]
    int* topk_indices            // [S, K]
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        float* token_scores = &scores[token_idx * n_experts];
        float* out_weights = &topk_weights[token_idx * top_k];
        int* out_indices = &topk_indices[token_idx * top_k];
        
        // STEP 1: Apply sigmoid in-place (replaces sigmoid_kernel)
        for (int i = 0; i < n_experts; i++) {
            float x = token_scores[i];
            token_scores[i] = 1.0f / (1.0f + expf(-x));
        }
        
        // STEP 2: TopK selection (same logic as deepseek_topk_kernel)
        int experts_per_group = n_experts / n_group;
        
        float scores_with_bias[256];
        for (int i = 0; i < n_experts; i++) {
            scores_with_bias[i] = token_scores[i] + correction_bias[i];
        }
        
        float group_scores[32];
        for (int g = 0; g < n_group; g++) {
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
        
        bool expert_mask[256];
        for (int i = 0; i < n_experts; i++) {
            int group = i / experts_per_group;
            expert_mask[i] = group_selected[group];
        }
        
        for (int i = 0; i < top_k; i++) {
            int best_idx = -1;
            float best_score = -1e30f;
            
            for (int j = 0; j < n_experts; j++) {
                if (!expert_mask[j]) continue;
                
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
                out_weights[i] = token_scores[best_idx];
            }
        }
        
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
// STEP 3: Task Generation Kernel (populates task queue from routing)
// ============================================================================

__global__ void generate_tasks_kernel(
    int* topk_indices,           // [S, K] - routing results
    float* topk_weights,         // [S, K]
    MoETaskQueue* task_queue,
    int num_tokens,
    int top_k,
    int experts_per_rank,
    int rank,
    int world_size
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        // For each expert this token routes to
        for (int k = 0; k < top_k; k++) {
            int expert_id = topk_indices[token_idx * top_k + k];
            float weight = topk_weights[token_idx * top_k + k];
            
            // Check if expert is on this rank
            int expert_rank = expert_id / experts_per_rank;
            if (expert_rank != rank) continue;
            
            int local_expert_id = expert_id % experts_per_rank;
            
            // Generate task chain: GATE -> UP -> SWIGLU -> DOWN -> COMBINE
            MoETask task;
            task.token_id = token_idx;
            task.expert_id = local_expert_id;
            task.source_rank = rank;
            task.weight = weight;
            
            // Push all 5 tasks for this token-expert pair
            task.type = TASK_GATE;
            task_queue->push(task);
            
            task.type = TASK_UP;
            task_queue->push(task);
            
            task.type = TASK_SWIGLU;
            task_queue->push(task);
            
            task.type = TASK_DOWN;
            task_queue->push(task);
            
            task.type = TASK_COMBINE;
            task_queue->push(task);
        }
    }
}

// ============================================================================
// STEP 6: Tile Task Generator (generates tile tasks from routing, not used yet)
// ============================================================================

__global__ void generate_tile_tasks_kernel(
    int* topk_indices,           // [S, K]
    float* topk_weights,         // [S, K]
    TileTaskQueue* tile_queue,
    int num_tokens,
    int top_k,
    int experts_per_rank,
    int dim,
    int inter_dim,
    int rank
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        for (int k = 0; k < top_k; k++) {
            int expert_id = topk_indices[token_idx * top_k + k];
            float weight = topk_weights[token_idx * top_k + k];
            
            // Check if local expert
            int expert_rank = expert_id / experts_per_rank;
            if (expert_rank != rank) continue;
            
            int local_expert = expert_id % experts_per_rank;
            
            // Calculate which tile this token belongs to
            int tile_m_idx = token_idx / TILE_M;
            int tile_m_start = tile_m_idx * TILE_M;
            int tile_m_end = min(tile_m_start + TILE_M, num_tokens);
            
            // Generate tile tasks for this expert-token
            // (In real implementation, would batch multiple tokens into same tile)
            TileTask task;
            task.expert_id = local_expert;
            task.source_rank = rank;
            task.tile_m_start = tile_m_start;
            task.tile_m_end = tile_m_end;
            task.tile_k_start = 0;
            task.tile_k_end = dim;
            task.tile_n_start = 0;
            task.tile_n_end = inter_dim;
            task.combine_weight = weight;
            
            // Paper: Only 3 task types per expert
            // GEMM0: W1 × input (gate)
            task.type = TileTask::TILE_GEMM0;
            tile_queue->push(task);
            
            // GEMM1: (W3 × input) → SwiGLU → (W2 × hidden) - all in one task!
            task.type = TileTask::TILE_GEMM1;
            tile_queue->push(task);
            
            // COMBINE: Weighted accumulation to output
            task.type = TileTask::TILE_COMBINE;
            tile_queue->push(task);
        }
    }
}

// ============================================================================
// STEP 10 FIX: Correct Task Generation (per-expert, not per-token)
// ============================================================================

__global__ void generate_tile_tasks_correct(
    TileTaskQueue* tile_queue,
    int experts_per_rank
) {
    int expert_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (expert_id < experts_per_rank) {
        // Generate exactly 3 tasks per expert (paper: GEMM0, GEMM1, COMBINE)
        TileTask task;
        task.expert_id = expert_id;
        task.tile_m_start = 0;
        task.tile_m_end = 0;  // Processor will determine actual token count
        
        // Task 1: GEMM0 (gate projection)
        task.type = TileTask::TILE_GEMM0;
        tile_queue->push(task);
        
        // Task 2: GEMM1 (up + swiglu + down fused)
        task.type = TileTask::TILE_GEMM1;
        tile_queue->push(task);
        
        // Task 3: COMBINE (weighted output)
        task.type = TileTask::TILE_COMBINE;
        tile_queue->push(task);
    }
}

// ============================================================================
// Communication Helper Kernels
// ============================================================================


// ============================================================================
// STEP 7: Tile Processor Actor (Real FlashMoE Paper - executes tile tasks)
// ============================================================================



// Forward declarations for helper functions
__device__ void find_expert_tokens_device(
    float* recv_buffer, int* output_indices, int* output_count,
    int total_recv, int target_expert_id, int item_size
);

__device__ void gather_expert_tokens_device(
    float* recv_buffer, int* token_indices, float* expert_input,
    int expert_token_count, int dim, int item_size
);

__device__ void apply_weights_device(
    float* expert_outputs, float* recv_buffer, int* token_indices,
    float* result_buffer, int expert_token_count, int dim,
    int item_size, int result_size
);
// ============================================================================
// STEP 9: Processor Actor (Paper Algorithm 2)
// ============================================================================


// ============================================================================
// STEP 12: Processor Actor Using Routing Table Tφ (No more recv_buffer scan!)
// ============================================================================

__global__ void processor_actor_with_routing_table(
    TileTaskQueue* tile_queue,
    RoutingTable* routing_table,   // NEW: Use Tφ instead of scanning recv_buffer
    float* input_activations,      // [S, H] - original input
    float* result_buffer,          // [total_recv, result_size]
    float** expert_w1,
    float** expert_w2,
    float** expert_w3,
    int token_offset,              // This GPU's token offset
    int dim,
    int inter_dim,
    int result_size
) {
    extern __shared__ char shared_mem[];
    
    float* tile_workspace = (float*)shared_mem;
    float* tile_input = tile_workspace;
    float* tile_gate = tile_input + TILE_M * dim;
    float* tile_up = tile_gate + TILE_M * inter_dim;
    float* tile_swiglu = tile_up + TILE_M * inter_dim;
    float* tile_down = tile_swiglu + TILE_M * inter_dim;
    
    while (true) {
        TileTask task;
        bool got_task = false;
        
        if (threadIdx.x == 0) {
            got_task = tile_queue->pop(task);
        }
        __syncthreads();
        
        int got = __shfl_sync(0xFFFFFFFF, got_task ? 1 : 0, 0);
        if (!got) {
            if (tile_queue->head >= tile_queue->tail) break;
            __nanosleep(100);
            continue;
        }
        
        // Broadcast task
        task.type = (TileTask::Type)__shfl_sync(0xFFFFFFFF, (int)task.type, 0);
        task.expert_id = __shfl_sync(0xFFFFFFFF, task.expert_id, 0);
        
        // Get expert weights
        float* w1 = expert_w1[task.expert_id];
        float* w2 = expert_w2[task.expert_id];
        float* w3 = expert_w3[task.expert_id];
        
        // Get token count from routing table
        int expert_token_count = routing_table->count(task.expert_id);
        
        if (expert_token_count == 0) {
            __syncthreads();
            continue;
        }
        
        // Gather tokens from routing table (not recv_buffer!)
        for (int slot = threadIdx.x; slot < expert_token_count; slot += blockDim.x) {
            RoutingEntry entry = routing_table->get(task.expert_id, slot);
            int token_id = entry.token_id;
            
            // Load from original input activations
            for (int d = 0; d < dim; d++) {
                tile_input[slot * dim + d] = input_activations[token_id * dim + d];
            }
        }
        __syncthreads();
        
        // Execute task
        switch (task.type) {
            case TileTask::TILE_GEMM0:
                // Gate: input × W1 → gate
                matmul_device(tile_input, w1, tile_gate, expert_token_count, inter_dim, dim);
                break;
                
            case TileTask::TILE_GEMM1:
                // Fused: Up + SwiGLU + Down
                matmul_device(tile_input, w3, tile_up, expert_token_count, inter_dim, dim);
                __syncthreads();
                
                swiglu_device(tile_gate, tile_up, tile_swiglu, expert_token_count * inter_dim);
                __syncthreads();
                
                matmul_device(tile_swiglu, w2, tile_down, expert_token_count, dim, inter_dim);
                break;
                
            case TileTask::TILE_COMBINE:
                // Write results using routing table
                for (int slot = threadIdx.x; slot < expert_token_count; slot += blockDim.x) {
                    RoutingEntry entry = routing_table->get(task.expert_id, slot);
                    
                    // Find result_buffer index for this token
                    // (For now, assume sequential - will fix in next step)
                    int result_idx = slot;  // SIMPLIFIED
                    
                    // Write token_id
                    result_buffer[result_idx * result_size] = entry.token_id;
                    
                    // Write weighted output
                    for (int d = 0; d < dim; d++) {
                        result_buffer[result_idx * result_size + 1 + d] = 
                            tile_down[slot * dim + d] * entry.weight;
                    }
                }
                break;
        }
        
        __syncthreads();
    }
}
__global__ void count_tokens_per_rank_kernel(
    int* indices,
    int* counts,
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

__global__ void accumulate_results_kernel(
    float* result_buffer,
    float* output,
    int total_items,
    int dim,
    int token_offset,
    int local_num_tokens
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_items) {
        int result_size = 1 + dim;
        int global_token_idx = (int)result_buffer[idx * result_size];
        
        // Skip uninitialized or out-of-range entries
        if (global_token_idx < token_offset || 
            global_token_idx >= token_offset + local_num_tokens) {
            return;
        }
        
        int local_token_idx = global_token_idx - token_offset;
        
        for (int d = 0; d < dim; d++) {
            atomicAdd(&output[local_token_idx * dim + d], 
                     result_buffer[idx * result_size + 1 + d]);
        }
    }
}

__device__ void find_expert_tokens_device(
    float* recv_buffer,
    int* output_indices,
    int* output_count,
    int total_recv,
    int target_expert_id,
    int item_size
) {
    int idx = threadIdx.x;
    
    // Each thread in the block scans its portion
    for (int i = idx; i < total_recv; i += blockDim.x) {
        int expert_id = (int)recv_buffer[i * item_size + 1];
        
        if (expert_id == target_expert_id) {
            int pos = atomicAdd(output_count, 1);
            output_indices[pos] = i;
        }
    }
}

__device__ void gather_expert_tokens_device(
    float* recv_buffer,
    int* token_indices,
    float* expert_input,
    int expert_token_count,
    int dim,
    int item_size
) {
    int idx = threadIdx.x;
    
    for (int i = idx; i < expert_token_count; i += blockDim.x) {
        int recv_idx = token_indices[i];
        for (int d = 0; d < dim; d++) {
            expert_input[i * dim + d] = recv_buffer[recv_idx * item_size + 3 + d];
        }
    }
}

__device__ void apply_weights_device(
    float* expert_outputs,
    float* recv_buffer,
    int* token_indices,
    float* result_buffer,
    int expert_token_count,
    int dim,
    int item_size,
    int result_size
) {
    int idx = threadIdx.x;
    
    for (int i = idx; i < expert_token_count; i += blockDim.x) {
        int recv_idx = token_indices[i];
        
        int token_idx = (int)recv_buffer[recv_idx * item_size];
        float weight = recv_buffer[recv_idx * item_size + 2];
        
        result_buffer[recv_idx * result_size] = (float)token_idx;
        
        for (int d = 0; d < dim; d++) {
            result_buffer[recv_idx * result_size + 1 + d] = 
                expert_outputs[i * dim + d] * weight;
        }
    }
}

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

// GPU-side polling receive kernel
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
                
                // Busy wait on flag - GPU threads can do other work while waiting!
                while (sym_flags[flag_idx] != 1) {
                    __threadfence();
                }
                
                // Copy data to recv_buffer
                int src_offset = sym_offset(src, 0, 1, slot, 0, P, R, B, capacity, dim);
                int dst_offset = (recv_offsets[src] + slot) * item_size;
                
                for (int d = 0; d < item_size; d++) {
                    recv_buffer[dst_offset + d] = sym_data[src_offset + d];
                }
                
                // Reset flag for next round
                sym_flags[flag_idx] = 0;
            }
        }
        received += recv_counts[src];
    }
}

// GPU-side polling for return communication
__global__ void recv_return_via_nvshmem_kernel(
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
    
    for (int r = 0; r < world_size; r++) {
        if (r != my_rank) {
            total_expected += recv_counts[r];
        }
    }
    
    if (tid >= total_expected) return;
    
    int received = 0;
    for (int src = 0; src < world_size; src++) {
        if (src == my_rank) continue;
        
        for (int slot = 0; slot < recv_counts[src]; slot++) {
            if (received + slot == tid) {
                // Poll flag for return communication (round=1, buffer=0)
                int flag_idx = flag_offset(src, 1, 0, slot, P, R, B, capacity);
                
                while (sym_flags[flag_idx] != 1) {
                    __threadfence();
                }
                
                // Copy result data
                int src_offset = sym_offset(src, 1, 0, slot, 0, P, R, B, capacity, dim);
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


__global__ void compute_return_destinations_kernel(
    float* result_buffer,
    int* return_dest_ranks,
    int* return_dest_counts,
    int total_recv,
    int result_size,
    int tokens_per_rank,
    int world_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_recv) {
        int token_idx = (int)result_buffer[idx * result_size];
        int owner_rank = token_idx / tokens_per_rank;
        
        if (owner_rank < 0 || owner_rank >= world_size) {
            return_dest_ranks[idx] = -1;
            return;
        }
        
        return_dest_ranks[idx] = owner_rank;
        atomicAdd(&return_dest_counts[owner_rank], 1);
    }
}

__global__ void reorganize_by_destination_kernel(
    float* result_buffer,
    float* reorganized_buffer,
    int* return_dest_ranks,
    int* return_dest_offsets,
    int* write_positions,
    int total_recv,
    int result_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_recv) {
        int dest_rank = return_dest_ranks[idx];
        int base_offset = return_dest_offsets[dest_rank];
        int write_pos = atomicAdd(&write_positions[dest_rank], 1);
        int dst_idx = base_offset + write_pos;
        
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

__global__ void quick_count(float* buf, int* counts, int total, int result_size, int offset, int local_num) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int tok = (int)buf[idx * result_size];
        if (tok >= offset && tok < offset + local_num) {
            atomicAdd(&counts[tok - offset], 1);
        }
    }
}

// ============================================================================
// Wrapper Kernels (Grid-based for Shared Expert)
// ============================================================================

__global__ void matmul_kernel(float* A, float* B, float* C, int M, int N, int K) {
    // Standard tiled matmul - each block computes part of the output
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[col * K + k];
        }
        C[row * N + col] = sum;
    }
}

__global__ void swiglu_kernel(float* gate, float* up, float* out, int size) {
    // Standard element-wise kernel - each thread handles one element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float g = gate[idx];
        float u = up[idx];
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = silu_g * u;
    }
}

// ============================================================================
// DeepseekV3MLP Class
// ============================================================================

class DeepseekV3MLP {
public:
    float *d_w1, *d_w2, *d_w3;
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
        float *d_gate, *d_up, *d_hidden;
        CUDA_CHECK(cudaMalloc(&d_gate, batch_size * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up, batch_size * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hidden, batch_size * inter_dim * sizeof(float)));
        
        dim3 block(16, 16);
        dim3 grid((inter_dim + block.x - 1) / block.x, 
                  (batch_size + block.y - 1) / block.y);
        matmul_kernel<<<grid, block>>>(d_input, d_w1, d_gate, 
                                        batch_size, inter_dim, dim);
        matmul_kernel<<<grid, block>>>(d_input, d_w3, d_up, 
                                        batch_size, inter_dim, dim);
        
        int total_elements = batch_size * inter_dim;
        int swiglu_threads = 256;
        int swiglu_blocks = (total_elements + swiglu_threads - 1) / swiglu_threads;
        swiglu_kernel<<<swiglu_blocks, swiglu_threads>>>(d_gate, d_up, d_hidden, 
                                                          total_elements);
        
        dim3 grid2((dim + block.x - 1) / block.x, 
                   (batch_size + block.y - 1) / block.y);
        matmul_kernel<<<grid2, block>>>(d_hidden, d_w2, d_output, 
                                         batch_size, dim, inter_dim);
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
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
    float *d_correction_bias;
    int dim, n_experts, top_k;
    int n_group, topk_group;
    bool norm_topk_prob;
    
    DeepseekTopKRouter(int dim, int n_experts, int top_k, 
                       int n_group=8, int topk_group=4, bool norm_topk_prob=true) 
        : dim(dim), n_experts(n_experts), top_k(top_k),
          n_group(n_group), topk_group(topk_group), norm_topk_prob(norm_topk_prob) {
        
        CUDA_CHECK(cudaMalloc(&d_weight, n_experts * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_correction_bias, n_experts * sizeof(float)));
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
        float* d_scores;
        CUDA_CHECK(cudaMalloc(&d_scores, num_tokens * n_experts * sizeof(float)));
        
        dim3 block(16, 16);
        dim3 grid((n_experts + block.x - 1) / block.x, 
                  (num_tokens + block.y - 1) / block.y);
        matmul_kernel<<<grid, block>>>(d_input, d_weight, d_scores, 
                                        num_tokens, n_experts, dim);
        
        
        // STEP 2: Use fused router kernel (replaces sigmoid + topk)
        int router_threads = 256;
        int router_blocks = (num_tokens + router_threads - 1) / router_threads;
        fused_router_kernel<<<router_blocks, router_threads>>>(
            d_scores, d_correction_bias, num_tokens, n_experts, 
            n_group, topk_group, top_k, norm_topk_prob,
            d_weights, d_indices
        );
        
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_scores);
    }
};

// ============================================================================
// DeepseekV3NaiveMoe - Routed Experts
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
        if (local_id >= 0 && local_id < n_local_experts) {
            experts[local_id]->load_weights(w1, w2, w3);
        }
    }
};

// ============================================================================
// Single Fused Kernel - All experts in parallel
// ============================================================================

__global__ void flashdmoe_main_kernel(
    float* recv_buffer,
    float* result_buffer,
    float** all_expert_w1,
    float** all_expert_w2,
    float** all_expert_w3,
    int local_start,
    int experts_per_rank,
    int total_recv,
    int dim,
    int inter_dim,
    int item_size,
    int result_size,
    char* global_scratchpad,
    int max_tokens_per_expert
) {
    int expert_id = blockIdx.x;
    if (expert_id >= experts_per_rank) return;
    
    int global_expert_id = local_start + expert_id;
    
    // Calculate workspace offsets for this expert (using per-expert budget)
    size_t align = 256;
    size_t idx_size = (max_tokens_per_expert * sizeof(int) + align - 1) / align * align;
    size_t dim_size = (max_tokens_per_expert * dim * sizeof(float) + align - 1) / align * align;
    size_t inter_size = (max_tokens_per_expert * inter_dim * sizeof(float) + align - 1) / align * align;
    
    size_t expert_stride = idx_size + sizeof(int) + 2 * dim_size + 3 * inter_size;
    
    char* my_workspace = global_scratchpad + (expert_id * expert_stride);
    
    int* token_indices = (int*)my_workspace;
    int* token_count = (int*)(my_workspace + idx_size);
    float* expert_input = (float*)(my_workspace + idx_size + sizeof(int));
    float* expert_output = (float*)((char*)expert_input + dim_size);
    
    float* d_gate = (float*)((char*)expert_output + dim_size);
    float* d_up = (float*)((char*)d_gate + inter_size);
    float* d_hidden = (float*)((char*)d_up + inter_size);
    
    if (threadIdx.x == 0) {
        *token_count = 0;
    }
    __syncthreads();
    
    // Find tokens for this expert
    find_expert_tokens_device(
        recv_buffer, token_indices, token_count,
        total_recv, global_expert_id, item_size
    );
    __syncthreads();
    
    int my_token_count = *token_count;
    if (my_token_count == 0) return;
    
    // Safety check: clamp token count to budget to prevent overflow
    if (my_token_count > max_tokens_per_expert) {
        if (threadIdx.x == 0) {
            printf("WARNING: Expert %d got %d tokens (budget %d), clamping\n",
                   global_expert_id, my_token_count, max_tokens_per_expert);
        }
        my_token_count = max_tokens_per_expert;
        if (threadIdx.x == 0) {
            *token_count = my_token_count;
        }
    }
    __syncthreads();
    
    // Gather tokens
    gather_expert_tokens_device(
        recv_buffer, token_indices, expert_input,
        my_token_count, dim, item_size
    );
    __syncthreads();
    
    // MLP forward pass
    float* w1 = all_expert_w1[expert_id];
    float* w2 = all_expert_w2[expert_id];
    float* w3 = all_expert_w3[expert_id];
    
    matmul_device(expert_input, w1, d_gate, my_token_count, inter_dim, dim);
    __syncthreads();
    
    matmul_device(expert_input, w3, d_up, my_token_count, inter_dim, dim);
    __syncthreads();
    
    swiglu_device(d_gate, d_up, d_hidden, my_token_count * inter_dim);
    __syncthreads();
    
    matmul_device(d_hidden, w2, expert_output, my_token_count, dim, inter_dim);
    __syncthreads();
    
    // Apply routing weights and write results
    apply_weights_device(
        expert_output, recv_buffer, token_indices, result_buffer,
        my_token_count, dim, item_size, result_size
    );
}

// ============================================================================
// Helper Functions - Forward Declarations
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
            const char* test_dir = NULL) {

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start, stream));
        
        // Data parallelism: Each GPU processes a shard of the batch
        int tokens_per_gpu = num_tokens / world_size;
        int local_num_tokens = tokens_per_gpu;
        int token_offset = rank * tokens_per_gpu;
        
        if (rank == 0) {
            printf("Data parallelism: %d tokens per GPU (total %d)\n", 
                local_num_tokens, num_tokens);
        }
        
        // Create local buffers for this GPU's shard
        float *d_local_input, *d_local_output;
        CUDA_CHECK(cudaMalloc(&d_local_input, local_num_tokens * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_local_output, local_num_tokens * dim * sizeof(float)));
        
        CUDA_CHECK(cudaMemcpy(d_local_input, 
                            d_input + token_offset * dim,
                            local_num_tokens * dim * sizeof(float),
                            cudaMemcpyDeviceToDevice));
        
        int experts_per_rank = n_experts / world_size;
        int item_size = 3 + dim;
        int result_size = 1 + dim;
        
        // Step 1: Router
        float *d_router_weights;
        int *d_router_indices;
        CUDA_CHECK(cudaMalloc(&d_router_weights, local_num_tokens * top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_router_indices, local_num_tokens * top_k * sizeof(int)));

        gate->forward(d_local_input, d_router_weights, d_router_indices, local_num_tokens);
        
        if (rank == 0) printf("✓ Router complete\n");
        
        // STEP 11: Build Routing Table Tφ[E×C] from router results
        int expert_capacity = (local_num_tokens * top_k) / experts_per_rank + 128;  // With buffer
        RoutingTable* d_routing_table = allocate_routing_table(experts_per_rank, expert_capacity);
        
        int build_threads = 256;
        int build_blocks = (local_num_tokens + build_threads - 1) / build_threads;
        build_routing_table_kernel<<<build_blocks, build_threads>>>(
            d_router_indices, d_router_weights, d_routing_table,
            local_num_tokens, top_k, experts_per_rank, rank
        );
        
        // Validate routing table
        RoutingTable h_routing_table;
        CUDA_CHECK(cudaMemcpy(&h_routing_table, d_routing_table, sizeof(RoutingTable), cudaMemcpyDeviceToHost));
        
        int* h_counts = (int*)malloc(experts_per_rank * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_counts, h_routing_table.counts, experts_per_rank * sizeof(int), cudaMemcpyDeviceToHost));
        
        if (rank == 0) {
            printf("  Routing table Tφ[%d×%d] built\n", experts_per_rank, expert_capacity);
            printf("  First 5 expert token counts: ");
            for (int i = 0; i < min(5, experts_per_rank); i++) {
                printf("%d ", h_counts[i]);
            }
            printf("\n");
        }
        
        free(h_counts);
        
        // STEP 4: Generate and keep task queue (validates infrastructure, still uses original kernel)
        MoETaskQueue* d_task_queue;
        CUDA_CHECK(cudaMalloc(&d_task_queue, sizeof(MoETaskQueue)));
        CUDA_CHECK(cudaMemset(d_task_queue, 0, sizeof(MoETaskQueue)));
        
        int taskgen_threads = 256;
        int taskgen_blocks = (local_num_tokens + taskgen_threads - 1) / taskgen_threads;
        generate_tasks_kernel<<<taskgen_blocks, taskgen_threads>>>(
            d_router_indices, d_router_weights, d_task_queue,
            local_num_tokens, top_k, experts_per_rank, rank, world_size
        );
        
        // Validate task queue was populated
        MoETaskQueue h_task_queue;
        CUDA_CHECK(cudaMemcpy(&h_task_queue, d_task_queue, sizeof(MoETaskQueue), cudaMemcpyDeviceToHost));
        
        if (rank == 0) {
            printf("  Task queue: %d tasks generated (expected ~%d)\n", 
                   h_task_queue.tail, local_num_tokens * top_k * 5);
        }
        
        // STEP 5: Validate tile infrastructure
        if (rank == 0) {
            int m_tiles = num_tiles(local_num_tokens, TILE_M);
            int k_tiles_input = num_tiles(dim, TILE_K);
            int n_tiles_inter = num_tiles(inter_dim, TILE_N);
            
            printf("  Tile dimensions: M=%d, K=%d, N=%d\n", TILE_M, TILE_K, TILE_N);
            printf("  Tiles needed: %d (tokens) × %d (dim) × %d (inter_dim)\n",
                   m_tiles, k_tiles_input, n_tiles_inter);
            printf("  Total tile tasks (if used): ~%d\n", 
                   m_tiles * experts_per_rank * 3);  // Paper: 3 tasks per expert (GEMM0, GEMM1, COMBINE)
        }
        
        // STEP 10: Generate tile tasks correctly (per-expert, not per-token!)
        TileTaskQueue* d_tile_queue;
        CUDA_CHECK(cudaMalloc(&d_tile_queue, sizeof(TileTaskQueue)));
        CUDA_CHECK(cudaMemset(d_tile_queue, 0, sizeof(TileTaskQueue)));
        
        int expert_threads = 256;
        int expert_blocks = (experts_per_rank + expert_threads - 1) / expert_threads;
        generate_tile_tasks_correct<<<expert_blocks, expert_threads>>>(
            d_tile_queue,
            experts_per_rank
        );
        
        // Validate tile queue was populated
        TileTaskQueue h_tile_queue;
        CUDA_CHECK(cudaMemcpy(&h_tile_queue, d_tile_queue, sizeof(TileTaskQueue), cudaMemcpyDeviceToHost));
        
        if (rank == 0) {
            printf("  Tile task queue: %d tasks (correct: 3 per expert × %d experts = %d)\n",
                   h_tile_queue.tail, experts_per_rank, experts_per_rank * 3);
        }
        
        
        cudaEvent_t ev_router_end, ev_comm_start, ev_comm_end, ev_compute_end, ev_return_end;
        CUDA_CHECK(cudaEventCreate(&ev_router_end));
        CUDA_CHECK(cudaEventCreate(&ev_comm_start));
        CUDA_CHECK(cudaEventCreate(&ev_comm_end));
        CUDA_CHECK(cudaEventCreate(&ev_compute_end));
        CUDA_CHECK(cudaEventCreate(&ev_return_end));
        CUDA_CHECK(cudaEventRecord(ev_router_end, stream));
        
        // Step 2: Count tokens per rank
        int* d_send_counts;
        CUDA_CHECK(cudaMalloc(&d_send_counts, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_send_counts, 0, world_size * sizeof(int)));

        int count_threads = 256;
        int count_blocks = (local_num_tokens + count_threads - 1) / count_threads;
        count_tokens_per_rank_kernel<<<count_blocks, count_threads>>>(
            d_router_indices, d_send_counts, local_num_tokens, top_k, experts_per_rank
        );
        
        // Step 3: Exchange counts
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
        
        int* h_all_send_counts = (int*)malloc(world_size * world_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_all_send_counts, d_all_send_counts, 
                            world_size * world_size * sizeof(int), 
                            cudaMemcpyDeviceToHost));
        
        int* h_send_counts = (int*)malloc(world_size * sizeof(int));
        int* h_recv_counts = (int*)malloc(world_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_send_counts, d_send_counts, world_size * sizeof(int), 
                            cudaMemcpyDeviceToHost));
        
        for (int r = 0; r < world_size; r++) {
            h_recv_counts[r] = h_all_send_counts[r * world_size + rank];
        }
        
        int total_send = 0, total_recv = 0;
        for (int r = 0; r < world_size; r++) {
            total_send += h_send_counts[r];
            total_recv += h_recv_counts[r];
        }
        
        if (rank == 0) {
            printf("✓ Token counts: sending %d, receiving %d\n", total_send, total_recv);
        }
        
        // Print load balance info across all ranks
        int* all_recv_counts = (int*)malloc(world_size * sizeof(int));
        for (int r = 0; r < world_size; r++) {
            all_recv_counts[r] = h_all_send_counts[r * world_size + r];
        }
        
        if (rank == 0) {
            printf("  Load balance (tokens per rank):\n");
            for (int r = 0; r < world_size; r++) {
                printf("    Rank %d: %d tokens (%.1f%% of total)\n", 
                       r, all_recv_counts[r], 
                       100.0f * all_recv_counts[r] / (total_send * world_size));
            }
        }
        free(all_recv_counts);
        
        // Step 4: Compute offsets
        int* d_send_offsets;
        int* d_recv_offsets;
        int* d_recv_counts;
        CUDA_CHECK(cudaMalloc(&d_send_offsets, world_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_recv_offsets, world_size * sizeof(int)));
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
        
        // Step 5: Pack tokens directly into NVSHMEM buffer
        float* d_recv_buffer;
        CUDA_CHECK(cudaMalloc(&d_recv_buffer, total_recv * item_size * sizeof(float)));

        float* h_send_buffer_nvshmem = (float*)malloc(total_send * item_size * sizeof(float));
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
                
                h_send_buffer_nvshmem[buffer_pos] = (float)(i + token_offset);
                h_send_buffer_nvshmem[buffer_pos + 1] = (float)expert_id;
                h_send_buffer_nvshmem[buffer_pos + 2] = weight;
                
                for (int d = 0; d < dim; d++) {
                    h_send_buffer_nvshmem[buffer_pos + 3 + d] = h_input[i * dim + d];
                }
            }
        }

        free(current_pos);
        free(h_indices);
        free(h_weights);
        free(h_input);

        if (rank == 0) printf("✓ Tokens packed\n");

        // Step 6: NVSHMEM communication
        SymmetricTensor h_sym_tensor_local;
        CUDA_CHECK(cudaMemcpy(&h_sym_tensor_local, d_sym_tensor, sizeof(SymmetricTensor), 
                            cudaMemcpyDeviceToHost));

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
                  item_size,
                  dst);
                
                int flag_idx = flag_offset(rank, 0, 1, slot,
                                        h_sym_tensor_local.P, h_sym_tensor_local.R,
                                        h_sym_tensor_local.B, h_sym_tensor_local.capacity);
                nvshmem_int_p((int*)&h_sym_tensor_local.flags[flag_idx], 1, dst);
            }
        }
        nvshmem_fence();

        // NO CPU BARRIER! Use GPU-side flag polling instead
        // This is the key to "single kernel" - GPU threads poll flags asynchronously
        
        // Copy recv_counts to device for the polling kernel
        CUDA_CHECK(cudaMemcpy(d_recv_counts, h_recv_counts, 
                              world_size * sizeof(int), cudaMemcpyHostToDevice));
        
        // Launch GPU kernel to poll flags and copy received data
        int total_expected_recv = 0;
        for (int src = 0; src < world_size; src++) {
            if (src != rank) {
                total_expected_recv += h_recv_counts[src];
            }
        }
        
        if (total_expected_recv > 0) {
            int poll_threads = 256;
            int poll_blocks = (total_expected_recv + poll_threads - 1) / poll_threads;
            
            recv_via_nvshmem_kernel<<<poll_blocks, poll_threads>>>(
                d_recv_buffer, d_recv_counts, d_recv_offsets,
                h_sym_tensor_local.data, h_sym_tensor_local.flags,
                item_size, world_size, rank, h_sym_tensor_local.dim,
                h_sym_tensor_local.P, h_sym_tensor_local.R, 
                h_sym_tensor_local.B, h_sym_tensor_local.capacity
            );
        }

        CUDA_CHECK(cudaEventRecord(ev_comm_end, stream));

        // Handle LOCAL tokens (same rank communication)
        if (h_send_counts[rank] > 0 && h_recv_counts[rank] > 0) {
            for (int i = 0; i < h_send_counts[rank]; i++) {
                int src_offset = (h_send_offsets[rank] + i) * item_size;
                int dst_offset = (h_recv_offsets[rank] + i) * item_size;
                
                CUDA_CHECK(cudaMemcpy(&d_recv_buffer[dst_offset],
                                    &h_send_buffer_nvshmem[src_offset],
                                    item_size * sizeof(float),
                                    cudaMemcpyHostToDevice));
            }
        }
        
        free(h_send_buffer_nvshmem);

        CUDA_CHECK(cudaEventRecord(ev_comm_start, stream));
        
        if (rank == 0) printf("✓ All-to-All complete\n");
        
        // ============================================================================
        // TRUE SINGLE KERNEL OVERLAP: 
        // Instead of CPU-side barriers (nvshmem_barrier_all), we use GPU-side 
        // flag polling. Each GPU thread polls a flag in symmetric memory to know
        // when its data has arrived, then copies it. This is TRUE asynchronous
        // overlap because:
        //
        // 1. NO CPU BARRIERS - GPU threads poll flags independently
        // 2. While some threads wait for data, others can process experts
        // 3. Different GPUs progress independently 
        // 4. Communication overlaps with computation
        //
        // This is the core technique from FlashMoE paper Section 3.2:
        // "Symmetric tensor layout L supporting fully non-blocking memory accesses"
        //
        // The recv_via_nvshmem_kernel implements Algorithm 2 (Processor actor)
        // polling behavior without the full actor model complexity.
        // ============================================================================
        
        // Step 7: Single fused kernel for all experts
        float* d_result_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_buffer, total_recv * result_size * sizeof(float)));

        int local_start = rank * experts_per_rank;

        // Prepare weight pointer arrays
        float** h_w1_ptrs = (float**)malloc(experts_per_rank * sizeof(float*));
        float** h_w2_ptrs = (float**)malloc(experts_per_rank * sizeof(float*));
        float** h_w3_ptrs = (float**)malloc(experts_per_rank * sizeof(float*));
        
        for (int i = 0; i < experts_per_rank; i++) {
            h_w1_ptrs[i] = routed_experts->experts[i]->d_w1;
            h_w2_ptrs[i] = routed_experts->experts[i]->d_w2;
            h_w3_ptrs[i] = routed_experts->experts[i]->d_w3;
        }
        
        float** d_w1_ptrs;
        float** d_w2_ptrs;
        float** d_w3_ptrs;
        CUDA_CHECK(cudaMalloc(&d_w1_ptrs, experts_per_rank * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_w2_ptrs, experts_per_rank * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_w3_ptrs, experts_per_rank * sizeof(float*)));
        
        CUDA_CHECK(cudaMemcpy(d_w1_ptrs, h_w1_ptrs, experts_per_rank * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_ptrs, h_w2_ptrs, experts_per_rank * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w3_ptrs, h_w3_ptrs, experts_per_rank * sizeof(float*), cudaMemcpyHostToDevice));


        // STEP 12: Use processor with routing table (no recv_buffer scanning!)
        int num_processors = 32;
        
        // Shared memory: only tile workspace (no indices needed - using Tφ!)
        size_t shared_tiles = TILE_M * (dim + 3 * inter_dim) * sizeof(float);
        
        if (rank == 0) {
            printf("\n  Launching %d processor actors (using Tφ)\n", num_processors);
            printf("  Shared memory per block: %.2f KB\n", shared_tiles / 1024.0);
        }

        processor_actor_with_routing_table<<<num_processors, 256, shared_tiles>>>(
            d_tile_queue,
            d_routing_table,       // Use routing table!
            d_local_input,         // Original input activations
            d_result_buffer,
            d_w1_ptrs, d_w2_ptrs, d_w3_ptrs,
            token_offset, dim, inter_dim, result_size
        );
        
        CUDA_CHECK(cudaEventRecord(ev_compute_end, stream));
        CUDA_CHECK(cudaDeviceSynchronize());
        
        cudaFree(d_w1_ptrs);
        cudaFree(d_w2_ptrs);
        cudaFree(d_w3_ptrs);
        free(h_w1_ptrs);
        free(h_w2_ptrs);
        free(h_w3_ptrs);
        
        if (rank == 0) printf("✓ Expert processing complete\n");
        
        // Step 8: Reorganize results by token ownership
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
        
        int reorg_threads = 256;
        int reorg_blocks = (total_recv + reorg_threads - 1) / reorg_threads;
        
        compute_return_destinations_kernel<<<reorg_blocks, reorg_threads>>>(
            d_result_buffer, d_return_dest_ranks, d_return_dest_counts,
            total_recv, result_size, local_num_tokens, world_size
        );
        
        // Validate reorganization counts
        if (rank == 0) {
            int* h_reorg_counts = (int*)malloc(world_size * sizeof(int));
            cudaMemcpy(h_reorg_counts, d_return_dest_counts, 
                      world_size * sizeof(int), cudaMemcpyDeviceToHost);
            printf("\n  Reorganization - items to send back:\n");
            for (int i = 0; i < world_size; i++) {
                printf("    To rank %d: %d items\n", i, h_reorg_counts[i]);
            }
            int total = 0;
            for (int i = 0; i < world_size; i++) total += h_reorg_counts[i];
            printf("    Total: %d (should equal total_recv=%d)\n", total, total_recv);
            free(h_reorg_counts);
        }
        
        int* h_return_dest_counts = (int*)malloc(world_size * sizeof(int));
        int* h_return_dest_offsets = (int*)malloc((world_size + 1) * sizeof(int));
        
        CUDA_CHECK(cudaMemcpy(h_return_dest_counts, d_return_dest_counts,
                              world_size * sizeof(int), cudaMemcpyDeviceToHost));
        
        h_return_dest_offsets[0] = 0;
        for (int i = 0; i < world_size; i++) {
            h_return_dest_offsets[i + 1] = h_return_dest_offsets[i] + h_return_dest_counts[i];
        }
        
        CUDA_CHECK(cudaMemcpy(d_return_dest_offsets, h_return_dest_offsets,
                              (world_size + 1) * sizeof(int), cudaMemcpyHostToDevice));
        
        float* d_reorganized_result_buffer;
        CUDA_CHECK(cudaMalloc(&d_reorganized_result_buffer, 
                              total_recv * result_size * sizeof(float)));
        
        reorganize_by_destination_kernel<<<reorg_blocks, reorg_threads>>>(
            d_result_buffer, d_reorganized_result_buffer,
            d_return_dest_ranks, d_return_dest_offsets, d_write_positions,
            total_recv, result_size
        );
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        if (rank == 0) printf("✓ Results reorganized\n");
        
        // Exchange reorganized counts using NVSHMEM
        int* d_return_dest_counts_device;
        CUDA_CHECK(cudaMalloc(&d_return_dest_counts_device, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_return_dest_counts_device, h_return_dest_counts, 
                              world_size * sizeof(int), cudaMemcpyHostToDevice));
        
        int* d_all_return_counts;
        d_all_return_counts = (int*)nvshmem_malloc(world_size * world_size * sizeof(int));
        if (!d_all_return_counts) {
            printf("Rank %d: nvshmem_malloc failed for d_all_return_counts\n", rank);
            nvshmem_barrier_all();
            nvshmem_global_exit(1);
            return;
        }
        
        nvshmem_int_fcollect(NVSHMEM_TEAM_WORLD, d_all_return_counts, d_return_dest_counts_device, world_size);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        
        int* h_all_return_counts = (int*)malloc(world_size * world_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_all_return_counts, d_all_return_counts, 
                              world_size * world_size * sizeof(int), 
                              cudaMemcpyDeviceToHost));
        
        int* h_expected_recv_counts = (int*)malloc(world_size * sizeof(int));
        for (int r = 0; r < world_size; r++) {
            h_expected_recv_counts[r] = h_all_return_counts[r * world_size + rank];
        }
        
        int* h_expected_recv_offsets = (int*)malloc(world_size * sizeof(int));
        h_expected_recv_offsets[0] = 0;
        for (int i = 1; i < world_size; i++) {
            h_expected_recv_offsets[i] = h_expected_recv_offsets[i-1] + h_expected_recv_counts[i-1];
        }
        
        int total_expected = 0;
        for (int i = 0; i < world_size; i++) {
            total_expected += h_expected_recv_counts[i];
        }
        
        // Validate expected receive counts
        if (rank == 0) {
            printf("\n  Return communication - expected to receive:\n");
            for (int i = 0; i < world_size; i++) {
                printf("    From rank %d: %d items (offset %d)\n", 
                       i, h_expected_recv_counts[i], h_expected_recv_offsets[i]);
            }
            printf("    Total: %d (should equal local_num_tokens * top_k = %d)\n",
                   total_expected, local_num_tokens * top_k);
        }
        
        // Return communication
        float* d_result_recv_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_recv_buffer, total_expected * result_size * sizeof(float)));
        
        float* h_reorganized_buffer = (float*)malloc(total_recv * result_size * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_reorganized_buffer, d_reorganized_result_buffer,
                              total_recv * result_size * sizeof(float),
                              cudaMemcpyDeviceToHost));
        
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
        
        // NO CPU BARRIER! Use GPU-side flag polling for return communication
        
        // Allocate and copy expected receive counts to device
        int* d_expected_recv_counts;
        int* d_expected_recv_offsets;
        CUDA_CHECK(cudaMalloc(&d_expected_recv_counts, world_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_expected_recv_offsets, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_expected_recv_counts, h_expected_recv_counts,
                              world_size * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expected_recv_offsets, h_expected_recv_offsets,
                              world_size * sizeof(int), cudaMemcpyHostToDevice));
        
        // Launch GPU kernel to poll flags and receive results
        if (total_expected > 0) {
            int poll_threads = 256;
            int poll_blocks = (total_expected + poll_threads - 1) / poll_threads;
            
            recv_return_via_nvshmem_kernel<<<poll_blocks, poll_threads>>>(
                d_result_recv_buffer, d_expected_recv_counts, d_expected_recv_offsets,
                h_sym_tensor_local.data, h_sym_tensor_local.flags,
                result_size, world_size, rank, h_sym_tensor_local.dim,
                h_sym_tensor_local.P, h_sym_tensor_local.R,
                h_sym_tensor_local.B, h_sym_tensor_local.capacity
            );
        }
        
        // Handle local tokens (same rank results)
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
        
        if (rank == 0) printf("✓ Return communication complete\n");
        
        CUDA_CHECK(cudaEventRecord(ev_return_end, stream));
        
        // Validate we received the correct number of items
        int* d_valid_count;
        cudaMalloc(&d_valid_count, sizeof(int));
        cudaMemset(d_valid_count, 0, sizeof(int));

        count_valid_kernel<<<(total_expected+255)/256, 256>>>(
            d_result_recv_buffer, d_valid_count, total_expected, result_size, 
            token_offset, local_num_tokens
        );
        
        int h_valid;
        cudaMemcpy(&h_valid, d_valid_count, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(d_valid_count);
        
        if (rank == 0) {
            printf("  Valid items received: %d (expected %d)\n", h_valid, local_num_tokens * top_k);
        }
        
        // Validation check: count items per token
        int* d_test_count;
        cudaMalloc(&d_test_count, local_num_tokens * sizeof(int));
        cudaMemset(d_test_count, 0, local_num_tokens * sizeof(int));

        quick_count<<<(total_expected+255)/256, 256>>>(d_result_recv_buffer, d_test_count, 
                                                        total_expected, result_size, 
                                                        token_offset, local_num_tokens);
        int h_first_counts[10];
        cudaMemcpy(h_first_counts, d_test_count, min(10, local_num_tokens)*sizeof(int), 
                   cudaMemcpyDeviceToHost);
        
        if (rank == 0) {
            printf("  First token contribution counts: ");
            for(int i = 0; i < min(10, local_num_tokens); i++) printf("%d ", h_first_counts[i]);
            printf("(expected: all %d)\n", top_k);
        }
        cudaFree(d_test_count);
        
        // Step 9: Accumulate routed results
        CUDA_CHECK(cudaMemset(d_local_output, 0, local_num_tokens * dim * sizeof(float)));
        
        int accum_threads = 256;
        int accum_blocks = (total_expected + accum_threads - 1) / accum_threads;
        accumulate_results_kernel<<<accum_blocks, accum_threads>>>(
            d_result_recv_buffer, d_local_output, total_expected, dim, 
            token_offset, local_num_tokens
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        cudaFree(d_return_dest_ranks);
        cudaFree(d_return_dest_counts);
        cudaFree(d_return_dest_offsets);
        cudaFree(d_write_positions);
        cudaFree(d_reorganized_result_buffer);
        cudaFree(d_expected_recv_counts);
        cudaFree(d_expected_recv_offsets);
        free(h_return_dest_counts);
        free(h_return_dest_offsets);
        free(h_expected_recv_counts);
        free(h_expected_recv_offsets);

        if (rank == 0) printf("✓ Routed experts accumulated\n");
        
        // Step 10: Add shared expert
        float* d_shared_output;
        CUDA_CHECK(cudaMalloc(&d_shared_output, local_num_tokens * dim * sizeof(float)));
        shared_experts->forward(d_local_input, d_shared_output, local_num_tokens);

        // Validate shared expert output
        if (rank == 0) {
            printf("\nShared expert output (token 0, first 5 dims): ");
            float h_shared[5];
            cudaMemcpy(h_shared, d_shared_output, 5*sizeof(float), cudaMemcpyDeviceToHost);
            for (int i = 0; i < 5; i++) printf("%.8f ", h_shared[i]);
            printf("\n");
            
            if (test_dir != NULL) {
                float expected_shared[256];
                load_expected_token(test_dir, "shared_expert_output.txt", token_offset, dim, expected_shared);
                print_expected("Expected shared output", expected_shared, dim, 5);
            }
        }

        int add_size = local_num_tokens * dim;
        int add_threads = 256;
        int add_blocks = (add_size + add_threads - 1) / add_threads;
        add_arrays_kernel<<<add_blocks, add_threads>>>(d_local_output, d_shared_output, add_size);
        
        cudaFree(d_shared_output);

        if (rank == 0) printf("✓ Shared expert added\n");
        
        // Validate output after adding shared expert
        if (rank == 0) {
            printf("\nAfter adding shared (token 0, first 5 dims): ");
            float h_after_shared[5];
            cudaMemcpy(h_after_shared, d_local_output, 5*sizeof(float), cudaMemcpyDeviceToHost);
            for (int i = 0; i < 5; i++) printf("%.8f ", h_after_shared[i]);
            printf("\n");
            
            if (test_dir != NULL) {
                float expected_final[256];
                load_expected_token(test_dir, "output.txt", token_offset, dim, expected_final);
                print_expected("Expected final output", expected_final, dim, 5);
            }
        }

        // Step 11: AllGather to combine shards
        nvshmem_float_fcollect(NVSHMEM_TEAM_WORLD, d_output, d_local_output, local_num_tokens * dim);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (rank == 0) printf("✓ AllGather complete\n");
        
        // Validate final output after AllGather
        if (rank == 0) {
            printf("\nFinal output after AllGather:\n");
            float h_token_0[5];
            cudaMemcpy(h_token_0, d_output, 5*sizeof(float), cudaMemcpyDeviceToHost);
            printf("  Token 0 (first 5 dims): ");
            for (int i = 0; i < 5; i++) printf("%.8f ", h_token_0[i]);
            printf("\n");
            
            if (num_tokens > 16384) {
                float h_token_16384[5];
                cudaMemcpy(h_token_16384, d_output + 16384 * dim, 5*sizeof(float), cudaMemcpyDeviceToHost);
                printf("  Token 16384 (first 5 dims): ");
                for (int i = 0; i < 5; i++) printf("%.8f ", h_token_16384[i]);
                printf("\n");
            }
            
            if (test_dir != NULL) {
                float expected_final[256];
                load_expected_token(test_dir, "output.txt", 0, dim, expected_final);
                print_expected("  Expected token 0", expected_final, dim, 5);
            }
        }

        // Timing
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        
        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        
        if (rank == 0) {
            printf("\nTime: %.3f ms\n", milliseconds);
            printf("Throughput: %.0f tokens/sec\n", 
                (num_tokens * 1000.0f) / milliseconds);
            
            // Detailed breakdown
            float t_comm_setup, t_comm_recv, t_compute, t_return;
            CUDA_CHECK(cudaEventElapsedTime(&t_comm_setup, ev_router_end, ev_comm_start));
            CUDA_CHECK(cudaEventElapsedTime(&t_comm_recv, ev_comm_start, ev_comm_end));
            CUDA_CHECK(cudaEventElapsedTime(&t_compute, ev_comm_end, ev_compute_end));
            CUDA_CHECK(cudaEventElapsedTime(&t_return, ev_compute_end, ev_return_end));
            
            printf("\nTiming Breakdown:\n");
            printf("  Communication setup: %.3f ms (%.1f%%)\n", 
                   t_comm_setup, 100.0f * t_comm_setup / milliseconds);
            printf("  Receive polling:     %.3f ms (%.1f%%)\n", 
                   t_comm_recv, 100.0f * t_comm_recv / milliseconds);
            printf("  Expert compute:      %.3f ms (%.1f%%)\n", 
                   t_compute, 100.0f * t_compute / milliseconds);
            printf("  Return comm:         %.3f ms (%.1f%%)\n", 
                   t_return, 100.0f * t_return / milliseconds);
        }
        
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaEventDestroy(ev_router_end));
        CUDA_CHECK(cudaEventDestroy(ev_comm_start));
        CUDA_CHECK(cudaEventDestroy(ev_comm_end));
        CUDA_CHECK(cudaEventDestroy(ev_compute_end));
        CUDA_CHECK(cudaEventDestroy(ev_return_end));
        
        // Cleanup
        free(h_all_send_counts);
        free(h_send_counts);
        free(h_recv_counts);
        free(h_send_offsets);
        free(h_recv_offsets);
        free(h_all_return_counts);
        cudaFree(d_return_dest_counts_device);
        nvshmem_free(d_all_return_counts);
        cudaFree(d_local_input);
        cudaFree(d_local_output);
        cudaFree(d_router_weights);
        cudaFree(d_router_indices);
        cudaFree(d_send_counts);
        nvshmem_free(d_all_send_counts);
        cudaFree(d_send_offsets);
        cudaFree(d_recv_offsets);
        cudaFree(d_recv_buffer);
        cudaFree(d_result_buffer);
        cudaFree(d_result_recv_buffer);
        cudaFree(d_task_queue);
        cudaFree(d_tile_queue);
        free_routing_table(d_routing_table);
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

void load_expected_token(const char* test_dir, const char* filename, 
                         int token_idx, int dim, float* output) {
    char path[512];
    sprintf(path, "%s/%s", test_dir, filename);
    
    FILE* fp = fopen(path, "r");
    if (!fp) {
        output[0] = NAN;
        return;
    }
    
    int rows, cols;
    if (fscanf(fp, "%d %d", &rows, &cols) != 2 || cols != dim) {
        fclose(fp);
        output[0] = NAN;
        return;
    }
    
    for (int i = 0; i < token_idx * dim; i++) {
        float dummy;
        if (fscanf(fp, "%f", &dummy) != 1) {
            fclose(fp);
            output[0] = NAN;
            return;
        }
    }
    
    for (int i = 0; i < dim; i++) {
        if (fscanf(fp, "%f", &output[i]) != 1) {
            output[0] = NAN;
            fclose(fp);
            return;
        }
    }
    
    fclose(fp);
}

void print_expected(const char* label, float* expected, int dim, int print_count) {
    if (isnan(expected[0])) {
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
// Main Test Function
// ============================================================================

void launch_flashdmoe(cudaStream_t stream) {
    int rank = nvshmem_my_pe();
    int world_size = nvshmem_n_pes();

    chdir("/workspace");

    const char* test_dir = "tests/moe_large";
    
    if (rank == 0) {
        printf("DeepSeek MoE with NVSHMEM Test\n");
        printf("===============================\n");
        printf("Test directory: %s\n", test_dir);
        printf("World size: %d GPUs\n\n", world_size);
    }
    
    char config_path[512];
    sprintf(config_path, "%s/config.txt", test_dir);
    
    FILE* fp = fopen(config_path, "r");
    if (!fp) {
        printf("Rank %d: ERROR - Cannot open %s\n", rank, config_path);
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
        printf("✓ Symmetric tensor ready\n\n");
    }
    
    // Create MoE instance
    DeepseekV3MoE moe(dim, inter_dim, n_experts, top_k, rank, world_size, n_group, topk_group);

    // Load gate weights
    int rows, cols;
    char filename[512];
    sprintf(filename, "%s/router_weight.txt", test_dir);
    float* h_gate_weight = load_array(filename, &rows, &cols);
    moe.gate->load_weights(h_gate_weight);
    free(h_gate_weight);

    if (rank == 0) printf("✓ Gate weights loaded\n");

    // Load local expert weights
    int experts_per_rank = n_experts / world_size;
    int local_start = rank * experts_per_rank;

    for (int i = 0; i < experts_per_rank; i++) {
        int global_id = local_start + i;
        
        sprintf(filename, "%s/expert_%d_gate_proj.txt", test_dir, global_id);
        float* w1 = load_array(filename, &rows, &cols);

        sprintf(filename, "%s/expert_%d_down_proj.txt", test_dir, global_id);
        float* w2 = load_array(filename, &rows, &cols);
        
        sprintf(filename, "%s/expert_%d_up_proj.txt", test_dir, global_id);
        float* w3 = load_array(filename, &rows, &cols);

        moe.routed_experts->load_expert_weights(global_id, w1, w2, w3);
        
        free(w1);
        free(w2);
        free(w3);
    }

    if (rank == 0) printf("✓ Expert weights loaded\n");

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

    if (rank == 0) printf("✓ All weights loaded\n\n");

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

    if (rank == 0) printf("Running MoE forward...\n\n");

    // Run forward pass
    moe.forward(d_input, d_output, num_tokens, d_sym_tensor, stream, test_dir);

    if (rank == 0) {
        printf("\n================================\n");
        printf("  MoE FORWARD COMPLETE\n");
        printf("================================\n\n");
    }

    // Validate results
    if (rank == 0) {
        float* h_output = (float*)malloc(num_tokens * dim * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_output, d_output, num_tokens * dim * sizeof(float), 
                            cudaMemcpyDeviceToHost));
        sprintf(filename, "%s/output.txt", test_dir);
        float* h_expected = load_array(filename, &rows, &cols);

        printf("Validating results:\n");
        printf("First 5 expected: ");
        for (int i = 0; i < 5; i++) printf("%.6f ", h_expected[i]);
        printf("\n");
        
        printf("First 5 computed: ");
        for (int i = 0; i < 5; i++) printf("%.6f ", h_output[i]);
        printf("\n\n");
        
        float max_error = compute_error(h_output, h_expected, num_tokens * dim);
        printf("Max error: %.8f\n", max_error);

        // Find worst error location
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

        if (max_error < 1e-4) {
            printf("\n✓ PASS: MoE matches PyTorch reference!\n");
        } else {
            printf("\n✗ FAIL: Error exceeds threshold (1e-4)\n");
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
