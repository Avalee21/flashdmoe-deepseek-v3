/*
 * FlashDMoE v5 - cuBLAS Expert Processing
 * 
 * Key change: Replace naive matmul with cuBLAS (Tensor Core acceleration).
 * - Token sorting by expert for contiguous cuBLAS batches
 * - Host-side per-expert cuBLAS GEMM loop (gate, up, down projections)
 * - Communication infrastructure unchanged from v4 (symmetric tensor + Tφ)
 * 
 * Expected speedup: 50-100× on expert compute (cuBLAS vs naive loops)
 */

#include "nvshmem_setup.cuh"
#include <cublas_v2.h>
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
// REWRITE R1: Symmetric Tensor for Input Tokens (Paper Layout)
// ============================================================================

// Extended symmetric tensor for token storage
// Layout: [P][R][B][E][C][H] per paper
struct SymmetricInputTensor {
    float* data;                 // Symmetric memory
    volatile int* flags;         // Per-tile flags
    int P;  // World size
    int R;  // Rounds (2: dispatch, combine)
    int B;  // Buffers (2: send, recv)
    int E;  // Local experts
    int C;  // Capacity per expert
    int H;  // Total item size (3 metadata + hidden_dim)
};

// Calculate offset in symmetric input tensor
__device__ __host__ inline int sym_input_offset(
    int p, int r, int b, int e, int c, int h,
    int P, int R, int B, int E, int C, int H
) {
    return ((((((p * R + r) * B + b) * E + e) * C + c) * H + h));
}

// Calculate flag offset
__device__ __host__ inline int sym_input_flag_offset(
    int p, int r, int b, int e, int c,
    int P, int R, int B, int E, int C
) {
    return (((((p * R + r) * B + b) * E + e) * C + c));
}

// ============================================================================
// Routing Table Tφ - Maps (dest_rank, local_expert, token_idx) -> slot
// ============================================================================

struct RoutingTable {
    int* slots;    // [P * E * max_tokens] - stores global token_id for each slot
    int* counts;   // [P * E] - current count per (rank, expert)
    float* weights; // [P * E * max_tokens] - router weights per slot
    int P;         // World size
    int E;         // Experts per rank
    int max_tokens; // Max tokens per expert
};

// Build routing table from router output
__global__ void build_routing_table_kernel(
    int* router_indices,      // [num_tokens, top_k]
    float* router_weights,    // [num_tokens, top_k]
    RoutingTable* phi,
    int num_tokens,
    int top_k,
    int experts_per_rank,
    int token_offset          // This GPU's token offset
) {
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (token_idx < num_tokens) {
        int global_token_id = token_offset + token_idx;
        
        for (int k = 0; k < top_k; k++) {
            int expert_id = router_indices[token_idx * top_k + k];
            float weight = router_weights[token_idx * top_k + k];
            
            int dest_rank = expert_id / experts_per_rank;
            int local_expert = expert_id % experts_per_rank;
            
            // Atomically allocate slot in Tφ
            int slot = atomicAdd(&phi->counts[dest_rank * phi->E + local_expert], 1);
            
            // Check capacity
            if (slot < phi->max_tokens) {
                // Store token mapping: Tφ[dest_rank][local_expert][slot] = global_token_id
                int phi_idx = (dest_rank * phi->E + local_expert) * phi->max_tokens + slot;
                phi->slots[phi_idx] = global_token_id;
                phi->weights[phi_idx] = weight;
            }
        }
    }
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
struct TileTask {
    enum Type {
        TILE_GEMM0,      // Gate projection tile
        TILE_GEMM1,      // Up projection tile  
        TILE_SWIGLU,     // SwiGLU activation tile
        TILE_GEMM2,      // Down projection tile
        TILE_COMBINE,    // Combine tile to output
        TILE_REMOTE      // Send tile to remote GPU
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
            
            // GEMM0 (gate)
            task.type = TileTask::TILE_GEMM0;
            tile_queue->push(task);
            
            // GEMM1 (up)
            task.type = TileTask::TILE_GEMM1;
            tile_queue->push(task);
            
            // SwiGLU
            task.type = TileTask::TILE_SWIGLU;
            tile_queue->push(task);
            
            // GEMM2 (down)
            task.type = TileTask::TILE_GEMM2;
            tile_queue->push(task);
            
            // Combine
            task.type = TileTask::TILE_COMBINE;
            tile_queue->push(task);
        }
    }
}

// ============================================================================
// Communication Helper Kernels
// ============================================================================


// ============================================================================
// STEP 7: Tile Processor Actor (Real FlashMoE Paper - executes tile tasks)
// ============================================================================

__global__ void tile_processor_actor_kernel(
    TileTaskQueue* tile_queue,
    float* recv_buffer,       // [total_recv, item_size]
    float* result_buffer,     // [total_recv, result_size]
    float** expert_w1,
    float** expert_w2,
    float** expert_w3,
    int total_recv,
    int dim,
    int inter_dim,
    int item_size,
    int result_size
) {
    // Each block is a processor
    // Uses shared memory for tile data
    extern __shared__ float tile_workspace[];
    
    // Workspace layout for tile processing
    // tile_input: [TILE_M, dim]
    // tile_gate: [TILE_M, inter_dim]
    // tile_up: [TILE_M, inter_dim]
    // tile_swiglu: [TILE_M, inter_dim]
    // tile_down: [TILE_M, dim]
    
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
        
        // Broadcast got_task
        int got = __shfl_sync(0xFFFFFFFF, got_task ? 1 : 0, 0);
        if (!got) {
            // Check if truly empty
            if (tile_queue->head >= tile_queue->tail) break;
            __nanosleep(100);
            continue;
        }
        
        // Broadcast task to all threads
        task.type = (TileTask::Type)__shfl_sync(0xFFFFFFFF, (int)task.type, 0);
        task.expert_id = __shfl_sync(0xFFFFFFFF, task.expert_id, 0);
        
        // Get expert weights
        float* w1 = expert_w1[task.expert_id];
        float* w2 = expert_w2[task.expert_id];
        float* w3 = expert_w3[task.expert_id];
        
        // Gather tile data from recv_buffer (only for first task type)
        // This finds tokens belonging to this expert and loads tile
        if (task.type == TileTask::TILE_GEMM0) {
            // For simplicity in this step: just load first TILE_M tokens
            // Real implementation would gather based on expert routing
            int tile_tokens = min(TILE_M, total_recv);
            
            for (int t = threadIdx.x; t < tile_tokens; t += blockDim.x) {
                if (t < total_recv) {
                    // Load input data (skip first 3: token_id, expert_id, weight)
                    for (int d = 0; d < dim; d++) {
                        tile_input[t * dim + d] = recv_buffer[t * item_size + 3 + d];
                    }
                }
            }
            __syncthreads();
        }
        
        int tile_m = min(TILE_M, total_recv);
        
        // Execute tile task
        switch (task.type) {
            case TileTask::TILE_GEMM0:
                // Gate: tile_input × W1 → tile_gate
                matmul_device(tile_input, w1, tile_gate, tile_m, inter_dim, dim);
                break;
                
            case TileTask::TILE_GEMM1:
                // Up: tile_input × W3 → tile_up
                matmul_device(tile_input, w3, tile_up, tile_m, inter_dim, dim);
                break;
                
            case TileTask::TILE_SWIGLU:
                // SwiGLU: tile_gate ⊙ tile_up → tile_swiglu
                swiglu_device(tile_gate, tile_up, tile_swiglu, tile_m * inter_dim);
                break;
                
            case TileTask::TILE_GEMM2:
                // Down: tile_swiglu × W2 → tile_down
                matmul_device(tile_swiglu, w2, tile_down, tile_m, dim, inter_dim);
                break;
                
            case TileTask::TILE_COMBINE:
                // Write results back to result_buffer
                for (int t = threadIdx.x; t < tile_m; t += blockDim.x) {
                    if (t < total_recv) {
                        // Copy token_id
                        result_buffer[t * result_size] = recv_buffer[t * item_size];
                        
                        // Copy weighted output
                        float weight = recv_buffer[t * item_size + 2];
                        for (int d = 0; d < dim; d++) {
                            result_buffer[t * result_size + 1 + d] = 
                                tile_down[t * dim + d] * weight;
                        }
                    }
                }
                break;
                
            case TileTask::TILE_REMOTE:
                // For future: send tile via NVSHMEM
                break;
        }
        
        __syncthreads();
    }
}

// ============================================================================
// REWRITE R2: Dispatch Kernel (writes to symmetric tensor, not all-to-all)
// ============================================================================

__global__ void dispatch_to_symmetric_kernel(
    RoutingTable* phi,
    float* input_activations,     // [local_num_tokens, H] - LOCAL shard!
    SymmetricInputTensor* sym_input,
    int num_tokens,
    int experts_per_rank,
    int rank,
    int hidden_dim,                // Actual hidden dimension (not item size)
    int token_offset               // This GPU's token offset for global→local conversion
) {
    // Each thread handles one (dest_rank, local_expert) pair
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = phi->P * phi->E;
    
    if (idx < total_pairs) {
        int dest_rank = idx / phi->E;
        int local_expert = idx % phi->E;
        
        // Get number of tokens for this (rank, expert)
        int token_count = phi->counts[idx];
        
        // Write each token to symmetric tensor
        for (int slot = 0; slot < token_count; slot++) {
            int phi_idx = idx * phi->max_tokens + slot;
            int global_token_id = phi->slots[phi_idx];
            float weight = phi->weights[phi_idx];
            
            // Convert global token ID to local index for accessing input_activations
            int local_token_idx = global_token_id - token_offset;
            
            // CRITICAL: Only dispatch tokens THIS GPU owns
            // Each GPU only has its local shard [0, num_tokens)
            if (local_token_idx < 0 || local_token_idx >= num_tokens) {
                // This token belongs to another GPU - skip it
                // The owning GPU will dispatch it
                continue;
            }
            
            // Calculate base offset for this slot
            // Use SOURCE rank in the layout to prevent collisions between GPUs
            // Writing to: [dest_rank][round=0][buffer=rank][local_expert][slot]
            int data_offset = sym_input_offset(
                dest_rank, 0, rank, local_expert, slot, 0,  // buffer=rank (source)!
                sym_input->P, sym_input->R, sym_input->B,
                sym_input->E, sym_input->C, sym_input->H
            );
            
            // Write token metadata at offset [0, 1, 2]
            int global_expert_id = dest_rank * experts_per_rank + local_expert;
            
            nvshmem_float_p(&sym_input->data[data_offset + 0], 
                           (float)global_token_id, dest_rank);
            nvshmem_float_p(&sym_input->data[data_offset + 1], 
                           (float)global_expert_id, dest_rank);
            nvshmem_float_p(&sym_input->data[data_offset + 2], 
                           weight, dest_rank);
            
            // Copy hidden states starting at offset [3]
            // USE LOCAL INDEX to access input_activations!
            for (int h = 0; h < hidden_dim; h++) {
                nvshmem_float_p(&sym_input->data[data_offset + 3 + h],
                               input_activations[local_token_idx * hidden_dim + h],
                               dest_rank);
            }
            
            // Set flag to signal data is ready
            // Use SOURCE rank in addressing
            int flag_offset = sym_input_flag_offset(
                dest_rank, 0, rank, local_expert, slot,  // buffer=rank (source)!
                sym_input->P, sym_input->R, sym_input->B,
                sym_input->E, sym_input->C
            );
            nvshmem_int_p((int*)&sym_input->flags[flag_offset], 1, dest_rank);
        }
    }
    
    nvshmem_fence();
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

// ============================================================================
// STEP 2: Tφ-Aware GPU Receive Kernel
// ============================================================================

// GPU-side polling receive using Tφ and per-source counts
__global__ void recv_via_phi_kernel(
    float* recv_buffer,           // Output: [total_recv, item_size]
    SymmetricInputTensor* sym_input,
    RoutingTable* phi,            // Routing table for total expected count
    int rank,
    int experts_per_rank,
    int item_size,
    int* expert_offsets,         // Cumulative offsets for each expert
    int world_size,
    int* incoming_per_source_expert  // [world_size * experts_per_rank]: incoming[src][expert]
) {
    // Each block handles one local expert
    int local_expert = blockIdx.x;
    if (local_expert >= experts_per_rank) return;
    
    // Get base offset in recv_buffer for this expert's tokens
    int base_recv_offset = expert_offsets[local_expert];
    
    // CRITICAL: Use shared memory for cumulative offset (one per block!)
    __shared__ int cumulative_offset;
    if (threadIdx.x == 0) cumulative_offset = 0;
    __syncthreads();
    
    // Poll from each source rank in order
    for (int src_rank = 0; src_rank < world_size; src_rank++) {
        if (src_rank == rank) continue;  // Skip self
        
        // Get EXACT count from this source for this expert
        int src_count = incoming_per_source_expert[src_rank * experts_per_rank + local_expert];
        
        // Poll EXACTLY src_count slots from this source
        for (int slot = threadIdx.x; slot < src_count; slot += blockDim.x) {
            // Poll flag: [my_rank][round=0][buffer=src_rank][expert][slot]
            int flag_offset = sym_input_flag_offset(
                rank, 0, src_rank, local_expert, slot,
                sym_input->P, sym_input->R, sym_input->B,
                sym_input->E, sym_input->C
            );
            
            // Busy-wait on flag
            while (atomicAdd((int*)&sym_input->flags[flag_offset], 0) == 0) {
                __nanosleep(100);
            }
            
            // Read data
            int data_offset = sym_input_offset(
                rank, 0, src_rank, local_expert, slot, 0,
                sym_input->P, sym_input->R, sym_input->B,
                sym_input->E, sym_input->C, sym_input->H
            );
            
            // Calculate position using SHARED cumulative_offset
            int my_recv_offset = base_recv_offset + cumulative_offset + slot;
            
            // Copy token data
            for (int i = 0; i < item_size; i++) {
                recv_buffer[my_recv_offset * item_size + i] = sym_input->data[data_offset + i];
            }
            
            // Reset flag
            atomicExch((int*)&sym_input->flags[flag_offset], 0);
        }
        
        // Synchronize before advancing cumulative offset
        __syncthreads();
        if (threadIdx.x == 0) cumulative_offset += src_count;
        __syncthreads();
    }
}

// Old GPU-side polling receive kernel (kept for now)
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

// GPU-side kernel: send results back via NVSHMEM (replaces slow CPU put loop)
__global__ void send_return_results_kernel(
    float* reorganized_result_buffer,  // sorted by dest rank
    int* return_dest_offsets,           // [world_size+1]
    int* return_dest_counts,            // [world_size]
    float* sym_data,
    volatile int* sym_flags,
    int result_size,
    int world_size,
    int my_rank,
    int P, int R, int B, int capacity, int dim
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread handles one result item for remote destinations
    // Find which destination rank this tid maps to
    for (int dst = 0; dst < world_size; dst++) {
        if (dst == my_rank) continue;
        int base = return_dest_offsets[dst];
        int count = return_dest_counts[dst];
        if (tid >= base && tid < base + count) {
            int slot = tid - base;
            int src_offset = tid * result_size;
            
            // Write result data to remote symmetric memory
            int dst_data = sym_offset(my_rank, 1, 0, slot, 0, P, R, B, capacity, dim);
            for (int d = 0; d < result_size; d++) {
                nvshmem_float_p(&sym_data[dst_data + d],
                               reorganized_result_buffer[src_offset + d], dst);
            }
            
            // Set flag to signal data is ready
            int fi = flag_offset(my_rank, 1, 0, slot, P, R, B, capacity);
            nvshmem_fence();  // ensure data visible before flag
            nvshmem_int_p((int*)&sym_flags[fi], 1, dst);
            return;
        }
    }
}

// GPU-side polling for return communication (optimized: direct thread→slot mapping)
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
    
    // Direct mapping: find (src, slot) for this tid
    for (int src = 0; src < world_size; src++) {
        if (src == my_rank) continue;
        int base = recv_offsets[src];
        int count = recv_counts[src];
        if (tid >= base && tid < base + count) {
            int slot = tid - base;
            
            // Poll flag for return communication (round=1, buffer=0)
            int fi = flag_offset(src, 1, 0, slot, P, R, B, capacity);
            while (sym_flags[fi] != 1) {
                __threadfence();
            }
            
            // Copy result data
            int src_off = sym_offset(src, 1, 0, slot, 0, P, R, B, capacity, dim);
            int dst_off = tid * item_size;
            for (int d = 0; d < item_size; d++) {
                recv_buffer[dst_off + d] = sym_data[src_off + d];
            }
            
            // Reset flag
            sym_flags[fi] = 0;
            return;
        }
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
    cublasHandle_t cublas_handle;
    
    DeepseekV3MLP(int dim, int inter_dim, cublasHandle_t handle = NULL) 
        : dim(dim), inter_dim(inter_dim), cublas_handle(handle) {
        CUDA_CHECK(cudaMalloc(&d_w1, inter_dim * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w2, dim * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w3, inter_dim * dim * sizeof(float)));
    }
    
    ~DeepseekV3MLP() {
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_w3);
    }
    
    void set_cublas(cublasHandle_t handle) { cublas_handle = handle; }
    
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
        
        // cuBLAS: gate = input × W1^T,  up = input × W3^T
        cublas_matmul(cublas_handle, d_input, d_w1, d_gate, batch_size, inter_dim, dim);
        cublas_matmul(cublas_handle, d_input, d_w3, d_up, batch_size, inter_dim, dim);
        
        // SwiGLU activation
        int total_elements = batch_size * inter_dim;
        int swiglu_threads = 256;
        int swiglu_blocks = (total_elements + swiglu_threads - 1) / swiglu_threads;
        swiglu_kernel<<<swiglu_blocks, swiglu_threads>>>(d_gate, d_up, d_hidden, 
                                                          total_elements);
        
        // cuBLAS: output = hidden × W2^T
        cublas_matmul(cublas_handle, d_hidden, d_w2, d_output, batch_size, dim, inter_dim);
        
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
    cublasHandle_t cublas_handle;
    
    DeepseekTopKRouter(int dim, int n_experts, int top_k, 
                       int n_group=8, int topk_group=4, bool norm_topk_prob=true,
                       cublasHandle_t handle=NULL) 
        : dim(dim), n_experts(n_experts), top_k(top_k),
          n_group(n_group), topk_group(topk_group), norm_topk_prob(norm_topk_prob),
          cublas_handle(handle) {
        
        CUDA_CHECK(cudaMalloc(&d_weight, n_experts * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_correction_bias, n_experts * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_correction_bias, 0, n_experts * sizeof(float)));
    }
    
    ~DeepseekTopKRouter() {
        cudaFree(d_weight);
        cudaFree(d_correction_bias);
    }
    
    void set_cublas(cublasHandle_t handle) { cublas_handle = handle; }
    
    void load_weights(float* h_weight) {
        CUDA_CHECK(cudaMemcpy(d_weight, h_weight, n_experts * dim * sizeof(float), 
                              cudaMemcpyHostToDevice));
    }
    
    void forward(float* d_input, float* d_weights, int* d_indices, int num_tokens) {
        float* d_scores;
        CUDA_CHECK(cudaMalloc(&d_scores, num_tokens * n_experts * sizeof(float)));
        
        // cuBLAS: scores = input × gate_weight^T
        cublas_matmul(cublas_handle, d_input, d_weight, d_scores, num_tokens, n_experts, dim);
        
        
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
// v5: Token Sorting + cuBLAS Expert Processing
// ============================================================================

// Count tokens per local expert
__global__ void count_tokens_per_expert_kernel(
    float* recv_buffer,
    int* expert_counts,
    int total_recv,
    int item_size,
    int local_start,
    int experts_per_rank
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_recv) {
        int global_expert_id = (int)recv_buffer[idx * item_size + 1];
        int local_expert = global_expert_id - local_start;
        if (local_expert >= 0 && local_expert < experts_per_rank) {
            atomicAdd(&expert_counts[local_expert], 1);
        }
    }
}

// Scatter tokens into per-expert contiguous sorted buffers
__global__ void scatter_tokens_kernel(
    float* recv_buffer,      // [total_recv, item_size]
    float* sorted_input,     // [total_recv, dim]     - hidden states sorted by expert
    float* sorted_meta,      // [total_recv, 3]       - (token_id, expert_id, weight)
    int* expert_offsets,     // [experts_per_rank]    - prefix sum of counts
    int* write_pos,          // [experts_per_rank]    - atomic write positions
    int total_recv,
    int item_size,
    int dim,
    int local_start,
    int experts_per_rank
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_recv) {
        int global_expert_id = (int)recv_buffer[idx * item_size + 1];
        int local_expert = global_expert_id - local_start;
        if (local_expert < 0 || local_expert >= experts_per_rank) return;
        
        int pos = expert_offsets[local_expert] + atomicAdd(&write_pos[local_expert], 1);
        
        // Copy hidden states
        for (int d = 0; d < dim; d++) {
            sorted_input[pos * dim + d] = recv_buffer[idx * item_size + 3 + d];
        }
        // Copy metadata
        sorted_meta[pos * 3 + 0] = recv_buffer[idx * item_size + 0]; // token_id
        sorted_meta[pos * 3 + 1] = recv_buffer[idx * item_size + 1]; // expert_id
        sorted_meta[pos * 3 + 2] = recv_buffer[idx * item_size + 2]; // weight
    }
}

// Apply routing weights and write to result buffer
__global__ void apply_expert_results_kernel(
    float* expert_output,    // [M, dim]
    float* sorted_meta,      // [M, 3] - (token_id, expert_id, weight)
    float* result_buffer,    // [total_recv, result_size]
    int M,
    int dim,
    int result_size,
    int result_offset        // starting index in result_buffer for this expert
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * dim) {
        int token = idx / dim;
        int d = idx % dim;
        int global_idx = result_offset + token;
        float weight = sorted_meta[token * 3 + 2];
        
        if (d == 0) {
            result_buffer[global_idx * result_size + 0] = sorted_meta[token * 3 + 0]; // token_id
        }
        result_buffer[global_idx * result_size + 1 + d] = expert_output[token * dim + d] * weight;
    }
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
    cublasHandle_t cublas_handle;
    
    int dim, inter_dim, n_experts, top_k;
    int rank, world_size;
    
    DeepseekV3MoE(int dim, int inter_dim, int n_experts, int top_k,
                  int rank, int world_size,
                  int n_group=8, int topk_group=4) 
    : dim(dim), inter_dim(inter_dim), n_experts(n_experts), top_k(top_k),
      rank(rank), world_size(world_size) { 
        
        CUBLAS_CHECK(cublasCreate(&cublas_handle));
        
        gate = new DeepseekTopKRouter(dim, n_experts, top_k, n_group, topk_group, true, cublas_handle);
        routed_experts = new DeepseekV3NaiveMoe(dim, inter_dim, n_experts, rank, world_size);
        shared_experts = new DeepseekV3MLP(dim, inter_dim, cublas_handle);
        
        // Set cuBLAS handle on all local experts
        for (int i = 0; i < routed_experts->n_local_experts; i++) {
            routed_experts->experts[i]->set_cublas(cublas_handle);
        }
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
        
        // Build routing table Tφ
        RoutingTable* h_phi = (RoutingTable*)malloc(sizeof(RoutingTable));
        h_phi->P = world_size;
        h_phi->E = experts_per_rank;
        h_phi->max_tokens = (local_num_tokens * top_k) / experts_per_rank + 128;
        
        size_t phi_slots_size = world_size * experts_per_rank * h_phi->max_tokens;
        size_t phi_counts_size = world_size * experts_per_rank;
        
        CUDA_CHECK(cudaMalloc(&h_phi->slots, phi_slots_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&h_phi->counts, phi_counts_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&h_phi->weights, phi_slots_size * sizeof(float)));
        
        CUDA_CHECK(cudaMemset(h_phi->slots, 0, phi_slots_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(h_phi->counts, 0, phi_counts_size * sizeof(int)));
        CUDA_CHECK(cudaMemset(h_phi->weights, 0, phi_slots_size * sizeof(float)));
        
        RoutingTable* d_phi;
        CUDA_CHECK(cudaMalloc(&d_phi, sizeof(RoutingTable)));
        CUDA_CHECK(cudaMemcpy(d_phi, h_phi, sizeof(RoutingTable), cudaMemcpyHostToDevice));
        
        if (rank == 0) {
            printf("  Building routing table Tφ...\n");
            printf("  Tφ size: [%d ranks][%d experts][%d max_tokens]\n",
                   world_size, experts_per_rank, h_phi->max_tokens);
        }
        
        int phi_threads = 256;
        int phi_blocks = (local_num_tokens + phi_threads - 1) / phi_threads;
        build_routing_table_kernel<<<phi_blocks, phi_threads>>>(
            d_router_indices, d_router_weights,
            d_phi,
            local_num_tokens, top_k, experts_per_rank, token_offset
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        if (rank == 0) printf("  ✓ Routing table Tφ built\n");
        
        // Validate Tφ: copy counts back and verify
        int* h_phi_counts = (int*)malloc(phi_counts_size * sizeof(int));
        int* h_phi_slots = (int*)malloc(phi_slots_size * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_phi_counts, h_phi->counts, phi_counts_size * sizeof(int), 
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_phi_slots, h_phi->slots, phi_slots_size * sizeof(int),
                              cudaMemcpyDeviceToHost));
        
        if (rank == 0) {
            printf("  Validating Tφ - tokens per (rank, expert):\n");
            int total_dispatched = 0;
            for (int r = 0; r < world_size; r++) {
                int rank_total = 0;
                for (int e = 0; e < experts_per_rank; e++) {
                    int count = h_phi_counts[r * experts_per_rank + e];
                    rank_total += count;
                }
                if (r < 4 || r == world_size - 1) {
                    printf("    Rank %d: %d tokens total\n", r, rank_total);
                }
                total_dispatched += rank_total;
            }
            printf("  Total tokens in Tφ: %d (expected: %d = %d tokens × %d top_k)\n",
                   total_dispatched, local_num_tokens * top_k, local_num_tokens, top_k);
            
            // Check token ID ranges in Tφ
            printf("\n  Checking token ID ranges in my Tφ:\n");
            printf("    My token range: [%d, %d)\n", token_offset, token_offset + local_num_tokens);
            
            int tokens_in_my_range = 0;
            int tokens_out_of_range = 0;
            for (int r = 0; r < world_size; r++) {
                for (int e = 0; e < experts_per_rank; e++) {
                    int count = h_phi_counts[r * experts_per_rank + e];
                    for (int s = 0; s < count; s++) {
                        int phi_idx = (r * experts_per_rank + e) * h_phi->max_tokens + s;
                        int token_id = h_phi_slots[phi_idx];
                        if (token_id >= token_offset && token_id < token_offset + local_num_tokens) {
                            tokens_in_my_range++;
                        } else {
                            tokens_out_of_range++;
                        }
                    }
                }
            }
            printf("    Tokens in my range [%d, %d): %d\n", token_offset, token_offset + local_num_tokens, tokens_in_my_range);
            printf("    Tokens outside my range: %d ← PROBLEM IF > 0!\n", tokens_out_of_range);
        }
        free(h_phi_counts);
        free(h_phi_slots);
        
        // R1: Allocate symmetric input tensor (paper layout)
        int expert_capacity = (local_num_tokens * top_k) / experts_per_rank + 128;
        int sym_item_size = 3 + dim;  // token_id, expert_id, weight, + hidden_states
        
        SymmetricInputTensor* h_sym_input = (SymmetricInputTensor*)malloc(sizeof(SymmetricInputTensor));
        h_sym_input->P = world_size;
        h_sym_input->R = 2;  // dispatch, combine
        h_sym_input->B = 2;  // send, recv
        h_sym_input->E = experts_per_rank;
        h_sym_input->C = expert_capacity;
        h_sym_input->H = sym_item_size;  // Total item size (metadata + hidden)
        
        size_t sym_input_size = world_size * 2 * 2 * experts_per_rank * expert_capacity * sym_item_size;
        size_t sym_input_flags = world_size * 2 * 2 * experts_per_rank * expert_capacity;
        
        h_sym_input->data = (float*)nvshmem_malloc(sym_input_size * sizeof(float));
        h_sym_input->flags = (int*)nvshmem_malloc(sym_input_flags * sizeof(int));
        
        if (!h_sym_input->data || !h_sym_input->flags) {
            printf("Rank %d: nvshmem_malloc failed for symmetric input tensor\n", rank);
            nvshmem_barrier_all();
            nvshmem_global_exit(1);
            return;
        }
        
        // Initialize
        int init_threads = 256;
        int init_blocks = (max(sym_input_size, sym_input_flags) + init_threads - 1) / init_threads;
        init_symmetric_memory<<<init_blocks, init_threads>>>(
            h_sym_input->data, (int*)h_sym_input->flags,
            sym_input_size, sym_input_flags
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        SymmetricInputTensor* d_sym_input;
        CUDA_CHECK(cudaMalloc(&d_sym_input, sizeof(SymmetricInputTensor)));
        CUDA_CHECK(cudaMemcpy(d_sym_input, h_sym_input, sizeof(SymmetricInputTensor), cudaMemcpyHostToDevice));
        
        if (rank == 0) {
            printf("  Symmetric input tensor [%d][%d][%d][%d][%d][%d] allocated\n",
                   world_size, 2, 2, experts_per_rank, expert_capacity, dim);
            printf("  Memory: %.2f MB\n", sym_input_size * sizeof(float) / 1024.0 / 1024.0);
        }
        
        // R2: Dispatch tokens to symmetric tensor using Tφ
        if (rank == 0) printf("  Dispatching to symmetric tensor using Tφ...\n");
        
        int dispatch_threads = 256;
        int total_pairs = world_size * experts_per_rank;
        int dispatch_blocks = (total_pairs + dispatch_threads - 1) / dispatch_threads;
        
        dispatch_to_symmetric_kernel<<<dispatch_blocks, dispatch_threads>>>(
            d_phi,
            d_local_input,
            d_sym_input,
            local_num_tokens, experts_per_rank, rank, dim, token_offset
        );
        
        nvshmem_barrier_all();  // Wait for all writes to complete
        
        if (rank == 0) printf("  ✓ Symmetric dispatch complete\n");
        
        // STEP 2: Exchange Tφ counts FIRST to know what to receive
        if (rank == 0) printf("  Exchanging Tφ counts...\n");
        
        int* d_all_phi_counts = (int*)nvshmem_malloc(world_size * world_size * experts_per_rank * sizeof(int));
        if (!d_all_phi_counts) {
            printf("Rank %d: nvshmem_malloc failed for d_all_phi_counts\n", rank);
            nvshmem_barrier_all();
            nvshmem_global_exit(1);
            return;
        }
        
        nvshmem_int_fcollect(NVSHMEM_TEAM_WORLD, d_all_phi_counts, h_phi->counts,
                            world_size * experts_per_rank);
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Extract: how many tokens am I receiving from each source for each expert?
        int* h_all_phi = (int*)malloc(world_size * world_size * experts_per_rank * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_all_phi, d_all_phi_counts,
                              world_size * world_size * experts_per_rank * sizeof(int),
                              cudaMemcpyDeviceToHost));
        
        if (rank == 0) {
            printf("\n  fcollect result validation:\n");
            for (int src = 0; src < world_size; src++) {
                int src_total = 0;
                for (int dest = 0; dest < world_size; dest++) {
                    int dest_total = 0;
                    for (int e = 0; e < experts_per_rank; e++) {
                        int idx = src * (world_size * experts_per_rank) + dest * experts_per_rank + e;
                        dest_total += h_all_phi[idx];
                    }
                    src_total += dest_total;
                }
                printf("    GPU %d total sends: %d\n", src, src_total);
            }
        }
        
        // Build incoming[src][expert] matrix
        int* h_incoming_per_source_expert = (int*)malloc(world_size * experts_per_rank * sizeof(int));
        int total_recv_phi = 0;
        
        for (int src = 0; src < world_size; src++) {
            for (int e = 0; e < experts_per_rank; e++) {
                // h_all_phi layout: [src_rank * (P * E) + dest_rank * E + expert]
                int idx = src * (world_size * experts_per_rank) + rank * experts_per_rank + e;
                int count = h_all_phi[idx];
                h_incoming_per_source_expert[src * experts_per_rank + e] = count;
                
                // Only count remote sources (local handled separately)
                if (src != rank) {
                    total_recv_phi += count;
                }
            }
        }
        
        if (rank == 0) {
            printf("  Incoming Tφ counts (per source):\n");
            for (int src = 0; src < world_size; src++) {
                int total = 0;
                for (int e = 0; e < experts_per_rank; e++) {
                    total += h_incoming_per_source_expert[src * experts_per_rank + e];
                }
                printf("    From rank %d: %d tokens%s\n", src, total, 
                       (src == rank) ? " (local, handled separately)" : "");
            }
            printf("  Total expected to receive (remote only): %d tokens\n", total_recv_phi);
        }
        
        // Copy to device
        int* d_incoming_per_source_expert;
        CUDA_CHECK(cudaMalloc(&d_incoming_per_source_expert, world_size * experts_per_rank * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_incoming_per_source_expert, h_incoming_per_source_expert,
                              world_size * experts_per_rank * sizeof(int),
                              cudaMemcpyHostToDevice));
        
        // Now allocate receive buffer and launch kernel
        float* d_recv_buffer_phi;
        int phi_item_size = 3 + dim;
        CUDA_CHECK(cudaMalloc(&d_recv_buffer_phi, total_recv_phi * phi_item_size * sizeof(float)));
        
        // Compute expert offsets
        int* h_expert_offsets = (int*)malloc((experts_per_rank + 1) * sizeof(int));
        h_expert_offsets[0] = 0;
        for (int e = 0; e < experts_per_rank; e++) {
            int expert_total = 0;
            for (int src = 0; src < world_size; src++) {
                if (src != rank) {  // Only count remote sources!
                    expert_total += h_incoming_per_source_expert[src * experts_per_rank + e];
                }
            }
            h_expert_offsets[e + 1] = h_expert_offsets[e] + expert_total;
        }
        
        int* d_expert_offsets;
        CUDA_CHECK(cudaMalloc(&d_expert_offsets, (experts_per_rank + 1) * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_expert_offsets, h_expert_offsets,
                              (experts_per_rank + 1) * sizeof(int), cudaMemcpyHostToDevice));
        
        // Launch receive kernel with per-source counts
        if (rank == 0) printf("  Receiving tokens via Tφ-aware polling...\n");
        
        int phi_recv_threads = 256;
        recv_via_phi_kernel<<<experts_per_rank, phi_recv_threads>>>(
            d_recv_buffer_phi,
            d_sym_input,
            d_phi,
            rank,
            experts_per_rank,
            phi_item_size,
            d_expert_offsets,
            world_size,
            d_incoming_per_source_expert
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        if (rank == 0) printf("  ✓ Tφ-aware receive complete (remote: %d tokens)\n", total_recv_phi);
        
        // Handle LOCAL tokens (self-sends) separately
        int local_count_total = 0;
        for (int e = 0; e < experts_per_rank; e++) {
            local_count_total += h_incoming_per_source_expert[rank * experts_per_rank + e];
        }
        
        if (local_count_total > 0) {
            if (rank == 0) printf("  Processing %d local tokens...\n", local_count_total);
            
            float* d_local_tokens;
            CUDA_CHECK(cudaMalloc(&d_local_tokens, local_count_total * phi_item_size * sizeof(float)));
            
            // Copy local tokens from symmetric tensor [rank][0][rank][e][slot]
            int local_idx = 0;
            for (int e = 0; e < experts_per_rank; e++) {
                int src_count = h_incoming_per_source_expert[rank * experts_per_rank + e];
                
                for (int slot = 0; slot < src_count; slot++) {
                    int data_offset = sym_input_offset(
                        rank, 0, rank, e, slot, 0,
                        h_sym_input->P, h_sym_input->R, h_sym_input->B,
                        h_sym_input->E, h_sym_input->C, h_sym_input->H
                    );
                    
                    CUDA_CHECK(cudaMemcpy(&d_local_tokens[local_idx * phi_item_size],
                                          &h_sym_input->data[data_offset],
                                          phi_item_size * sizeof(float),
                                          cudaMemcpyDeviceToDevice));
                    local_idx++;
                }
            }
            
            // Merge remote and local tokens
            float* d_combined_buffer;
            int total_combined = total_recv_phi + local_count_total;
            CUDA_CHECK(cudaMalloc(&d_combined_buffer, total_combined * phi_item_size * sizeof(float)));
            
            if (total_recv_phi > 0) {
                CUDA_CHECK(cudaMemcpy(d_combined_buffer, 
                                      d_recv_buffer_phi, 
                                      total_recv_phi * phi_item_size * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
            }
            
            CUDA_CHECK(cudaMemcpy(d_combined_buffer + total_recv_phi * phi_item_size,
                                  d_local_tokens,
                                  local_count_total * phi_item_size * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            
            cudaFree(d_recv_buffer_phi);
            cudaFree(d_local_tokens);
            d_recv_buffer_phi = d_combined_buffer;
            total_recv_phi = total_combined;
            
            if (rank == 0) printf("  ✓ Local tokens merged (total: %d)\n", total_recv_phi);
        }
        
        cudaFree(d_expert_offsets);
        cudaFree(d_incoming_per_source_expert);
        free(h_expert_offsets);
        free(h_incoming_per_source_expert);
        free(h_all_phi);
        nvshmem_free(d_all_phi_counts);
        
        if (rank == 0) printf("  ✓ All tokens ready for expert processing\n");
        
        // Validate received data
        if (rank == 0 && total_recv_phi > 0) {
            printf("\n  Validating received tokens:\n");
            float* h_recv_check = (float*)malloc(min(10, total_recv_phi) * phi_item_size * sizeof(float));
            CUDA_CHECK(cudaMemcpy(h_recv_check, d_recv_buffer_phi, 
                                  min(10, total_recv_phi) * phi_item_size * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            
            for (int i = 0; i < min(5, total_recv_phi); i++) {
                int token_id = (int)h_recv_check[i * phi_item_size];
                int expert_id = (int)h_recv_check[i * phi_item_size + 1];
                float weight = h_recv_check[i * phi_item_size + 2];
                printf("    [%d] token=%d, expert=%d, weight=%.6f\n", 
                       i, token_id, expert_id, weight);
            }
            free(h_recv_check);
        }
        
        // Validate: check first few received tokens
        if (rank == 0 && total_recv_phi > 0) {
            float* h_recv_check = (float*)malloc(min(5, total_recv_phi) * phi_item_size * sizeof(float));
            CUDA_CHECK(cudaMemcpy(h_recv_check, d_recv_buffer_phi, 
                                  min(5, total_recv_phi) * phi_item_size * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            
            printf("  First received tokens (via symmetric path):\n");
            for (int i = 0; i < min(3, total_recv_phi); i++) {
                int token_id = (int)h_recv_check[i * phi_item_size];
                int expert_id = (int)h_recv_check[i * phi_item_size + 1];
                float weight = h_recv_check[i * phi_item_size + 2];
                printf("    [%d] token=%d, expert=%d, weight=%.4f\n", 
                       i, token_id, expert_id, weight);
            }
            free(h_recv_check);
        }
        
        // STEP 3: Use symmetric buffer for expert processing
        if (rank == 0) printf("\n✓ Symmetric path complete - using for expert processing\n");
        
        // Use symmetric buffer directly (skip old all-to-all)
        int total_recv = total_recv_phi;
        float* d_recv_buffer = d_recv_buffer_phi;
        
        if (rank == 0) {
            printf("Using symmetric path data: %d tokens received\n", total_recv);
        }
        
        // Get host copy of sym_tensor for return communication
        SymmetricTensor h_sym_tensor_local;
        CUDA_CHECK(cudaMemcpy(&h_sym_tensor_local, d_sym_tensor, sizeof(SymmetricTensor), 
                            cudaMemcpyDeviceToHost));
        
        cudaEvent_t ev_router_end, ev_comm_start, ev_comm_end, ev_compute_end, ev_return_end;
        CUDA_CHECK(cudaEventCreate(&ev_router_end));
        CUDA_CHECK(cudaEventCreate(&ev_comm_start));
        CUDA_CHECK(cudaEventCreate(&ev_comm_end));
        CUDA_CHECK(cudaEventCreate(&ev_compute_end));
        CUDA_CHECK(cudaEventCreate(&ev_return_end));
        CUDA_CHECK(cudaEventRecord(ev_router_end, stream));
        CUDA_CHECK(cudaEventRecord(ev_comm_start, stream));
        CUDA_CHECK(cudaEventRecord(ev_comm_end, stream));
        
        // Step 7: cuBLAS-based expert processing (v5)
        float* d_result_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_buffer, total_recv * result_size * sizeof(float)));

        int local_start = rank * experts_per_rank;

        // --- 7a: Sort tokens by expert ---
        int* d_expert_counts_v5;
        int* d_expert_offsets_v5;
        CUDA_CHECK(cudaMalloc(&d_expert_counts_v5, experts_per_rank * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_expert_offsets_v5, experts_per_rank * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_expert_counts_v5, 0, experts_per_rank * sizeof(int)));
        
        int sort_threads = 256;
        int sort_blocks = (total_recv + sort_threads - 1) / sort_threads;
        
        count_tokens_per_expert_kernel<<<sort_blocks, sort_threads>>>(
            d_recv_buffer, d_expert_counts_v5, total_recv, item_size,
            local_start, experts_per_rank
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Compute prefix sum (expert offsets) on host
        int* h_expert_counts_v5 = (int*)malloc(experts_per_rank * sizeof(int));
        int* h_expert_offsets_v5 = (int*)malloc(experts_per_rank * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_expert_counts_v5, d_expert_counts_v5,
                              experts_per_rank * sizeof(int), cudaMemcpyDeviceToHost));
        
        h_expert_offsets_v5[0] = 0;
        for (int e = 1; e < experts_per_rank; e++) {
            h_expert_offsets_v5[e] = h_expert_offsets_v5[e-1] + h_expert_counts_v5[e-1];
        }
        CUDA_CHECK(cudaMemcpy(d_expert_offsets_v5, h_expert_offsets_v5,
                              experts_per_rank * sizeof(int), cudaMemcpyHostToDevice));
        
        // Scatter tokens into sorted buffers
        float* d_sorted_input;   // [total_recv, dim]
        float* d_sorted_meta;    // [total_recv, 3]
        int* d_write_pos_v5;
        CUDA_CHECK(cudaMalloc(&d_sorted_input, total_recv * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sorted_meta, total_recv * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_write_pos_v5, experts_per_rank * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_write_pos_v5, 0, experts_per_rank * sizeof(int)));
        
        scatter_tokens_kernel<<<sort_blocks, sort_threads>>>(
            d_recv_buffer, d_sorted_input, d_sorted_meta,
            d_expert_offsets_v5, d_write_pos_v5,
            total_recv, item_size, dim, local_start, experts_per_rank
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_write_pos_v5);
        
        if (rank == 0) {
            printf("\n  cuBLAS expert processing (%d experts):\n", experts_per_rank);
            for (int e = 0; e < min(4, experts_per_rank); e++) {
                printf("    Expert %d: %d tokens\n", e + local_start, h_expert_counts_v5[e]);
            }
            if (experts_per_rank > 4) printf("    ...\n");
        }
        
        // --- 7b: Allocate workspace for cuBLAS MLP ---
        int max_tokens_per_expert = 0;
        for (int e = 0; e < experts_per_rank; e++) {
            if (h_expert_counts_v5[e] > max_tokens_per_expert)
                max_tokens_per_expert = h_expert_counts_v5[e];
        }
        
        float *d_gate_buf, *d_up_buf, *d_hidden_buf, *d_expert_out;
        CUDA_CHECK(cudaMalloc(&d_gate_buf, max_tokens_per_expert * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_up_buf, max_tokens_per_expert * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hidden_buf, max_tokens_per_expert * inter_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_expert_out, max_tokens_per_expert * dim * sizeof(float)));
        
        if (rank == 0) {
            printf("  Workspace: %.2f MB (max %d tokens/expert)\n",
                   (max_tokens_per_expert * (2.0 * inter_dim + dim) * sizeof(float)) / (1024.0 * 1024.0),
                   max_tokens_per_expert);
        }
        
        // --- 7c: Per-expert cuBLAS MLP loop ---
        for (int e = 0; e < experts_per_rank; e++) {
            int M = h_expert_counts_v5[e];
            if (M == 0) continue;
            
            float* inp = d_sorted_input + h_expert_offsets_v5[e] * dim;
            float* w1 = routed_experts->experts[e]->d_w1;  // [inter_dim, dim]
            float* w2 = routed_experts->experts[e]->d_w2;  // [dim, inter_dim]
            float* w3 = routed_experts->experts[e]->d_w3;  // [inter_dim, dim]
            
            // Gate: gate[M, inter_dim] = inp[M, dim] × W1[inter_dim, dim]^T
            cublas_matmul(cublas_handle, inp, w1, d_gate_buf, M, inter_dim, dim);
            
            // Up: up[M, inter_dim] = inp[M, dim] × W3[inter_dim, dim]^T
            cublas_matmul(cublas_handle, inp, w3, d_up_buf, M, inter_dim, dim);
            
            // SwiGLU: hidden = silu(gate) * up
            int swiglu_n = M * inter_dim;
            int swiglu_blocks = (swiglu_n + 255) / 256;
            swiglu_kernel<<<swiglu_blocks, 256>>>(d_gate_buf, d_up_buf, d_hidden_buf, swiglu_n);
            
            // Down: out[M, dim] = hidden[M, inter_dim] × W2[dim, inter_dim]^T
            cublas_matmul(cublas_handle, d_hidden_buf, w2, d_expert_out, M, dim, inter_dim);
            
            // Apply routing weights and write to result buffer
            int apply_n = M * dim;
            int apply_blocks = (apply_n + 255) / 256;
            apply_expert_results_kernel<<<apply_blocks, 256>>>(
                d_expert_out,
                d_sorted_meta + h_expert_offsets_v5[e] * 3,
                d_result_buffer,
                M, dim, result_size,
                h_expert_offsets_v5[e]  // result_offset
            );
        }
        
        CUDA_CHECK(cudaEventRecord(ev_compute_end, stream));
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Cleanup cuBLAS workspace
        cudaFree(d_gate_buf);
        cudaFree(d_up_buf);
        cudaFree(d_hidden_buf);
        cudaFree(d_expert_out);
        cudaFree(d_sorted_input);
        cudaFree(d_sorted_meta);
        cudaFree(d_expert_counts_v5);
        cudaFree(d_expert_offsets_v5);
        free(h_expert_counts_v5);
        free(h_expert_offsets_v5);
        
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
        
        // Return communication — all GPU-side (v5 optimized)
        float* d_result_recv_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_recv_buffer, total_expected * result_size * sizeof(float)));
        
        // Allocate and copy expected receive counts/offsets to device
        int* d_expected_recv_counts;
        int* d_expected_recv_offsets;
        CUDA_CHECK(cudaMalloc(&d_expected_recv_counts, world_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_expected_recv_offsets, world_size * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_expected_recv_counts, h_expected_recv_counts,
                              world_size * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expected_recv_offsets, h_expected_recv_offsets,
                              world_size * sizeof(int), cudaMemcpyHostToDevice));
        
        // Launch GPU kernel to send results via NVSHMEM (replaces CPU put loop)
        if (total_recv > 0) {
            int send_threads = 256;
            int send_blocks = (total_recv + send_threads - 1) / send_threads;
            send_return_results_kernel<<<send_blocks, send_threads>>>(
                d_reorganized_result_buffer,
                d_return_dest_offsets, d_return_dest_counts,
                h_sym_tensor_local.data, h_sym_tensor_local.flags,
                result_size, world_size, rank,
                h_sym_tensor_local.P, h_sym_tensor_local.R,
                h_sym_tensor_local.B, h_sym_tensor_local.capacity,
                h_sym_tensor_local.dim
            );
        }
        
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
        
        // Handle local tokens (same rank results) — single bulk copy
        if (h_return_dest_counts[rank] > 0) {
            int src_base = h_return_dest_offsets[rank];
            int dst_base = h_expected_recv_offsets[rank];
            CUDA_CHECK(cudaMemcpy(&d_result_recv_buffer[dst_base * result_size],
                                  &d_reorganized_result_buffer[src_base * result_size],
                                  h_return_dest_counts[rank] * result_size * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        }
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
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
        free(h_return_dest_counts);
        free(h_return_dest_offsets);
        free(h_expected_recv_counts);
        free(h_expected_recv_offsets);
        free(h_all_return_counts);
        cudaFree(d_return_dest_counts_device);
        nvshmem_free(d_all_return_counts);
        cudaFree(d_local_input);
        cudaFree(d_local_output);
        cudaFree(d_router_weights);
        cudaFree(d_router_indices);
        nvshmem_free(h_sym_input->data);
        nvshmem_free((void*)h_sym_input->flags);
        cudaFree(d_sym_input);
        free(h_sym_input);
        cudaFree(d_recv_buffer);  // This is d_recv_buffer_phi
        cudaFree(d_result_buffer);
        cudaFree(d_result_recv_buffer);
        
        // Cleanup routing table Tφ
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
