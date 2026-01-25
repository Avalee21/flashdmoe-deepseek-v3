/*
 * FlashDMoE Implementation - Step 4: Persistent Kernel (Hybrid Approach)
 * 
 * This version implements a hybrid actor model:
 * - Tasks are PRE-GENERATED on CPU (all GEMM tasks created upfront)
 * - Scheduler actor (1 warp): Populates ready queue, signals processors
 * - Processor actors (32 blocks): Execute GEMM tasks from ready queue
 * - NO subscribers yet: Polling handled by Step 3's recv_via_phi_kernel
 * 
 * Following paper's Algorithms 2 and 3 (Scheduler + Processor)
 * Next step: Add Algorithm 4 (Subscriber) for full async polling
 * 
 * Key features:
 * - Single persistent kernel (scheduler + processors)
 * - Task-based execution (GEMM_GATE, GEMM_UP, GEMM_DOWN)
 * - Async coordination via doorbell + ready queue
 * - No CPU barriers in compute loop
 */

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

// ============================================================================
// STEP 4: GEMM Task Queue for Persistent Kernel (Paper Section 3.1, Appendix F)
// ============================================================================

enum GEMMType {
    GEMM_GATE = 0,
    GEMM_UP = 1,
    GEMM_DOWN = 2
};

struct GEMMTask {
    GEMMType type;
    int expert_id;
    int src_rank;
    int slot;  // Slot in symmetric tensor
    int recv_idx;  // Index in result buffer
};

#define MAX_GEMM_TASKS 524288  // 512K tasks (enough for ~170K tokens × 3 ops)

struct GEMMTaskQueue {
    GEMMTask tasks[MAX_GEMM_TASKS];
    volatile int head;
    volatile int tail;
    volatile int complete_count;
    
    __device__ bool push(const GEMMTask& t) {
        int pos = atomicAdd((int*)&tail, 1);
        if (pos >= MAX_GEMM_TASKS) return false;
        tasks[pos] = t;
        return true;
    }
    
    __device__ bool pop(GEMMTask& t) {
        int pos = atomicAdd((int*)&head, 1);
        if (pos >= tail) {
            atomicSub((int*)&head, 1);
            return false;
        }
        t = tasks[pos];
        return true;
    }
};

// Ready queue for scheduler
#define MAX_READY 524288  // Match MAX_GEMM_TASKS

struct ReadyQueue {
    volatile int indices[MAX_READY];
    volatile int head;
    volatile int tail;
};

// ============================================================================
// Old Task Structures (for compatibility with unused validation kernels)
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
    volatile int status;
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
// STEP 4: Actor Implementations (FlashDMoE Paper Appendix F)
// ============================================================================

// Subscriber Actor - Algorithm 4 (polls flags, decodes to tasks)
__device__ void subscriber_actor(
    SymmetricInputTensor* sym_input,
    GEMMTaskQueue* task_queue,
    int* incoming_counts,
    int warp_id,
    int rank,
    int world_size,
    int experts_per_rank,
    int* expert_recv_offsets,
    volatile int* done_flag
) {
    int lane = threadIdx.x % 32;
    int experts_per_warp = (experts_per_rank + 2) / 3;
    int expert_start = warp_id * experts_per_warp;
    int expert_end = min(expert_start + experts_per_warp, experts_per_rank);
    
    for (int e = expert_start; e < expert_end; e++) {
        int base_recv_idx = expert_recv_offsets[e];
        int cumulative = 0;
        
        for (int src = 0; src < world_size; src++) {
            if (src == rank) continue;
            
            int count = incoming_counts[src * experts_per_rank + e];
            
            for (int slot = lane; slot < count; slot += 32) {
                int flag_off = sym_input_flag_offset(
                    rank, 0, src, e, slot,
                    sym_input->P, sym_input->R, sym_input->B,
                    sym_input->E, sym_input->C
                );
                
                while (atomicAdd((int*)&sym_input->flags[flag_off], 0) == 0) {
                    __nanosleep(100);
                }
                
                if (lane == 0) {
                    GEMMTask t;
                    t.expert_id = e;
                    t.src_rank = src;
                    t.slot = slot;
                    t.recv_idx = base_recv_idx + cumulative + slot;
                    
                    t.type = GEMM_GATE;
                    task_queue->push(t);
                    t.type = GEMM_UP;
                    task_queue->push(t);
                    t.type = GEMM_DOWN;
                    task_queue->push(t);
                }
                __syncwarp();
            }
            cumulative += count;
        }
    }
    
    if (lane == 0) atomicAdd((int*)done_flag, 1);
}

// Scheduler Actor - Algorithm 3 (manages ready queue)
__device__ void scheduler_actor(
    GEMMTaskQueue* task_queue,
    ReadyQueue* ready_queue,
    volatile int* doorbell,
    volatile int* sub_done,
    int num_subs
) {
    int lane = threadIdx.x % 32;
    
    while (true) {
        int tail = task_queue->tail;
        int head = task_queue->head;
        
        if (tail > head) {
            for (int i = head + lane; i < tail; i += 32) {
                int pos = atomicAdd((int*)&ready_queue->tail, 1);
                if (pos < MAX_READY) {
                    ready_queue->indices[pos] = i;
                }
            }
            
            if (lane == 0) {
                atomicAdd((int*)doorbell, tail - head);
            }
            __syncwarp();
        }
        
        if (*sub_done >= num_subs && head >= tail) {
            if (lane == 0) *doorbell = -1;
            break;
        }
        
        __nanosleep(100);
    }
}

// Processor Actor - Algorithm 2 (executes GEMMs)
__device__ void processor_actor(
    GEMMTaskQueue* task_queue,
    ReadyQueue* ready_queue,
    volatile int* doorbell,
    float* recv_buffer,  // Read input from here (merged remote+local tokens)
    float** w1_arr,
    float** w2_arr,
    float** w3_arr,
    float* result_buf,
    int rank,
    int dim,
    int inter_dim,
    int item_size,
    int result_sz
) {
    extern __shared__ float smem[];
    float* inp = smem;
    float* gate_out = inp + dim;
    float* up_out = gate_out + inter_dim;
    float* hid = up_out + inter_dim;
    float* out = hid + inter_dim;
    
    while (true) {
        int sig = 0;
        if (threadIdx.x == 0) {
            while ((sig = atomicAdd((int*)doorbell, 0)) == 0) {
                __nanosleep(100);
            }
        }
        sig = __shfl_sync(0xFFFFFFFF, sig, 0);
        
        if (sig == -1) break;
        
        int tidx = -1;
        if (threadIdx.x == 0) {
            int rpos = atomicSub((int*)&ready_queue->tail, 1) - 1;
            if (rpos >= 0) {
                tidx = ready_queue->indices[rpos];
                atomicSub((int*)doorbell, 1);
            }
        }
        tidx = __shfl_sync(0xFFFFFFFF, tidx, 0);
        
        if (tidx < 0) continue;
        
        GEMMTask t = task_queue->tasks[tidx];
        
        // Read from recv_buffer at position recv_idx
        // Format: [token_id, expert_id, weight, hidden_states...]
        int buf_offset = t.recv_idx * item_size;
        
        // Load input (skip metadata at [0,1,2])
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            inp[d] = recv_buffer[buf_offset + 3 + d];
        }
        __syncthreads();
        
        if (t.type == GEMM_GATE) {
            matmul_device(inp, w1_arr[t.expert_id], gate_out, 1, inter_dim, dim);
        } else if (t.type == GEMM_UP) {
            matmul_device(inp, w3_arr[t.expert_id], up_out, 1, inter_dim, dim);
            __syncthreads();
            swiglu_device(gate_out, up_out, hid, inter_dim);
        } else if (t.type == GEMM_DOWN) {
            matmul_device(hid, w2_arr[t.expert_id], out, 1, dim, inter_dim);
            __syncthreads();
            
            // Get metadata from recv_buffer
            float tok_id = recv_buffer[buf_offset];
            float wt = recv_buffer[buf_offset + 2];
            
            if (threadIdx.x == 0) {
                result_buf[t.recv_idx * result_sz] = tok_id;
            }
            
            for (int d = threadIdx.x; d < dim; d += blockDim.x) {
                result_buf[t.recv_idx * result_sz + 1 + d] = out[d] * wt;
            }
        }
        
        __syncthreads();
    }
}

// Persistent kernel orchestrating scheduler + processors
// (Subscribers removed - tasks pre-generated on CPU for this step)
__global__ void flashdmoe_persistent_kernel(
    float* recv_buffer,  // Input: merged remote+local tokens
    GEMMTaskQueue* task_queue,
    ReadyQueue* ready_queue,
    float** w1_arr,
    float** w2_arr,
    float** w3_arr,
    float* result_buf,
    volatile int* doorbell,
    volatile int* all_done,
    int rank,
    int dim,
    int inter_dim,
    int item_size,
    int result_sz
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *doorbell = 0;
    }
    __syncthreads();
    
    int warp_id = threadIdx.x / 32;
    
    if (blockIdx.x == 0 && warp_id == 0 && threadIdx.x < 32) {
        // Scheduler warp
        int lane = threadIdx.x;
        
        if (lane == 0) *all_done = 1;
        
        while (true) {
            int tail = task_queue->tail;
            int head = task_queue->head;
            
            if (tail > head) {
                for (int i = head + lane; i < tail; i += 32) {
                    int pos = atomicAdd((int*)&ready_queue->tail, 1);
                    if (pos < MAX_READY) {
                        ready_queue->indices[pos] = i;
                    }
                }
                
                if (lane == 0) {
                    atomicAdd((int*)doorbell, tail - head);
                }
                __syncwarp();
            }
            
            if (*all_done == 1 && head >= tail) {
                if (lane == 0) *doorbell = -1;
                break;
            }
            
            __nanosleep(100);
        }
    } else if (blockIdx.x > 0) {
        // Processor blocks
        processor_actor(task_queue, ready_queue, doorbell,
                       recv_buffer, w1_arr, w2_arr, w3_arr,
                       result_buf, rank, dim, inter_dim, item_size, result_sz);
    }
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
        
        // Keep these for task generation
        // free(h_expert_offsets);
        // free(h_incoming_per_source_expert);
        free(h_all_phi);
        nvshmem_free(d_all_phi_counts);
        
        if (rank == 0) printf("  ✓ All tokens ready for expert processing\n");
        
        // STEP 4A: Pre-generate GEMM tasks (hybrid approach)
        // Generate all tasks upfront, then use processor/scheduler to execute
        // (Full subscriber polling will be added later)
        
        if (rank == 0) printf("\n  Pre-generating GEMM tasks...\n");
        
        GEMMTaskQueue* h_task_queue = (GEMMTaskQueue*)malloc(sizeof(GEMMTaskQueue));
        h_task_queue->head = 0;
        h_task_queue->tail = 0;
        h_task_queue->complete_count = 0;
        
        // Generate tasks for all received tokens
        int task_idx = 0;
        for (int e = 0; e < experts_per_rank; e++) {
            int expert_total = 0;
            for (int src = 0; src < world_size; src++) {
                expert_total += h_incoming_per_source_expert[src * experts_per_rank + e];
            }
            
            int base_recv_idx = h_expert_offsets[e];
            int cumulative = 0;
            
            // Generate tasks for each source
            for (int src = 0; src < world_size; src++) {
                int count = h_incoming_per_source_expert[src * experts_per_rank + e];
                
                for (int slot = 0; slot < count; slot++) {
                    // Bounds check
                    if (task_idx + 3 > MAX_GEMM_TASKS) {
                        if (rank == 0 && task_idx == MAX_GEMM_TASKS - 2) {
                            printf("ERROR: Task queue overflow! Needed ~%d tasks but max is %d\n",
                                   total_recv_phi * 3, MAX_GEMM_TASKS);
                        }
                        break;
                    }
                    
                    // Create 3 tasks per token
                    GEMMTask t;
                    t.expert_id = e;
                    t.src_rank = src;
                    t.slot = slot;
                    t.recv_idx = base_recv_idx + cumulative + slot;
                    
                    t.type = GEMM_GATE;
                    h_task_queue->tasks[task_idx++] = t;
                    
                    t.type = GEMM_UP;
                    h_task_queue->tasks[task_idx++] = t;
                    
                    t.type = GEMM_DOWN;
                    h_task_queue->tasks[task_idx++] = t;
                }
                cumulative += count;
            }
        }
        
        h_task_queue->tail = task_idx;
        
        if (rank == 0) {
            printf("  Generated %d GEMM tasks (%d tokens × 3 ops)\n", 
                   task_idx, total_recv_phi);
        }
        
        GEMMTaskQueue* d_task_queue;
        CUDA_CHECK(cudaMalloc(&d_task_queue, sizeof(GEMMTaskQueue)));
        CUDA_CHECK(cudaMemcpy(d_task_queue, h_task_queue, sizeof(GEMMTaskQueue), cudaMemcpyHostToDevice));
        free(h_task_queue);
        
        // Now safe to free these
        free(h_expert_offsets);
        free(h_incoming_per_source_expert);
        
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

        // STEP 4A: Launch persistent kernel (hybrid approach)
        // Tasks pre-generated, scheduler + processors execute them
        
        if (rank == 0) {
            printf("\n✓ Launching PERSISTENT KERNEL (hybrid: scheduler + processors)\n");
            printf("  Tasks: %d pre-generated\n", task_idx);
            printf("  Block 0: Scheduler (1 warp)\n");
            printf("  Blocks 1-32: Processors (GEMM execution)\n");
            printf("  Next step: Add subscriber actor for full async polling\n");
        }
        
        // Allocate task queues
        ReadyQueue* d_ready_queue;
        CUDA_CHECK(cudaMalloc(&d_ready_queue, sizeof(ReadyQueue)));
        CUDA_CHECK(cudaMemset(d_ready_queue, 0, sizeof(ReadyQueue)));
        
        // d_task_queue already allocated and populated above - don't memset it!
        
        // Allocate coordination variables
        volatile int* d_doorbell;
        volatile int* d_sub_done;
        CUDA_CHECK(cudaMalloc((void**)&d_doorbell, sizeof(int)));
        CUDA_CHECK(cudaMalloc((void**)&d_sub_done, sizeof(int)));
        CUDA_CHECK(cudaMemset((void*)d_doorbell, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset((void*)d_sub_done, 0, sizeof(int)));
        
        // Result buffer
        float* d_result_buffer;
        CUDA_CHECK(cudaMalloc(&d_result_buffer, total_recv * result_size * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_result_buffer, 0, total_recv * result_size * sizeof(float)));
        
        // Launch persistent kernel (scheduler + processors only)
        int num_processors = 32;
        int total_blocks = 1 + num_processors;
        int threads_per_block = 256;
        size_t shared_mem = (dim + 4 * inter_dim) * sizeof(float);
        
        flashdmoe_persistent_kernel<<<total_blocks, threads_per_block, shared_mem>>>(
            d_recv_buffer,  // Merged remote+local tokens
            d_task_queue,
            d_ready_queue,
            d_w1_ptrs,
            d_w2_ptrs,
            d_w3_ptrs,
            d_result_buffer,
            d_doorbell,
            d_sub_done,  // all_done flag
            rank,
            dim,
            inter_dim,
            item_size,
            result_size
        );
        
        CUDA_CHECK(cudaEventRecord(ev_compute_end, stream));
        CUDA_CHECK(cudaDeviceSynchronize());
        
        CUDA_CHECK(cudaFree(d_task_queue));
        CUDA_CHECK(cudaFree(d_ready_queue));
        CUDA_CHECK(cudaFree((void*)d_doorbell));
        CUDA_CHECK(cudaFree((void*)d_sub_done));
        cudaFree(d_expert_offsets);
        cudaFree(d_incoming_per_source_expert);
        cudaFree(d_w1_ptrs);
        cudaFree(d_w2_ptrs);
        cudaFree(d_w3_ptrs);
        free(h_w1_ptrs);
        free(h_w2_ptrs);
        free(h_w3_ptrs);
        
        if (rank == 0) printf("✓ Expert processing complete (persistent kernel)\n");
        
        // Cleanup persistent kernel resources
        cudaFree(d_expert_offsets);
        cudaFree(d_incoming_per_source_expert);
        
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
        cudaFree(d_return_dest_ranks);
        cudaFree(d_return_dest_counts);
        cudaFree(d_return_dest_offsets);
        cudaFree(d_write_positions);
        cudaFree(d_reorganized_result_buffer);
        cudaFree(d_expected_recv_counts);
        cudaFree(d_expected_recv_offsets);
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
