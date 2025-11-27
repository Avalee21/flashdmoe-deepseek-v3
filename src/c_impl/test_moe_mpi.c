#ifdef __cplusplus
#define MALLOC(type, size) (type*)malloc(size)
#define CALLOC(type, count, size) (type*)calloc(count, size)
#else
#define MALLOC(type, size) malloc(size)
#define CALLOC(type, count, size) calloc(count, size)
#endif

#include <unistd.h> 
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>

// ============================================================================
// Helper Functions (same as test_moe.c)
// ============================================================================

float silu(float x) {
    return x / (1.0f + expf(-x));
}

void matmul(float* A, float* B, float* C, int m, int n, int k) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int p = 0; p < k; p++) {
                sum += A[i * k + p] * B[j * k + p];
            }
            C[i * n + j] = sum;
        }
    }
}

void expert_forward(float* x, float* w1, float* w2, float* w3, 
                   float* output, int batch_seq, int dim, int inter_dim) {
    float* gate = MALLOC(float, batch_seq * inter_dim * sizeof(float));
    float* up = MALLOC(float, batch_seq * inter_dim * sizeof(float));
    float* hidden = MALLOC(float, batch_seq * inter_dim * sizeof(float));
    
    matmul(x, w1, gate, batch_seq, inter_dim, dim);
    matmul(x, w3, up, batch_seq, inter_dim, dim);
    
    for (int i = 0; i < batch_seq * inter_dim; i++) {
        hidden[i] = silu(gate[i]) * up[i];
    }
    
    matmul(hidden, w2, output, batch_seq, dim, inter_dim);
    
    free(gate);
    free(up);
    free(hidden);
}

void softmax(float* scores, int num_tokens, int n_experts) {
    for (int i = 0; i < num_tokens; i++) {
        float* row = &scores[i * n_experts];
        
        float max_val = row[0];
        for (int j = 1; j < n_experts; j++) {
            if (row[j] > max_val) max_val = row[j];
        }
        
        float sum = 0.0f;
        for (int j = 0; j < n_experts; j++) {
            row[j] = expf(row[j] - max_val);
            sum += row[j];
        }
        
        for (int j = 0; j < n_experts; j++) {
            row[j] /= sum;
        }
    }
}

void topk(float* scores, int num_tokens, int n_experts, int k, 
          float* topk_weights, int* topk_indices) {
    for (int i = 0; i < num_tokens; i++) {
        float* row = &scores[i * n_experts];
        float* out_weights = &topk_weights[i * k];
        int* out_indices = &topk_indices[i * k];
        
        for (int j = 0; j < k; j++) {
            int max_idx = -1;
            float max_val = -1e9;
            
            for (int m = 0; m < n_experts; m++) {
                int already_selected = 0;
                for (int n = 0; n < j; n++) {
                    if (out_indices[n] == m) {
                        already_selected = 1;
                        break;
                    }
                }
                
                if (!already_selected && row[m] > max_val) {
                    max_val = row[m];
                    max_idx = m;
                }
            }
            
            out_weights[j] = max_val;
            out_indices[j] = max_idx;
        }
    }
}

void gate_forward(float* x, float* weight, float* topk_weights, 
                 int* topk_indices, int num_tokens, int dim, 
                 int n_experts, int top_k) {
    float* scores = MALLOC(float, num_tokens * n_experts * sizeof(float));
    
    matmul(x, weight, scores, num_tokens, n_experts, dim);
    softmax(scores, num_tokens, n_experts);
    topk(scores, num_tokens, n_experts, top_k, topk_weights, topk_indices);
    
    free(scores);
}

float* load_array(const char* filename, int* rows, int* cols) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        printf("Error: Cannot open %s\n", filename);
        exit(1);
    }
    
    fscanf(fp, "%d %d", rows, cols);
    int size = (*rows) * (*cols);
    float* data = MALLOC(float, size * sizeof(float));
    
    for (int i = 0; i < size; i++) {
        fscanf(fp, "%f", &data[i]);
    }
    
    fclose(fp);
    return data;
}

// ============================================================================
// MPI MoE Forward Pass
// ============================================================================

typedef struct {
    float* w1;
    float* w2;
    float* w3;
} ExpertWeights;

void moe_forward_mpi(
    float* x,                    // [num_tokens, dim] - all ranks have same input
    int* indices,                // [num_tokens, top_k] - routing decisions
    float* weights,              // [num_tokens, top_k] - routing weights
    ExpertWeights* local_experts, // only local experts for this rank
    ExpertWeights* shared_expert,
    float* output,               // [num_tokens, dim] - output buffer
    int num_tokens,
    int dim,
    int inter_dim,
    int n_experts,
    int top_k,
    int rank,
    int world_size
) {
    // Determine which experts this rank owns
    int experts_per_rank = n_experts / world_size;
    int local_start = rank * experts_per_rank;
    
    // Step 1: Build send data - each entry is [token_idx, expert_id, weight, token_data...]
    // We need to send tokens to the rank that owns their selected expert
    
    // Count how many tokens each rank needs
    int* token_counts_per_rank = CALLOC(int, world_size, sizeof(int));
    
    for (int i = 0; i < num_tokens; i++) {
        for (int k = 0; k < top_k; k++) {
            int expert_id = indices[i * top_k + k];
            int target_rank = expert_id / experts_per_rank;
            token_counts_per_rank[target_rank]++;
        }
    }
    
    // Exchange counts so everyone knows how much to expect
    int* recv_counts = MALLOC(int, world_size * sizeof(int));
    MPI_Alltoall(token_counts_per_rank, 1, MPI_INT, recv_counts, 1, MPI_INT, MPI_COMM_WORLD);
    
    int total_send = 0, total_recv = 0;
    for (int i = 0; i < world_size; i++) {
        total_send += token_counts_per_rank[i];
        total_recv += recv_counts[i];
    }
    
    // Pack send buffer: for each item send [token_idx(1), expert_id(1), weight(1), token_data(dim)]
    int item_size = 3 + dim;  // token_idx + expert_id + weight + token_data
    float* send_buf = MALLOC(float, total_send * item_size * sizeof(float));
    
    int* send_offsets = MALLOC(int, world_size * sizeof(int));
    int* current_offset = CALLOC(int, world_size, sizeof(int));
    
    send_offsets[0] = 0;
    for (int i = 1; i < world_size; i++) {
        send_offsets[i] = send_offsets[i-1] + token_counts_per_rank[i-1] * item_size;
    }
    memcpy(current_offset, send_offsets, world_size * sizeof(int));
    
    // Pack data
    for (int i = 0; i < num_tokens; i++) {
        for (int k = 0; k < top_k; k++) {
            int expert_id = indices[i * top_k + k];
            float weight = weights[i * top_k + k];
            int target_rank = expert_id / experts_per_rank;
            
            int pos = current_offset[target_rank];
            send_buf[pos++] = (float)i;           // token index
            send_buf[pos++] = (float)expert_id;   // expert id
            send_buf[pos++] = weight;              // routing weight
            memcpy(&send_buf[pos], &x[i * dim], dim * sizeof(float));  // token data
            
            current_offset[target_rank] += item_size;
        }
    }
    
    // Step 2: All-to-all exchange
    float* recv_buf = MALLOC(float, total_recv * item_size * sizeof(float));
    
    int* send_counts_bytes = MALLOC(int, world_size * sizeof(int));
    int* recv_counts_bytes = MALLOC(int, world_size * sizeof(int));
    int* send_offsets_bytes = MALLOC(int, world_size * sizeof(int));
    int* recv_offsets_bytes = MALLOC(int, world_size * sizeof(int));
    
    recv_offsets_bytes[0] = 0;
    for (int i = 0; i < world_size; i++) {
        send_counts_bytes[i] = token_counts_per_rank[i] * item_size * sizeof(float);
        recv_counts_bytes[i] = recv_counts[i] * item_size * sizeof(float);
        send_offsets_bytes[i] = send_offsets[i] * sizeof(float);
        if (i > 0) {
            recv_offsets_bytes[i] = recv_offsets_bytes[i-1] + recv_counts_bytes[i-1];
        }
    }
    
    MPI_Alltoallv(send_buf, send_counts_bytes, send_offsets_bytes, MPI_BYTE,
                  recv_buf, recv_counts_bytes, recv_offsets_bytes, MPI_BYTE,
                  MPI_COMM_WORLD);
    
    // Step 3: Process local experts
    // Output buffer: for each received item, send back [token_idx(1), weighted_output(dim)]
    int result_size = 1 + dim;
    float* result_buf = MALLOC(float, total_recv * result_size * sizeof(float));
    
    for (int i = 0; i < total_recv; i++) {
        int pos = i * item_size;
        int token_idx = (int)recv_buf[pos];
        int expert_id = (int)recv_buf[pos + 1];
        float weight = recv_buf[pos + 2];
        float* token_data = &recv_buf[pos + 3];
        
        int local_expert_id = expert_id - local_start;
        
        if (local_expert_id >= 0 && local_expert_id < experts_per_rank) {
            float* expert_out = MALLOC(float, dim * sizeof(float));
            expert_forward(token_data,
                          local_experts[local_expert_id].w1,
                          local_experts[local_expert_id].w2,
                          local_experts[local_expert_id].w3,
                          expert_out, 1, dim, inter_dim);
            
            // Pack result: [token_idx, weighted_output]
            int result_pos = i * result_size;
            result_buf[result_pos] = (float)token_idx;
            for (int d = 0; d < dim; d++) {
                result_buf[result_pos + 1 + d] = expert_out[d] * weight;
            }
            
            free(expert_out);
        }
    }
    
    // Step 4: Send results back (reverse all-to-all)
    float* result_recv_buf = MALLOC(float, total_send * result_size * sizeof(float));
    
    int* result_send_counts = MALLOC(int, world_size * sizeof(int));
    int* result_recv_counts = MALLOC(int, world_size * sizeof(int));
    int* result_send_offsets = MALLOC(int, world_size * sizeof(int));
    int* result_recv_offsets = MALLOC(int, world_size * sizeof(int));
    
    for (int i = 0; i < world_size; i++) {
        result_send_counts[i] = recv_counts[i] * result_size * sizeof(float);
        result_recv_counts[i] = token_counts_per_rank[i] * result_size * sizeof(float);
    }
    
    result_send_offsets[0] = 0;
    result_recv_offsets[0] = 0;
    for (int i = 1; i < world_size; i++) {
        result_send_offsets[i] = result_send_offsets[i-1] + result_send_counts[i-1];
        result_recv_offsets[i] = result_recv_offsets[i-1] + result_recv_counts[i-1];
    }
    
    MPI_Alltoallv(result_buf, result_send_counts, result_send_offsets, MPI_BYTE,
                  result_recv_buf, result_recv_counts, result_recv_offsets, MPI_BYTE,
                  MPI_COMM_WORLD);
    
    // Step 5: Accumulate results back to original tokens
    float* routed_output = CALLOC(float, num_tokens * dim, sizeof(float));
    
    for (int i = 0; i < total_send; i++) {
        int pos = i * result_size;
        int token_idx = (int)result_recv_buf[pos];
        float* weighted_output = &result_recv_buf[pos + 1];
        
        for (int d = 0; d < dim; d++) {
            routed_output[token_idx * dim + d] += weighted_output[d];
        }
    }
    
    // Step 6: Compute shared expert (all ranks do this)
    float* shared_output = MALLOC(float, num_tokens * dim * sizeof(float));
    expert_forward(x, shared_expert->w1, shared_expert->w2, shared_expert->w3,
                  shared_output, num_tokens, dim, inter_dim);
    
    // Step 7: Combine routed + shared
    for (int i = 0; i < num_tokens * dim; i++) {
        output[i] = routed_output[i] + shared_output[i];
    }
    
    // Cleanup
    free(token_counts_per_rank);
    free(recv_counts);
    free(send_buf);
    free(recv_buf);
    free(send_offsets);
    free(current_offset);
    free(send_counts_bytes);
    free(recv_counts_bytes);
    free(send_offsets_bytes);
    free(recv_offsets_bytes);
    free(result_buf);
    free(result_recv_buf);
    free(result_send_counts);
    free(result_recv_counts);
    free(result_send_offsets);
    free(result_recv_offsets);
    free(routed_output);
    free(shared_output);
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    
    // Change to project directory
    chdir("/root/week_08/DeepSeekMoE");
    
    if (rank == 0) {
        printf("MoE MPI Implementation Test\n");
        printf("============================\n");
        printf("World size: %d\n\n", world_size);
    }
    
    // Load config (all ranks)
    FILE* fp = fopen("tests/moe/config.txt", "r");
    if (!fp) {
        printf("Rank %d: Error opening config file\n", rank);
        MPI_Finalize();
        return 1;
    }
    
    int num_tokens, dim, inter_dim, n_experts, top_k;
    fscanf(fp, "%d %d %d %d %d", &num_tokens, &dim, &inter_dim, &n_experts, &top_k);
    fclose(fp);
    
    if (n_experts % world_size != 0) {
        if (rank == 0) {
            printf("Error: n_experts (%d) must be divisible by world_size (%d)\n", 
                   n_experts, world_size);
        }
        MPI_Finalize();
        return 1;
    }
    
    if (rank == 0) {
        printf("Config: num_tokens=%d, dim=%d, inter_dim=%d, n_experts=%d, top_k=%d\n\n",
               num_tokens, dim, inter_dim, n_experts, top_k);
    }
    
    // Load input and gate weight (all ranks need this)
    int rows, cols;
    float* x = load_array("tests/moe/input.txt", &rows, &cols);
    float* gate_weight = load_array("tests/moe/gate_weight.txt", &rows, &cols);
    
    if (rank == 0) printf("✓ Loaded input and gate weight\n");
    
    // Run gate to get routing decisions (replicated on all ranks)
    float* router_weights = MALLOC(float, num_tokens * top_k * sizeof(float));
    int* router_indices = MALLOC(int, num_tokens * top_k * sizeof(int));
    
    gate_forward(x, gate_weight, router_weights, router_indices,
                 num_tokens, dim, n_experts, top_k);
    
    if (rank == 0) {
        printf("✓ Gate forward complete\n");
        printf("  First token routes to experts: [%d, %d] with weights: [%.4f, %.4f]\n\n",
               router_indices[0], router_indices[1],
               router_weights[0], router_weights[1]);
    }
    
    // Load only local experts for this rank
    int experts_per_rank = n_experts / world_size;
    int local_start = rank * experts_per_rank;
    
    ExpertWeights* local_experts = MALLOC(ExpertWeights, experts_per_rank * sizeof(ExpertWeights));
    for (int i = 0; i < experts_per_rank; i++) {
        int global_id = local_start + i;
        char filename[256];
        
        sprintf(filename, "tests/moe/expert_%d_w1.txt", global_id);
        local_experts[i].w1 = load_array(filename, &rows, &cols);
        
        sprintf(filename, "tests/moe/expert_%d_w2.txt", global_id);
        local_experts[i].w2 = load_array(filename, &rows, &cols);
        
        sprintf(filename, "tests/moe/expert_%d_w3.txt", global_id);
        local_experts[i].w3 = load_array(filename, &rows, &cols);
    }
    
    printf("Rank %d: loaded experts %d-%d\n", rank, local_start, local_start + experts_per_rank - 1);
    
    // Load shared expert (all ranks)
    ExpertWeights shared_expert;
    shared_expert.w1 = load_array("tests/moe/shared_w1.txt", &rows, &cols);
    shared_expert.w2 = load_array("tests/moe/shared_w2.txt", &rows, &cols);
    shared_expert.w3 = load_array("tests/moe/shared_w3.txt", &rows, &cols);
    
    if (rank == 0) printf("✓ All ranks loaded their experts\n\n");
    
    // Allocate output
    float* output = MALLOC(float, num_tokens * dim * sizeof(float));
    
    // Run MPI MoE forward
    if (rank == 0) printf("Running distributed MoE forward pass...\n");
    
    moe_forward_mpi(x, router_indices, router_weights, local_experts, &shared_expert,
                    output, num_tokens, dim, inter_dim, n_experts, top_k,
                    rank, world_size);
    
    if (rank == 0) {
        printf("✓ MoE forward complete\n\n");
        
        // Load expected output
        float* expected = load_array("tests/moe/output.txt", &rows, &cols);
        
        // Compare results
        float max_error = 0.0f;
        for (int i = 0; i < num_tokens * dim; i++) {
            float err = fabsf(output[i] - expected[i]);
            if (err > max_error) max_error = err;
        }
        
        printf("First 5 expected: ");
        for (int i = 0; i < 5; i++) printf("%.6f ", expected[i]);
        printf("\n");
        
        printf("First 5 computed: ");
        for (int i = 0; i < 5; i++) printf("%.6f ", output[i]);
        printf("\n\n");
        
        printf("Max error: %.8f\n", max_error);
        
        if (max_error < 1e-4) {
            printf("\n✓ PASS: Distributed MoE matches PyTorch!\n");
        } else {
            printf("\n✗ FAIL: Error too large\n");
        }
        
        free(expected);
    }
    
    // Cleanup
    free(x);
    free(gate_weight);
    free(router_weights);
    free(router_indices);
    for (int i = 0; i < experts_per_rank; i++) {
        free(local_experts[i].w1);
        free(local_experts[i].w2);
        free(local_experts[i].w3);
    }
    free(local_experts);
    free(shared_expert.w1);
    free(shared_expert.w2);
    free(shared_expert.w3);
    free(output);
    
    MPI_Finalize();
    return 0;
}