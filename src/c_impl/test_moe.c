#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <string.h>

// ============================================================================
// Helper Functions (from expert.c and gate.c)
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
            float max_val = -FLT_MAX;
            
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

// ============================================================================
// Expert Forward Pass
// ============================================================================

void expert_forward(float* x, float* w1, float* w2, float* w3, 
                   float* output, int batch_seq, int dim, int inter_dim) {
    float* gate = malloc(batch_seq * inter_dim * sizeof(float));
    float* up = malloc(batch_seq * inter_dim * sizeof(float));
    float* hidden = malloc(batch_seq * inter_dim * sizeof(float));
    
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

// ============================================================================
// Gate Forward Pass
// ============================================================================

void gate_forward(float* x, float* weight, float* topk_weights, 
                 int* topk_indices, int num_tokens, int dim, 
                 int n_experts, int top_k) {
    float* scores = malloc(num_tokens * n_experts * sizeof(float));
    
    matmul(x, weight, scores, num_tokens, n_experts, dim);
    softmax(scores, num_tokens, n_experts);
    topk(scores, num_tokens, n_experts, top_k, topk_weights, topk_indices);
    
    free(scores);
}

// ============================================================================
// MoE Forward Pass
// ============================================================================

typedef struct {
    float* w1;
    float* w2;
    float* w3;
} ExpertWeights;

void moe_forward(
    float* x,                    // [num_tokens, dim]
    float* gate_weight,          // [n_experts, dim]
    ExpertWeights* experts,      // array of expert weights
    ExpertWeights* shared_expert,
    float* output,               // [num_tokens, dim]
    int num_tokens,
    int dim,
    int inter_dim,
    int n_experts,
    int top_k
) {
    // 1. Gate forward pass
    float* weights = malloc(num_tokens * top_k * sizeof(float));
    int* indices = malloc(num_tokens * top_k * sizeof(int));
    
    gate_forward(x, gate_weight, weights, indices, 
                num_tokens, dim, n_experts, top_k);
    
    // 2. Initialize routed output to zero
    float* routed_output = calloc(num_tokens * dim, sizeof(float));
    
    // 3. Route tokens to experts
    for (int expert_id = 0; expert_id < n_experts; expert_id++) {
        // Find tokens that selected this expert
        int* token_list = malloc(num_tokens * top_k * sizeof(int));
        float* weight_list = malloc(num_tokens * top_k * sizeof(float));
        int count = 0;
        
        for (int i = 0; i < num_tokens; i++) {
            for (int k = 0; k < top_k; k++) {
                if (indices[i * top_k + k] == expert_id) {
                    token_list[count] = i;
                    weight_list[count] = weights[i * top_k + k];
                    count++;
                }
            }
        }
        
        if (count == 0) {
            free(token_list);
            free(weight_list);
            continue;
        }
        
        // Gather tokens for this expert
        float* expert_input = malloc(count * dim * sizeof(float));
        for (int i = 0; i < count; i++) {
            int token_idx = token_list[i];
            memcpy(&expert_input[i * dim], &x[token_idx * dim], dim * sizeof(float));
        }
        
        // Compute expert output
        float* expert_out = malloc(count * dim * sizeof(float));
        expert_forward(expert_input, 
                      experts[expert_id].w1, 
                      experts[expert_id].w2, 
                      experts[expert_id].w3,
                      expert_out, count, dim, inter_dim);
        
        // Weighted accumulation back to original positions
        for (int i = 0; i < count; i++) {
            int token_idx = token_list[i];
            float weight = weight_list[i];
            for (int d = 0; d < dim; d++) {
                routed_output[token_idx * dim + d] += expert_out[i * dim + d] * weight;
            }
        }
        
        free(expert_input);
        free(expert_out);
        free(token_list);
        free(weight_list);
    }
    
    // 4. Compute shared expert (always active)
    float* shared_output = malloc(num_tokens * dim * sizeof(float));
    expert_forward(x, shared_expert->w1, shared_expert->w2, shared_expert->w3,
                  shared_output, num_tokens, dim, inter_dim);
    
    // 5. Combine routed + shared
    for (int i = 0; i < num_tokens * dim; i++) {
        output[i] = routed_output[i] + shared_output[i];
    }
    
    free(weights);
    free(indices);
    free(routed_output);
    free(shared_output);
}

// ============================================================================
// File Loading
// ============================================================================

float* load_array(const char* filename, int* rows, int* cols) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        printf("Error: Cannot open %s\n", filename);
        exit(1);
    }
    
    fscanf(fp, "%d %d", rows, cols);
    int size = (*rows) * (*cols);
    float* data = malloc(size * sizeof(float));
    
    for (int i = 0; i < size; i++) {
        fscanf(fp, "%f", &data[i]);
    }
    
    fclose(fp);
    return data;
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
// Main Test
// ============================================================================

int main() {
    printf("MoE C Implementation Test\n");
    printf("==========================\n\n");
    
    // Load config
    FILE* fp = fopen("tests/moe/config.txt", "r");
    int num_tokens, dim, inter_dim, n_experts, top_k;
    fscanf(fp, "%d %d %d %d %d", &num_tokens, &dim, &inter_dim, &n_experts, &top_k);
    fclose(fp);
    
    printf("Config:\n");
    printf("  num_tokens=%d, dim=%d, inter_dim=%d\n", num_tokens, dim, inter_dim);
    printf("  n_experts=%d, top_k=%d\n\n", n_experts, top_k);
    
    // Load input and expected output
    int rows, cols;
    float* x = load_array("tests/moe/input.txt", &rows, &cols);
    printf("✓ Loaded input: [%d, %d]\n", rows, cols);
    
    float* gate_weight = load_array("tests/moe/gate_weight.txt", &rows, &cols);
    printf("✓ Loaded gate weight: [%d, %d]\n", rows, cols);
    
    // Load all experts
    ExpertWeights* experts = malloc(n_experts * sizeof(ExpertWeights));
    for (int i = 0; i < n_experts; i++) {
        char filename[256];
        sprintf(filename, "tests/moe/expert_%d_w1.txt", i);
        experts[i].w1 = load_array(filename, &rows, &cols);
        
        sprintf(filename, "tests/moe/expert_%d_w2.txt", i);
        experts[i].w2 = load_array(filename, &rows, &cols);
        
        sprintf(filename, "tests/moe/expert_%d_w3.txt", i);
        experts[i].w3 = load_array(filename, &rows, &cols);
    }
    printf("✓ Loaded %d routed experts\n", n_experts);
    
    // Load shared expert
    ExpertWeights shared_expert;
    shared_expert.w1 = load_array("tests/moe/shared_w1.txt", &rows, &cols);
    shared_expert.w2 = load_array("tests/moe/shared_w2.txt", &rows, &cols);
    shared_expert.w3 = load_array("tests/moe/shared_w3.txt", &rows, &cols);
    printf("✓ Loaded shared expert\n");
    
    float* expected = load_array("tests/moe/output.txt", &rows, &cols);
    printf("✓ Loaded expected output: [%d, %d]\n\n", rows, cols);
    
    // Allocate output
    float* output = malloc(num_tokens * dim * sizeof(float));
    
    // Run MoE forward
    printf("Running MoE forward pass...\n");
    moe_forward(x, gate_weight, experts, &shared_expert, output,
                num_tokens, dim, inter_dim, n_experts, top_k);
    
    // Compare results
    printf("\nComparing results:\n");
    printf("First 5 expected: ");
    for (int i = 0; i < 5; i++) printf("%.6f ", expected[i]);
    printf("\n");
    
    printf("First 5 computed: ");
    for (int i = 0; i < 5; i++) printf("%.6f ", output[i]);
    printf("\n\n");
    
    float max_error = compute_error(output, expected, num_tokens * dim);
    printf("Max error: %.8f\n", max_error);
    
    if (max_error < 1e-4) {
        printf("\n✓ PASS: MoE implementation matches PyTorch!\n");
    } else {
        printf("\n✗ FAIL: Error too large, needs debugging\n");
    }
    
    // Cleanup
    free(x);
    free(gate_weight);
    for (int i = 0; i < n_experts; i++) {
        free(experts[i].w1);
        free(experts[i].w2);
        free(experts[i].w3);
    }
    free(experts);
    free(shared_expert.w1);
    free(shared_expert.w2);
    free(shared_expert.w3);
    free(expected);
    free(output);
    
    return 0;
}