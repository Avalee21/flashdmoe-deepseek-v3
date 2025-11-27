#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

// Matrix multiply: C = A * B^T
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

// Softmax along last dimension
// scores: [num_tokens, n_experts]
void softmax(float* scores, int num_tokens, int n_experts) {
    for (int i = 0; i < num_tokens; i++) {
        float* row = &scores[i * n_experts];
        
        // Find max for numerical stability
        float max_val = row[0];
        for (int j = 1; j < n_experts; j++) {
            if (row[j] > max_val) max_val = row[j];
        }
        
        // Compute exp and sum
        float sum = 0.0f;
        for (int j = 0; j < n_experts; j++) {
            row[j] = expf(row[j] - max_val);
            sum += row[j];
        }
        
        // Normalize
        for (int j = 0; j < n_experts; j++) {
            row[j] /= sum;
        }
    }
}

// Find top-k indices and values
// scores: [num_tokens, n_experts]
// topk_weights: [num_tokens, top_k]
// topk_indices: [num_tokens, top_k]
void topk(float* scores, int num_tokens, int n_experts, int k, 
          float* topk_weights, int* topk_indices) {
    for (int i = 0; i < num_tokens; i++) {
        float* row = &scores[i * n_experts];
        float* out_weights = &topk_weights[i * k];
        int* out_indices = &topk_indices[i * k];
        
        // Simple selection sort for top-k
        for (int j = 0; j < k; j++) {
            int max_idx = -1;
            float max_val = -FLT_MAX;
            
            // Find next maximum
            for (int m = 0; m < n_experts; m++) {
                // Check if already selected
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

// Gate forward pass
void gate_forward(
    float* x,              // [num_tokens, dim]
    float* weight,         // [n_experts, dim]
    float* topk_weights,   // [num_tokens, top_k] - output
    int* topk_indices,     // [num_tokens, top_k] - output
    int num_tokens,
    int dim,
    int n_experts,
    int top_k
) {
    // Allocate scores buffer
    float* scores = malloc(num_tokens * n_experts * sizeof(float));
    
    // Compute scores: x * weight^T
    matmul(x, weight, scores, num_tokens, n_experts, dim);
    
    // Apply softmax
    softmax(scores, num_tokens, n_experts);
    
    // Get top-k
    topk(scores, num_tokens, n_experts, top_k, topk_weights, topk_indices);
    
    free(scores);
}

// Load float array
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

// Load int array
int* load_int_array(const char* filename, int* rows, int* cols) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        printf("Error: Cannot open %s\n", filename);
        exit(1);
    }
    
    fscanf(fp, "%d %d", rows, cols);
    int size = (*rows) * (*cols);
    int* data = malloc(size * sizeof(int));
    
    for (int i = 0; i < size; i++) {
        fscanf(fp, "%d", &data[i]);
    }
    
    fclose(fp);
    return data;
}

// Compare float arrays
float compute_error(float* a, float* b, int size) {
    float max_error = 0.0f;
    for (int i = 0; i < size; i++) {
        float err = fabsf(a[i] - b[i]);
        if (err > max_error) max_error = err;
    }
    return max_error;
}

// Compare int arrays
int compare_indices(int* a, int* b, int size) {
    for (int i = 0; i < size; i++) {
        if (a[i] != b[i]) return 0;
    }
    return 1;
}

int main() {
    printf("Gate C Implementation Test\n");
    printf("==========================\n\n");
    
    // Load config
    FILE* fp = fopen("tests/gate/config.txt", "r");
    int num_tokens, dim, n_experts, top_k;
    fscanf(fp, "%d %d %d %d", &num_tokens, &dim, &n_experts, &top_k);
    fclose(fp);
    
    printf("Config: num_tokens=%d, dim=%d, n_experts=%d, top_k=%d\n\n", 
           num_tokens, dim, n_experts, top_k);
    
    // Load test data
    int rows, cols;
    float* x = load_array("tests/gate/input.txt", &rows, &cols);
    printf("✓ Loaded input: [%d, %d]\n", rows, cols);
    
    float* weight = load_array("tests/gate/weight.txt", &rows, &cols);
    printf("✓ Loaded weight: [%d, %d]\n", rows, cols);
    
    float* expected_weights = load_array("tests/gate/weights_out.txt", &rows, &cols);
    printf("✓ Loaded expected weights: [%d, %d]\n", rows, cols);
    
    int* expected_indices = load_int_array("tests/gate/indices_out.txt", &rows, &cols);
    printf("✓ Loaded expected indices: [%d, %d]\n\n", rows, cols);
    
    // Allocate outputs
    float* topk_weights = malloc(num_tokens * top_k * sizeof(float));
    int* topk_indices = malloc(num_tokens * top_k * sizeof(int));
    
    // Run forward pass
    printf("Running gate forward pass...\n");
    gate_forward(x, weight, topk_weights, topk_indices, 
                 num_tokens, dim, n_experts, top_k);
    
    // Compare results
    printf("\nFirst token results:\n");
    printf("Expected indices: ");
    for (int i = 0; i < top_k; i++) printf("%d ", expected_indices[i]);
    printf("\nComputed indices: ");
    for (int i = 0; i < top_k; i++) printf("%d ", topk_indices[i]);
    printf("\n\n");
    
    printf("Expected weights: ");
    for (int i = 0; i < top_k; i++) printf("%.6f ", expected_weights[i]);
    printf("\nComputed weights: ");
    for (int i = 0; i < top_k; i++) printf("%.6f ", topk_weights[i]);
    printf("\n\n");
    
    // Check correctness
    int indices_match = compare_indices(topk_indices, expected_indices, num_tokens * top_k);
    float max_error = compute_error(topk_weights, expected_weights, num_tokens * top_k);
    
    printf("Indices match: %s\n", indices_match ? "YES" : "NO");
    printf("Max weight error: %.8f\n", max_error);
    
    if (indices_match && max_error < 1e-4) {
        printf("\n✓ PASS: Gate implementation matches PyTorch!\n");
    } else {
        printf("\n✗ FAIL: Needs debugging\n");
    }
    
    // Free memory
    free(x);
    free(weight);
    free(expected_weights);
    free(expected_indices);
    free(topk_weights);
    free(topk_indices);
    
    return 0;
}