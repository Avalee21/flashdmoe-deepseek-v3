#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// SiLU activation: x * sigmoid(x)
float silu(float x) {
    return x / (1.0f + expf(-x));
}

// Matrix multiply: C = A * B^T
// A: [m, k], B: [n, k], C: [m, n]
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

// Load array from text file
float* load_array(const char* filename, int* rows, int* cols) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        printf("Error: Cannot open %s\n", filename);
        exit(1);
    }
    
    // Read shape
    fscanf(fp, "%d %d", rows, cols);
    
    // Allocate and read data
    int size = (*rows) * (*cols);
    float* data = malloc(size * sizeof(float));
    
    for (int i = 0; i < size; i++) {
        fscanf(fp, "%f", &data[i]);
    }
    
    fclose(fp);
    return data;
}

// Expert forward pass
void expert_forward(
    float* x,
    float* w1,
    float* w2,
    float* w3,
    float* output,
    int batch_seq,
    int dim,
    int inter_dim
) {
    float* gate = malloc(batch_seq * inter_dim * sizeof(float));
    float* up = malloc(batch_seq * inter_dim * sizeof(float));
    float* hidden = malloc(batch_seq * inter_dim * sizeof(float));
    
    // gate = w1(x)
    matmul(x, w1, gate, batch_seq, inter_dim, dim);
    
    // up = w3(x)
    matmul(x, w3, up, batch_seq, inter_dim, dim);
    
    // hidden = silu(gate) * up
    for (int i = 0; i < batch_seq * inter_dim; i++) {
        hidden[i] = silu(gate[i]) * up[i];
    }
    
    // output = w2(hidden)
    matmul(hidden, w2, output, batch_seq, dim, inter_dim);
    
    free(gate);
    free(up);
    free(hidden);
}

// Compare two arrays and compute error
float compute_error(float* a, float* b, int size) {
    float max_error = 0.0f;
    float sum_error = 0.0f;
    
    for (int i = 0; i < size; i++) {
        float err = fabsf(a[i] - b[i]);
        if (err > max_error) max_error = err;
        sum_error += err;
    }
    
    return max_error;
}

int main() {
    printf("Expert C Implementation Test\n");
    printf("============================\n\n");
    
    // Load config
    FILE* fp = fopen("tests/config.txt", "r");
    int batch_seq, dim, inter_dim;
    fscanf(fp, "%d %d %d", &batch_seq, &dim, &inter_dim);
    fclose(fp);
    
    printf("Config: batch_seq=%d, dim=%d, inter_dim=%d\n\n", batch_seq, dim, inter_dim);
    
    // Load test data
    int rows, cols;
    float* x = load_array("tests/input.txt", &rows, &cols);
    printf("✓ Loaded input: [%d, %d]\n", rows, cols);
    
    float* w1 = load_array("tests/w1.txt", &rows, &cols);
    printf("✓ Loaded w1: [%d, %d]\n", rows, cols);
    
    float* w2 = load_array("tests/w2.txt", &rows, &cols);
    printf("✓ Loaded w2: [%d, %d]\n", rows, cols);
    
    float* w3 = load_array("tests/w3.txt", &rows, &cols);
    printf("✓ Loaded w3: [%d, %d]\n", rows, cols);
    
    float* expected = load_array("tests/output.txt", &rows, &cols);
    printf("✓ Loaded expected output: [%d, %d]\n\n", rows, cols);
    
    // Allocate output
    float* output = malloc(batch_seq * dim * sizeof(float));
    
    // Run forward pass
    printf("Running expert forward pass...\n");
    expert_forward(x, w1, w2, w3, output, batch_seq, dim, inter_dim);
    
    // Compare results
    printf("\nComparing results:\n");
    printf("First 5 expected: ");
    for (int i = 0; i < 5; i++) printf("%.6f ", expected[i]);
    printf("\n");
    
    printf("First 5 computed: ");
    for (int i = 0; i < 5; i++) printf("%.6f ", output[i]);
    printf("\n\n");
    
    float max_error = compute_error(output, expected, batch_seq * dim);
    printf("Max error: %.8f\n", max_error);
    
    if (max_error < 1e-4) {
        printf("✓ PASS: C implementation matches PyTorch!\n");
    } else {
        printf("✗ FAIL: Error too large, needs debugging\n");
    }
    
    // Free memory
    free(x);
    free(w1);
    free(w2);
    free(w3);
    free(expected);
    free(output);
    
    return 0;
}
