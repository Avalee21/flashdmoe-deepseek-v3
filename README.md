# DeepSeek-V3 MoE: Multi-GPU Implementation

CUDA + NCCL implementation of DeepSeek-V3 Mixture of Experts with expert parallelism.

## Quick Start
```bash
# 1. Generate test data
python3 src/reference/generate_tests.py

# 2. Edit test directory in deepseek_moe.cu (line ~880)
const char* test_dir = "tests/moe_large";  // Change this line

# 3. Run tests
./run.sh <num_gpus> <source_file>

# Examples:
./run.sh 2 src/cuda_impl/deepseek_moe.cu
./run.sh 4 src/cuda_impl/deepseek_moe.cu
./run.sh 8 src/cuda_impl/deepseek_moe.cu
```

## Performance Results

Tested on Modal A100-40GB GPUs with `moe_large` configuration.

### 32,768 Tokens (64 experts, 6 experts/token)

| GPUs | Tokens/GPU | Time (ms) | Throughput (tok/s) |
|------|------------|-----------|-------------------|
| 2    | 16,384     | 1,089     | 30,078            |
| 4    | 8,192      | 3,110     | 10,535            |
| 8    | 4,096      | 7,414     | 4,419             |

## Test Configurations

| Test | Tokens | Experts | Dim | Intermediate | Top-K | Purpose |
|------|--------|---------|-----|--------------|-------|---------|
| `moe_small` | 8 | 16 | 128 | 256 | 2 | Quick validation |
| `moe_large` | 32,768 | 64 | 256 | 512 | 6 | Performance test |
| `edge_single_token` | 1 | 16 | 128 | 256 | 2 | Edge case |
| `edge_long_seq` | 2,048 | 16 | 128 | 256 | 2 | Long sequence |

**To switch tests:** Edit the `test_dir` variable in `src/cuda_impl/deepseek_moe.cu`:
```cpp
// Line ~880 in main()
const char* test_dir = "tests/moe_small";      // For quick validation
// const char* test_dir = "tests/moe_large";   // For performance tests
// const char* test_dir = "tests/edge_single_token";  // For edge cases
```

### Config Format

Each test has `config.txt`:
```
<num_tokens> <dim> <inter_dim> <n_experts> <top_k>
<n_group> <topk_group>
```

Example (`tests/moe_large/config.txt`):
```
32768 256 512 64 6
8 4
```

## Generate Custom Tests

Edit `src/reference/generate_tests.py`:
```python
def generate_moe_large():
    config = DeepseekV3Config(
        hidden_size=256,
        moe_intermediate_size=512,
        n_routed_experts=64,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=4,
    )
    
    batch_size, seq_len = 64, 512  # 32,768 tokens
```

Then run:
```bash
python3 src/reference/generate_tests.py
```

## Expected Output
```
✓ NCCL initialized
Config: tokens=32768, dim=256, inter=512, experts=64, top_k=6
✓ All weights loaded

Time: 1089.431 ms
Throughput: 30078 tokens/sec
Max error: 0.00000072

✓ PASS: NCCL MoE matches PyTorch!
```