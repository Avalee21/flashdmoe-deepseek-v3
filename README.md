# FlashDMoE for DeepSeekV3

Distributed Mixture-of-Experts implementation using NVSHMEM for GPU-resident, non-blocking communication.

## Quick Start

```bash
# 1. Generate test data
python3 src/reference/generate_all_tests.py

# 2. Run CUDA implementation (default: v4)
./run.sh <num_gpus>
./run.sh 2                                           # v4 on 2 GPUs
./run.sh 2 src/cuda_impl/flashdmoe_rewrite.cu        # rewrite on 2 GPUs

# 3. Benchmark PyTorch reference (single-GPU baseline)
cd src/reference && python3 benchmark.py --gpu        # GPU
cd src/reference && python3 benchmark.py              # CPU
```

## Performance Results

Tested on Modal A100-40GB GPUs with `moe_large` configuration (32,768 tokens, 64 experts, top-6).

### FlashDMoE CUDA vs PyTorch Reference

| Implementation                        | Device  | Time (ms)          | Throughput (tok/s) | Speedup  |
| ------------------------------------- | ------- | ------------------ | ------------------ | -------- |
| PyTorch Reference (naive loop)        | 1× A100 | _run benchmark.py_ | _baseline_         | 1.0×     |
| FlashDMoE v4 (symmetric tensor)       | 2× A100 | 3,750              | 8,736              | _vs ref_ |
| FlashDMoE rewrite (persistent kernel) | 2× A100 | _run_              | _run_              | _vs ref_ |

> **To fill in reference numbers:** `cd src/reference && python3 benchmark.py --config large --gpu`

### CUDA Version Comparison (2× A100, 32K tokens)

| Version                  | Architecture                     | Communication                    | Expert Compute                           | Status        |
| ------------------------ | -------------------------------- | -------------------------------- | ---------------------------------------- | ------------- |
| v1 (baseline)            | Separate kernels                 | CPU-side packing + NVSHMEM put   | Per-expert kernel launches               | ✓ Correct     |
| v2 (fused)               | Device helpers, fused router     | CPU-side packing                 | Single kernel, 1 block/expert            | ✓ Correct     |
| v3 (symmetric)           | Symmetric tensor Tφ              | GPU-side dispatch + flag polling | 1 block/expert                           | ✓ Correct     |
| **v4 (current)**         | Symmetric tensor Tφ + scratchpad | GPU dispatch + Tφ-aware polling  | Fused kernel, per-expert scratchpad      | **✓ Correct** |
| **rewrite (persistent)** | Work-stealing persistent kernel  | Same as v4                       | 32 processor blocks, atomic work counter | **✓ Fixed**   |

## Architecture

### FlashDMoE Paper Implementation

Based on [FlashDMoE (2024)](https://arxiv.org/abs/2501.02221) - GPU-resident distributed MoE with non-blocking communication.

**Key components:**

1. **Symmetric Tensor Tφ** (`[P][R][B][E][C][H]`): NVSHMEM-allocated memory layout enabling direct GPU-to-GPU writes without CPU involvement. Each GPU writes to its own buffer slice to prevent collisions.

2. **Routing Table Tφ**: Maps `(dest_rank, local_expert, slot) → (global_token_id, weight)`. Built via atomic slot allocation on GPU.

3. **Three-phase communication:**
   - **Dispatch**: GPU kernel writes tokens + metadata to remote symmetric memory via `nvshmem_float_p`, sets per-slot flags
   - **Poll**: Receiver GPU polls flags (`atomicAdd` on `volatile int*`), copies data on arrival
   - **Return**: Weighted expert outputs sent back via same symmetric path

4. **Expert processing (v4)**: Single fused kernel with 1 block per expert. Per-expert scratchpad with aligned workspace for `[token_indices][count][input][output][gate][up][hidden]`. K-dimension 4× unrolled register tiling for matmul.

5. **Expert processing (rewrite)**: Work-stealing persistent kernel. 32 processor blocks atomically claim tokens via shared counter. Each block runs full MLP (GATE→UP→SwiGLU→DOWN) in shared memory per token.

6. **DeepSeek-V3 routing**: Sigmoid → group scoring (top-2 per group) → top-K group selection → top-K expert selection within groups → weight normalization.

## Test Configurations

| Test         | Tokens  | Experts | Dim | Intermediate | Top-K | Purpose               |
| ------------ | ------- | ------- | --- | ------------ | ----- | --------------------- |
| `moe_small`  | 8       | 16      | 128 | 256          | 2     | Quick validation      |
| `moe_medium` | 4,096   | 64      | 256 | 512          | 6     | Debugging scale       |
| `moe_large`  | 32,768  | 64      | 256 | 512          | 6     | Realistic scale       |
| `moe_xlarge` | 524,288 | 64      | 256 | 512          | 6     | Performance benchmark |

**To switch tests:** Edit the `test_dir` variable in `src/cuda_impl/flashdmoe_deepseek.cu`:

```cpp
const char* test_dir = "tests/moe_large";   // For performance tests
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

Then run:

```bash
python3 src/reference/generate_all_tests.py
```

## Sample Output

```
DeepSeek MoE with NVSHMEM Test
===============================
Test directory: tests/moe_large
World size: 2 GPUs

Config: tokens=32768, dim=256, inter=512, experts=64, top_k=6, group=8, topk_group=4

✓ Symmetric tensor ready

✓ Gate weights loaded

✓ Expert weights loaded
✓ All weights loaded

Running MoE forward...

Data parallelism: 16384 tokens per GPU (total 32768)
✓ Router complete
✓ Token counts: sending 98304, receiving 98145
✓ Tokens packed

✓ All-to-All complete

  First expert (ID 0): processing 2978 tokens
    Input (first token, first 5 dims): -0.02295909 0.23097129 0.04320708 0.46579933 -0.04107068
    Output (first token, first 5 dims): 0.01851347 -0.00342478 0.11937998 0.21675490 -0.01658508
    Token info: token_idx=0, expert_id=6, weight=0.18058810
✓ Expert processing complete

  Reorganization - items to send back:
    To rank 0: 49061 items
    To rank 1: 49084 items
    Total: 98145 (should equal total_recv=98145)
✓ Results reorganized

  Return communication - expected to receive:
    From rank 0: 49061 items (offset 0)
    From rank 1: 49243 items (offset 49061)
    Total: 98304 (should equal local_num_tokens * top_k = 98304)
✓ Return communication complete
  Valid items received: 98304 (expected 98304)
  First token contribution counts: 6 6 6 6 6 6 6 6 6 6 (expected: all 6)
✓ Routed experts accumulated

Shared expert output (token 0, first 5 dims): 0.13286303 -0.04227248 -0.02631921 0.13438293 -0.01979975
Expected shared output: 0.13286313 -0.04227249 -0.02631923 0.13438289 -0.01979966
✓ Shared expert added

After adding shared (token 0, first 5 dims): 0.13350990 0.00573746 -0.07962064 0.14109389 -0.08270960
Expected final output: 0.13350998 0.00573742 -0.07962069 0.14109387 -0.08270950
✓ AllGather complete

Final output after AllGather:
  Token 0 (first 5 dims): 0.13350990 0.00573746 -0.07962064 0.14109389 -0.08270960
  Token 16384 (first 5 dims): 0.05811175 0.09635516 0.13026054 0.16816032 0.16131395
  Expected token 0: 0.13350998 0.00573742 -0.07962069 0.14109387 -0.08270950

Time: 3780.543 ms
Throughput: 8668 tokens/sec

================================
  MoE FORWARD COMPLETE
================================
Validating results:
First 5 expected: 0.133510 0.005737 -0.079621 0.141094 -0.082709
First 5 computed: 0.133510 0.005737 -0.079621 0.141094 -0.082710

Max error: 0.00000066

Worst error location:
  Token 13043, dimension 40
  Computed: -0.70259386
  Expected: -0.70259321
  Error: 0.00000066

✓ PASS: MoE matches PyTorch reference!
```
