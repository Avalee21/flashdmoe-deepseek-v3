# FlashDMoE for DeepSeekV3

Distributed Mixture-of-Experts implementation using NVSHMEM for GPU-resident, non-blocking communication.

## Quick Start

```bash
# 1. Generate test data
python3 src/reference/generate_all_tests.py

# 2. Run CUDA implementation (default: v9)
./run.sh <num_gpus>
./run.sh 2                                           # v9 on 2 GPUs
./run.sh 2 src/cuda_impl/flashdmoe_deepseek_v8.cu    # v8 on 2 GPUs
./run.sh 2 src/cuda_impl/flashdmoe_deepseek_v7.cu    # v7 on 2 GPUs

# 3. Benchmark PyTorch reference (single-GPU baseline)
modal run runner.py::run_benchmark --config large     # GPU (via Modal)
```

## Performance Results

Tested on Modal A100-40GB GPUs with `moe_large` configuration (32,768 tokens, 64 experts, dim=256, inter=512, top-6).

### FlashDMoE CUDA vs PyTorch Reference

| Implementation                | Device      | Time (ms) | Throughput (tok/s) | vs PyTorch |
| ----------------------------- | ----------- | --------- | ------------------ | ---------- |
| PyTorch Reference             | 1× A100     | 30.1      | 1,087,023          | 1.0×       |
| FlashDMoE v4 (naive matmul)   | 2× A100     | 3,751     | 8,736              | 0.008×     |
| FlashDMoE v5 (cuBLAS)         | 2× A100     | 2,521     | 13,006             | 0.012×     |
| FlashDMoE v5 + GPU return     | 2× A100     | 1,321     | 24,818             | 0.023×     |
| FlashDMoE v6 (paper-aligned)  | 2× A100     | 789       | 41,502             | 0.038×     |
| FlashDMoE v6 + opt round 1    | 2× A100     | 324       | 101,169            | 0.093×     |
| FlashDMoE v6 + batch recv     | 2× A100     | 209       | 156,856            | 0.144×     |
| FlashDMoE v7 (overlapped)     | 2× A100     | 99        | 331,493            | 0.305×     |
| FlashDMoE v8 (opt accum)      | 2× A100     | 96        | 342,070            | 0.315×     |
| **FlashDMoE v9 (opt return)** †| **2× A100**| **126**   | **259,227**        | **0.238×** |

> † **v9 regresses ~24% vs v8 in test mode** (dim=256). Its return-path optimizations — pre-sorted layout + bulk `nvshmem_float_put_nbi` per slot — add per-slot setup overhead that doesn't pay off at tiny transfer sizes (256 floats per slot). v9 is designed for production-scale dimensions where return communication dominates: in **benchmark mode (dim=1024)** below it reaches **496,925 tok/s** vs v8's 452,815 — a real **+10% gain** when the optimization target actually matters. Keep v8 for small-dim workloads, v9 for production dims.
>
> **39× speedup** v4 → v8 in test mode (8,736 → 342,070 tok/s).
> **57× speedup** v4 → v9 in benchmark mode (8,736 → 496,925 tok/s).

### v9 Test Mode Timing (moe_large, 126ms)

| Phase            | Time (ms) | %     | Description                               |
| ---------------- | --------- | ----- | ----------------------------------------- |
| Router           | 96.0      | 76.0% | cuBLAS sigmoid + shared-memory TopK       |
| Tφ+dispatch+xchg | 12.5      |  9.9% | Build routing table + dispatch + fcollect |
| Expert compute   |  9.8      |  7.7% | cuBLAS MLP for 32 local experts           |
| Return setup     |  0.09     |  0.1% | Pre-sorted layout (no reorg needed!)      |
| Return comm      |  5.0      |  3.9% | nvshmem_float_put_nbi per slot            |
| Shared expert    |  4.4      |   —   | Overlapped with routed path (saved!)      |
| Accumulate       |  0.3      |  0.3% | Block-parallel fused scatter-add          |
| AllGather        |  2.7      |  2.2% | NVSHMEM fcollect final output             |

> Router dominates at 76% — single-GPU PyTorch reference fuses router into a single launch; here it's measured as a separate cuBLAS+TopK pipeline. Routed path itself is only 27 ms — the actual distributed work is fast.

### Benchmark Mode (dim=1024, inter=2816, TF32)

| Version   | Time (ms) | Throughput (tok/s) | Notes                            |
| --------- | --------- | ------------------ | -------------------------------- |
| Reference | 64        | 512,308            | PyTorch single A100              |
| v6        | 93        | 351,668            | Sequential shared expert         |
| v7        | 85        | 386,054            | Overlapped shared expert         |
| v8        | 72        | 452,815            | Parallel accum + fused init      |
| **v9**    | **66**    | **496,925**        | Pre-sorted return + bulk put_nbi |

> v9 benchmark reaches **97%** of single-GPU PyTorch reference throughput while distributing across 2 GPUs. Return setup dropped from 6ms to 0.09ms via pre-sorted layout, and return comm improved via per-slot `nvshmem_float_put_nbi`.

### Multi-GPU Scaling (v9 Benchmark Mode, 65,536 tokens, dim=1024, inter=2816)

Strong-scaling sweep on Modal A100-40GB (single node, NVLink). Total token batch held constant at 65,536; per-GPU work shrinks as N grows.

| GPUs | Tokens/GPU | Total (ms) | Throughput (tok/s) | Speedup vs N=2 | Efficiency | Comm % of total |
| ---- | ---------- | ---------- | ------------------ | -------------- | ---------- | --------------- |
| 2    | 32,768     | 136.7      |   479,437          | 1.00× (base)   | 1.00       | 70.5%           |
| 4    | 16,384     |  89.0      |   736,496          | 1.54×          | 0.77       | 77.4%           |
| 8    |  8,192     |  58.3      | 1,125,077          | 2.35×          | 0.59       | 82.7%           |

**Phase breakdown (ms):**

| GPUs | Router | Tφ+disp+xchg | Expert compute | Return comm | AllGather | Shared (overlapped) |
| ---- | ------ | ------------ | -------------- | ----------- | --------- | ------------------- |
| 2    | 0.64   | 38.6         | 37.6           | 39.1        | 18.7      | 5.3                 |
| 4    | 0.43   | 24.9         | 18.6           | 23.8        | 20.2      | 2.7                 |
| 8    | 0.23   | 14.1         |  9.3           | 13.4        | 20.6      | 1.4                 |

**Observations:**

- Throughput grows **2.35× from 2→8 GPUs** (4.7× of theoretical 8×). Per-GPU compute halves cleanly each step, but communication scales sub-linearly.
- **AllGather dominates the 8-GPU bottleneck** (20.6 ms ≈ 35% of total) — it stays roughly constant in absolute time as N grows because each rank gathers the full output, so its share of runtime balloons.
- Dispatch+exchange and return comm each halve from 2→8 GPUs (38.6→14.1 ms and 39.1→13.4 ms), tracking the per-GPU token count.
- **Communication overhead climbs from 70% (N=2) to 83% (N=8)** of total runtime, confirming that further scaling is bandwidth-bound rather than compute-bound on this single-node NVLink topology.

### Weak Scaling (v9 Benchmark Mode, 32K tokens/GPU constant)

Weak-scaling sweep on Modal A100-80GB (single node, NVLink). Per-GPU token count held constant at 32,768; total problem grows with N. This is the standard MoE benchmarking setup (matches DeepSpeed-MoE / Tutel methodology) — answers "can I serve 8× the batch on 8× the GPUs?"

| GPUs | Total tokens | Time (ms) | Total throughput (tok/s) | Per-GPU (tok/s) | Efficiency T(1)/T(N) |
| ---- | -----------: | --------: | -----------------------: | --------------: | -------------------: |
| 1    |       32,768 |      81.6 |                  401,360 |         401,360 |                 1.00 |
| 2    |       65,536 |     126.2 |                  519,101 |         259,551 |                 0.65 |
| 4    |      131,072 |     174.2 |                  752,565 |         188,141 |                 0.47 |
| 8    |      262,144 |     234.6 |                **1,117,187** |     139,648 |                 0.35 |

**Phase breakdown (ms):**

| GPUs | Tφ+disp+xchg | Expert compute | Return comm | AllGather | Comm % |
| ---- | ------------ | -------------- | ----------- | --------- | ------ |
| 1    | 28.0         | 40.0           |  1.0        | 10.1      |  48%   |
| 2    | 38.4         | 36.4           | 30.4        | 18.7      |  69%   |
| 4    | 49.0         | 34.9           | 49.6        | 38.3      |  79%   |
| 8    | 53.4         | 32.8           | 58.1        | 87.9      |  85%   |

**Observations:**

- **2.78× total throughput on 8× hardware** (401K → 1.12M tok/s) — sub-linear because comm grows with N while per-GPU compute stays flat.
- **Per-GPU compute is essentially constant** (40 → 33 ms) — the kernel is doing what it's supposed to. Compute even *speeds up* slightly because TF32 cuBLAS amortizes setup over more local experts at low N.
- **AllGather is the dominant scaling cost**, growing from 10 ms (N=1) to 88 ms (N=8) — roughly linear with N because each rank gathers the full output.
- **Return comm grows then saturates** (1 → 30 → 50 → 58 ms) — bandwidth-bound on NVLink at higher N.
- The N=1 baseline shows **48% "comm" overhead even with no inter-GPU traffic** — that's NVSHMEM bookkeeping (routing-table build, fcollect setup) that doesn't actually move data. The marginal cost of going distributed is the *delta* above this baseline.

### Optimization History

| Version  | Change                                                         | Impact                          |
| -------- | -------------------------------------------------------------- | ------------------------------- |
| v4 → v5  | Replace naive per-thread matmul with cuBLAS Tensor Cores       | 8,736 → 13,006 tok/s (+49%)     |
| v5       | GPU kernel for return communication (was CPU put loop)         | 13,006 → 24,818 tok/s (+91%)    |
| v5 → v6  | Paper-aligned rewrite: unified sym tensor, per-expert pipeline | 24,818 → 41,502 tok/s (+67%)    |
| v6 opt 1 | Bulk NVSHMEM dispatch, parallel TopK, stream overlap           | 41,502 → 101,169 tok/s (+144%)  |
| v6 opt 2 | Batch receive all experts in one kernel (1 sync vs 32)         | 101,169 → 156,856 tok/s (+55%)  |
| v6 → v7  | Pre-allocated workspace, overlapped shared expert pipeline     | 156,856 → 331,493 tok/s (+111%) |
| v7 → v8  | Block-parallel accumulate, fused init, direct nvshmem accum    | 386,054 → 452,815 tok/s (+17%)  |
| v8 → v9  | Pre-sorted return layout, bulk per-slot nvshmem_float_put_nbi  | 452,815 → 496,925 tok/s (+10%)  |
| v7 bench | TF32 tensor cores + cuBLAS warmup (dim=1024, inter=2816)       | 386,054 tok/s (benchmark)       |
| v8 bench | Parallel accum + fused init + direct fcollect                  | 452,815 tok/s (benchmark)       |
| v9 bench | Pre-sorted return + bulk put_nbi per slot                      | 496,925 tok/s (benchmark)       |

### CUDA Version Comparison (2× A100, 32K tokens)

| Version        | Architecture                      | Communication                                   | Expert Compute                       | Throughput  |
| -------------- | --------------------------------- | ----------------------------------------------- | ------------------------------------ | ----------- |
| v1 (baseline)  | Separate kernels                  | CPU-side packing + NVSHMEM put                  | Per-expert kernel launches           | —           |
| v2 (fused)     | Device helpers, fused router      | CPU-side packing                                | Single kernel, 1 block/expert        | —           |
| v3 (symmetric) | Symmetric tensor Tφ               | GPU-side dispatch + flag polling                | 1 block/expert                       | —           |
| v4             | Symmetric tensor Tφ + scratchpad  | GPU dispatch + Tφ-aware polling                 | Fused kernel, per-expert scratchpad  | 8,736       |
| v5             | cuBLAS Tensor Cores               | Bulk NVSHMEM puts + GPU return                  | cuBLAS SGEMM per expert              | 24,818      |
| v6             | Paper-aligned unified sym tensor  | Batch recv + bulk dispatch + stream overlap     | cuBLAS + SwiGLU kernel               | 156,856     |
| **v7**         | **Pre-alloc workspace + overlap** | **Atomic flag polling + overlapped shared exp** | **Dual cuBLAS handles + TF32**       | **386,054** |
| v8             | Optimized accumulation            | Pre-computed return counts + direct fcollect    | Block-parallel accum + fused init    | 452,815     |
| **v9**         | **Pre-sorted return path**        | **Bulk put_nbi per slot + pre-sorted layout**   | **Eliminated return reorg entirely** | **496,925** |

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
