"""
benchmark.py - Measure PyTorch reference MoE throughput for comparison with CUDA implementation.

Runs the same DeepSeekV3MoE forward pass used by generate_all_tests.py and reports:
  - Wall-clock time (ms)
  - Throughput (tokens/sec)

Usage:
    python3 src/reference/benchmark.py              # Run all configs
    python3 src/reference/benchmark.py --config large   # Single config
    python3 src/reference/benchmark.py --gpu        # Use CUDA if available
"""

import argparse
import time
import torch
from reference_components import DeepseekV3Config, DeepseekV3MoE

# Reproducibility
WEIGHT_SEED = 42
INPUT_SEED = 123

CONFIGS = {
    "small": dict(
        hidden_size=128, moe_intermediate_size=256,
        n_routed_experts=16, n_shared_experts=1,
        num_experts_per_tok=2, n_group=4, topk_group=2,
        batch_size=2, seq_len=4,
    ),
    "medium": dict(
        hidden_size=256, moe_intermediate_size=512,
        n_routed_experts=64, n_shared_experts=1,
        num_experts_per_tok=6, n_group=8, topk_group=4,
        batch_size=64, seq_len=64,
    ),
    "large": dict(
        hidden_size=256, moe_intermediate_size=512,
        n_routed_experts=64, n_shared_experts=1,
        num_experts_per_tok=6, n_group=8, topk_group=4,
        batch_size=512, seq_len=64,
    ),
    "xlarge": dict(
        hidden_size=256, moe_intermediate_size=512,
        n_routed_experts=64, n_shared_experts=1,
        num_experts_per_tok=6, n_group=8, topk_group=4,
        batch_size=512, seq_len=256,
    ),
    "realistic": dict(
        hidden_size=1024, moe_intermediate_size=2816,
        n_routed_experts=64, n_shared_experts=1,
        num_experts_per_tok=6, n_group=8, topk_group=4,
        batch_size=512, seq_len=64,
    ),
}


def benchmark_config(name, cfg, device="cpu", warmup=2, repeats=5):
    batch_size = cfg.pop("batch_size")
    seq_len = cfg.pop("seq_len")
    num_tokens = batch_size * seq_len

    config = DeepseekV3Config(**cfg)

    torch.manual_seed(WEIGHT_SEED)
    moe = DeepseekV3MoE(config).float().to(device)

    torch.manual_seed(INPUT_SEED)
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = moe(hidden_states)
            if device != "cpu":
                torch.cuda.synchronize()

    # Timed runs
    times = []
    with torch.no_grad():
        for _ in range(repeats):
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = moe(hidden_states)
            if device != "cpu":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)  # ms

    avg_ms = sum(times) / len(times)
    min_ms = min(times)
    throughput_avg = (num_tokens / avg_ms) * 1000.0
    throughput_best = (num_tokens / min_ms) * 1000.0

    # Restore for potential reuse
    cfg["batch_size"] = batch_size
    cfg["seq_len"] = seq_len

    return {
        "name": name,
        "tokens": num_tokens,
        "experts": config.n_routed_experts,
        "top_k": config.num_experts_per_tok,
        "dim": config.hidden_size,
        "inter_dim": config.moe_intermediate_size,
        "device": device,
        "avg_ms": avg_ms,
        "min_ms": min_ms,
        "throughput_avg": throughput_avg,
        "throughput_best": throughput_best,
        "times": times,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch reference MoE")
    parser.add_argument("--config", choices=list(CONFIGS.keys()) + ["all"], default="all")
    parser.add_argument("--gpu", action="store_true", help="Use CUDA GPU")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"

    configs_to_run = list(CONFIGS.keys()) if args.config == "all" else [args.config]

    print("=" * 72)
    print("DeepSeek-V3 MoE Reference Benchmark")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else ""))
    print(f"Warmup: {args.warmup}  Repeats: {args.repeats}")
    print("=" * 72)

    results = []
    for name in configs_to_run:
        cfg = {k: v for k, v in CONFIGS[name].items()}  # copy
        print(f"\n{'─'*72}")
        print(f"Config: {name}  ({cfg['batch_size']*cfg['seq_len']} tokens, "
              f"{cfg['n_routed_experts']} experts, top-{cfg['num_experts_per_tok']})")
        print(f"{'─'*72}")

        r = benchmark_config(name, cfg, device=device,
                             warmup=args.warmup, repeats=args.repeats)
        results.append(r)

        print(f"  Avg time:       {r['avg_ms']:>10.2f} ms")
        print(f"  Best time:      {r['min_ms']:>10.2f} ms")
        print(f"  Avg throughput:  {r['throughput_avg']:>10,.0f} tokens/sec")
        print(f"  Best throughput: {r['throughput_best']:>10,.0f} tokens/sec")
        print(f"  Runs (ms):      {', '.join(f'{t:.1f}' for t in r['times'])}")

    # Summary table
    print(f"\n{'=' * 72}")
    print("SUMMARY")
    print(f"{'=' * 72}")
    print(f"{'Config':<10} {'Tokens':>8} {'Experts':>8} {'Device':<6} "
          f"{'Avg(ms)':>10} {'Throughput':>14}")
    print(f"{'─'*10} {'─'*8} {'─'*8} {'─'*6} {'─'*10} {'─'*14}")
    for r in results:
        print(f"{r['name']:<10} {r['tokens']:>8,} {r['experts']:>8} {r['device']:<6} "
              f"{r['avg_ms']:>10.1f} {r['throughput_avg']:>11,.0f} tok/s")

    print(f"\nFor comparison with FlashDMoE CUDA:")
    print(f"  Run: ./run.sh <num_gpus> src/cuda_impl/flashdmoe_deepseek_v4.cu")


if __name__ == "__main__":
    main()
