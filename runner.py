import modal

NVSHMEM_VERSION = "3.4.5-0"
NVSHMEM_PREFIX = "/opt/nvshmem"

image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/pytorch:25.06-py3"
    )
    .apt_install(
        [
            "wget",
            "build-essential",
            "cmake",
            "libhwloc-dev",
            "libnuma-dev",
            "openmpi-bin",
            "openmpi-common",
            "libopenmpi-dev"
        ]
    )
    .run_commands(
        [
            (
                "set -eux; "
                "cd /tmp && "
                f"wget -O nvshmem-{NVSHMEM_VERSION}.tar.gz "
                f"https://github.com/NVIDIA/nvshmem/archive/refs/tags/v{NVSHMEM_VERSION}.tar.gz && "
                f"tar xvf nvshmem-{NVSHMEM_VERSION}.tar.gz && "
                f"cd nvshmem-{NVSHMEM_VERSION} && "
                # disable IBRC/UCX via env so IB (verbs.h) is never needed
                "export CUDA_HOME=/usr/local/cuda "
                "NVSHMEM_IBRC_SUPPORT=0 "
                "NVSHMEM_UCX_SUPPORT=0; "
                # configure
                "cmake -S . -B build "
                f"-DCMAKE_BUILD_TYPE=Release "
                f"-DCMAKE_INSTALL_PREFIX={NVSHMEM_PREFIX} "
                f"-DNVSHMEM_PREFIX={NVSHMEM_PREFIX} "
                f"-DNVSHMEM_MPI_SUPPORT=1 "
                f"-DNVSHMEM_SHMEM_SUPPORT=0 "
                f"-DNVSHMEM_UCX_SUPPORT=0 "
                f"-DNVSHMEM_LIBFABRIC_SUPPORT=0 "
                f"-DNVSHMEM_IBRC_SUPPORT=0 "
                f"-DNVSHMEM_BUILD_TESTS=0 "
                f"-DNVSHMEM_BUILD_EXAMPLES=0 "
                f"-DNVSHMEM_BUILD_PACKAGES=0 "
                f"-DNVSHMEM_BUILD_PYTHON_LIB=OFF "
                f"-DCUDA_ARCHITECTURES=80 && "
                # build and install
                "cmake --build build -j && "
                "cmake --install build"
            ),
        ]
    )
    .pip_install(["triton", "nvshmem4py-cu12", "cuda-core[cu12]", "colorama"])
    .add_local_dir(".", remote_path="/workspace")
)

app = modal.App("nvshmem2")


@app.function(gpu="A100-40GB:1", image=image, timeout=600)
def run_1(code_path: str):
    _run_nvshmem(code_path, 1)

@app.function(gpu="A100-40GB:1", image=image, timeout=600)
def run_1_bench(code_path: str, tokens: int = 32768, dim: int = 1024,
                inter: int = 2816, experts: int = 64, topk: int = 6,
                ngroup: int = 8, topkgroup: int = 4):
    """Benchmark at realistic dimensions on 1 GPU (scaling baseline)."""
    import os
    os.environ["BENCHMARK_MODE"] = "1"
    os.environ["BM_TOKENS"] = str(tokens)
    os.environ["BM_DIM"] = str(dim)
    os.environ["BM_INTER"] = str(inter)
    os.environ["BM_EXPERTS"] = str(experts)
    os.environ["BM_TOPK"] = str(topk)
    os.environ["BM_NGROUP"] = str(ngroup)
    os.environ["BM_TOPKGROUP"] = str(topkgroup)
    os.environ["NVSHMEM_SYMMETRIC_SIZE"] = str(14 * 1024**3)  # 14 GB
    _run_nvshmem(code_path, 1)

@app.function(gpu="A100-40GB:2", image=image, timeout=600)
def run_2(code_path: str):
    _run_nvshmem(code_path, 2)

@app.function(gpu="A100-40GB:2", image=image, timeout=600)
def run_2_bench(code_path: str, tokens: int = 32768, dim: int = 1024,
                inter: int = 2816, experts: int = 64, topk: int = 6,
                ngroup: int = 8, topkgroup: int = 4):
    """Benchmark at realistic dimensions with cuRAND weights."""
    import os
    os.environ["BENCHMARK_MODE"] = "1"
    os.environ["BM_TOKENS"] = str(tokens)
    os.environ["BM_DIM"] = str(dim)
    os.environ["BM_INTER"] = str(inter)
    os.environ["BM_EXPERTS"] = str(experts)
    os.environ["BM_TOPK"] = str(topk)
    os.environ["BM_NGROUP"] = str(ngroup)
    os.environ["BM_TOPKGROUP"] = str(topkgroup)
    # Need larger symmetric heap for big dimensions
    os.environ["NVSHMEM_SYMMETRIC_SIZE"] = str(14 * 1024**3)  # 14 GB
    _run_nvshmem(code_path, 2)

@app.function(gpu="A100-40GB:4", image=image, timeout=600)
def run_4(code_path: str):
    _run_nvshmem(code_path, 4)

@app.function(gpu="A100-40GB:4", image=image, timeout=600)
def run_4_bench(code_path: str, tokens: int = 32768, dim: int = 1024,
                inter: int = 2816, experts: int = 64, topk: int = 6,
                ngroup: int = 8, topkgroup: int = 4):
    """Benchmark at realistic dimensions on 4 GPUs."""
    import os
    os.environ["BENCHMARK_MODE"] = "1"
    os.environ["BM_TOKENS"] = str(tokens)
    os.environ["BM_DIM"] = str(dim)
    os.environ["BM_INTER"] = str(inter)
    os.environ["BM_EXPERTS"] = str(experts)
    os.environ["BM_TOPK"] = str(topk)
    os.environ["BM_NGROUP"] = str(ngroup)
    os.environ["BM_TOPKGROUP"] = str(topkgroup)
    os.environ["NVSHMEM_SYMMETRIC_SIZE"] = str(14 * 1024**3)  # 14 GB
    _run_nvshmem(code_path, 4)

@app.function(gpu="A100-40GB:8", image=image, timeout=600)
def run_8(code_path: str):
    _run_nvshmem(code_path, 8)

@app.function(gpu="A100-40GB:8", image=image, timeout=600)
def run_8_bench(code_path: str, tokens: int = 32768, dim: int = 1024,
                inter: int = 2816, experts: int = 64, topk: int = 6,
                ngroup: int = 8, topkgroup: int = 4):
    """Benchmark at realistic dimensions on 8 GPUs."""
    import os
    os.environ["BENCHMARK_MODE"] = "1"
    os.environ["BM_TOKENS"] = str(tokens)
    os.environ["BM_DIM"] = str(dim)
    os.environ["BM_INTER"] = str(inter)
    os.environ["BM_EXPERTS"] = str(experts)
    os.environ["BM_TOPK"] = str(topk)
    os.environ["BM_NGROUP"] = str(ngroup)
    os.environ["BM_TOPKGROUP"] = str(topkgroup)
    os.environ["NVSHMEM_SYMMETRIC_SIZE"] = str(14 * 1024**3)  # 14 GB
    _run_nvshmem(code_path, 8)

# ============================================================================
# Weak scaling on A100-80GB: tokens_per_gpu held constant, total = tpg * N
# ============================================================================

def _bench_env(tokens: int, dim: int, inter: int, experts: int, topk: int,
               ngroup: int, topkgroup: int, sym_size_gb: int):
    import os
    os.environ["BENCHMARK_MODE"] = "1"
    os.environ["BM_TOKENS"] = str(tokens)
    os.environ["BM_DIM"] = str(dim)
    os.environ["BM_INTER"] = str(inter)
    os.environ["BM_EXPERTS"] = str(experts)
    os.environ["BM_TOPK"] = str(topk)
    os.environ["BM_NGROUP"] = str(ngroup)
    os.environ["BM_TOPKGROUP"] = str(topkgroup)
    os.environ["NVSHMEM_SYMMETRIC_SIZE"] = str(sym_size_gb * 1024**3)

@app.function(gpu="A100-80GB:1", image=image, timeout=900)
def run_1_weak(code_path: str, tokens_per_gpu: int = 32768, dim: int = 1024,
               inter: int = 2816, experts: int = 64, topk: int = 6,
               ngroup: int = 8, topkgroup: int = 4):
    """Weak-scaling baseline: 1 GPU at tokens_per_gpu."""
    _bench_env(tokens_per_gpu * 1, dim, inter, experts, topk, ngroup, topkgroup, 60)
    _run_nvshmem(code_path, 1)

@app.function(gpu="A100-80GB:2", image=image, timeout=900)
def run_2_weak(code_path: str, tokens_per_gpu: int = 32768, dim: int = 1024,
               inter: int = 2816, experts: int = 64, topk: int = 6,
               ngroup: int = 8, topkgroup: int = 4):
    """Weak-scaling: 2 GPUs at tokens_per_gpu each (total = 2 * tpg)."""
    _bench_env(tokens_per_gpu * 2, dim, inter, experts, topk, ngroup, topkgroup, 60)
    _run_nvshmem(code_path, 2)

@app.function(gpu="A100-80GB:4", image=image, timeout=900)
def run_4_weak(code_path: str, tokens_per_gpu: int = 32768, dim: int = 1024,
               inter: int = 2816, experts: int = 64, topk: int = 6,
               ngroup: int = 8, topkgroup: int = 4):
    """Weak-scaling: 4 GPUs at tokens_per_gpu each (total = 4 * tpg)."""
    _bench_env(tokens_per_gpu * 4, dim, inter, experts, topk, ngroup, topkgroup, 60)
    _run_nvshmem(code_path, 4)

@app.function(gpu="A100-80GB:8", image=image, timeout=900)
def run_8_weak(code_path: str, tokens_per_gpu: int = 32768, dim: int = 1024,
               inter: int = 2816, experts: int = 64, topk: int = 6,
               ngroup: int = 8, topkgroup: int = 4):
    """Weak-scaling: 8 GPUs at tokens_per_gpu each (total = 8 * tpg)."""
    _bench_env(tokens_per_gpu * 8, dim, inter, experts, topk, ngroup, topkgroup, 60)
    _run_nvshmem(code_path, 8)

@app.function(gpu="A100-40GB:1", image=image, timeout=600)
def run_benchmark(config: str = "all"):
    """Run PyTorch reference benchmark on A100 GPU."""
    import subprocess
    import os
    import sys

    os.chdir("/workspace/src/reference")

    # The hpcx libucc.so.1 needs libucs symbols that only exist in the
    # matching hpcx UCX build. PyTorch links libucc.so.1 at load time.
    # Fix: ensure hpcx ucx/lib is BEFORE any other UCX in LD_LIBRARY_PATH
    # so the symbol versions match.
    env = dict(os.environ)
    hpcx_ucx = "/opt/hpcx/ucx/lib"
    hpcx_ucc = "/opt/hpcx/ucc/lib"
    ld_path = env.get("LD_LIBRARY_PATH", "")
    # Remove all hpcx entries first, then prepend them in correct order
    parts = [p for p in ld_path.split(":") if p and "hpcx" not in p]
    env["LD_LIBRARY_PATH"] = ":".join([hpcx_ucx, hpcx_ucc] + parts)

    cmd = ["python3", "benchmark.py", "--gpu", "--config", config]
    print(f"Running: {' '.join(cmd)}")
    print(f"LD_LIBRARY_PATH starts with: {env['LD_LIBRARY_PATH'][:120]}...")
    subprocess.run(cmd, check=True, env=env)

def _run_nvshmem(code_path: str, ndevices: int):
    import os
    import subprocess
    import threading
    import sys

    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")
    
    from monitor_gpu import monitor_gpu_utilization

    monitor_thread = threading.Thread(target=monitor_gpu_utilization, args=(5,), daemon=True)
    monitor_thread.start()

    nvshmem_home = os.environ.get("NVSHMEM_HOME", NVSHMEM_PREFIX)

    os.environ["NVSHMEM_HOME"] = nvshmem_home
    os.environ["LD_LIBRARY_PATH"] = (
        f"{nvshmem_home}/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
    )
    os.environ["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    os.environ["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"  # often needed too
    os.environ["PMIX_MCA_gds"] = "hash"
    os.environ["OMPI_MCA_btl_vader_single_copy_mechanism"] = "none"
    os.environ["C10D_ENABLE_UCC_BACKEND"] = "0"
    os.environ["TORCH_UCC_DISABLE"] = "1"
    os.environ["NVSHMEM_DISABLE_CUDA_VMM"] = "1"
    os.environ.setdefault("NVSHMEM_SYMMETRIC_SIZE", str(8 * 1024 * 1024 * 1024))  # 8 GB default
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(ndevices))

    old_ld = os.environ.get("LD_LIBRARY_PATH", "")
    hpcx_prefix = "/opt/hpcx/ucx/lib:/opt/hpcx/ucc/lib"
    if old_ld:
        new_ld = f"{hpcx_prefix}:{old_ld}"
    else:
        new_ld = hpcx_prefix
    os.environ["LD_LIBRARY_PATH"] = new_ld


    if ".cu" in code_path:
        compile_cmd = [
            "nvcc",
            "-rdc=true",
            "-ccbin",
            "mpicxx",
            "-arch=sm_80",  # A100
            "-I",
            f"{nvshmem_home}/include",
            code_path,
            "-o",
            "output",
            "-L",
            f"{nvshmem_home}/lib",
            "-lnvshmem_host",
            "-lnvshmem_device",
            "-lcudart",
            "-lcuda",
            "-lnvidia-ml",
            "-lcublas",
            "-lcurand",
        ]

        print("Compile command:")
        print(" ".join(compile_cmd))

        subprocess.run(compile_cmd, check=True)
        run_cmd = [
            "mpirun",
            "-mca", "btl_vader_single_copy_mechanism", "none",
            "-np", str(ndevices), 
            "./output",
        ]

        print("Run command:")
        print(" ".join(run_cmd))
        subprocess.run(run_cmd, check=True)
    elif ".py" in code_path:
        subprocess.run(["torchrun", "--nproc-per-node", str(ndevices), "torch_triton_interop.py"], check=True)
    else:
        exit(1)