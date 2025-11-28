#!/bin/bash

set -Eeuo pipefail

# Usage: ./run.sh <gpu_count> [source_file]

GPU_COUNT=${1:-2}
SOURCE_FILE=${2:-src/cuda_impl/minimal_nvshmem_test.cu}

# Check that GPU count is valid
if ! [[ "$GPU_COUNT" =~ ^[1-8]$ ]]; then
  echo "Error: GPU count must be between 1 and 8"
  echo "Usage: $0 <gpu_count> [source_file]"
  exit 1
fi

# Check that source file exists
if [ ! -f "$SOURCE_FILE" ]; then
  echo "Error: Source file '$SOURCE_FILE' not found"
  exit 1
fi

# Prepare the files (copy to bin)
mkdir -p bin
rm -f bin/main.cu 

# Copy main source file
cp "$SOURCE_FILE" bin/main.cu
cp src/cuda_impl/nvshmem_setup.cuh bin/

echo "Running $SOURCE_FILE with $GPU_COUNT GPU(s)..."

modal run ../../scripts/modal_mpi_gpu_nvshmem.py::compile_and_run_cuda_${GPU_COUNT} \
    --code-path week_11/FlashDMoE_DeepSeek/bin/main.cu