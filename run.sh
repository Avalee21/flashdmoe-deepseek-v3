#!/bin/bash

set -Eeuo pipefail

SOURCE_FILE=${2:-src/cuda_impl/flashdmoe_deepseek.cu}

if [ ! -f "$SOURCE_FILE" ]; then
  echo "Error: Source file '$SOURCE_FILE' not found"
  exit 1
fi

mkdir -p bin
rm -f bin/main.cu 

cp "$SOURCE_FILE" bin/main.cu
cp src/cuda_impl/nvshmem_setup.cuh bin/

echo "Running $SOURCE_FILE..."

modal run runner.py --code-path /workspace/bin/main.cu