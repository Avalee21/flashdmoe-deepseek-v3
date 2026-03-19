#!/bin/bash

set -Eeuo pipefail

NGPUS=${1:-2}
SOURCE_FILE=${2:-src/cuda_impl/flashdmoe_deepseek_v6.cu}

if [ ! -f "$SOURCE_FILE" ]; then
  echo "Error: Source file '$SOURCE_FILE' not found"
  exit 1
fi

if [[ ! "$NGPUS" =~ ^[1-8]$ ]]; then
  echo "Error: NGPUS must be between 1 and 8"
  exit 1
fi

mkdir -p bin
rm -f bin/main.cu 

cp "$SOURCE_FILE" bin/main.cu
cp src/cuda_impl/nvshmem_setup.cuh bin/

echo "Running $SOURCE_FILE with $NGPUS GPUs..."

if [ "${BENCH:-}" = "1" ]; then
  echo "BENCHMARK MODE: dim=${DIM:-1024} inter=${INTER:-2816} tokens=${TOKENS:-32768}"
  modal run runner.py::run_${NGPUS}_bench \
    --code-path /workspace/bin/main.cu \
    ${DIM:+--dim "$DIM"} ${INTER:+--inter "$INTER"} ${TOKENS:+--tokens "$TOKENS"}
else
  modal run runner.py::run_${NGPUS} --code-path /workspace/bin/main.cu
fi