#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
MAX_LEN="${MAX_LEN:-32768}"
GPU_UTIL="${GPU_UTIL:-0.85}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
KV_DTYPE="${KV_DTYPE:-auto}"  # set to "fp8" to halve KV cache (needs nvcc; first run JIT-compiles)

exec vllm serve "$MODEL" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --kv-cache-dtype "$KV_DTYPE" \
  --host "$HOST" \
  --port "$PORT"
