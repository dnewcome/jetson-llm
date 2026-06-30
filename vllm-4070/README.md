# RTX 4070 / vLLM

vLLM serving Qwen2.5-3B-Instruct on an RTX 4070, OpenAI-compatible API on `127.0.0.1:8000`.
Off-Jetson baseline for the rest of this repo.

```bash
./serve.sh                       # Qwen2.5-3B, 32k context, bf16 KV cache
KV_DTYPE=fp8 ./serve.sh          # halves KV cache (first run JIT-compiles flashinfer)
./test.py "What is the capital of France?"
./benchmark.py                   # TTFT + decode tok/s at varying prompt lengths
```

Env vars: `MODEL`, `MAX_LEN`, `GPU_UTIL`, `KV_DTYPE`, `HOST`, `PORT`. Model weights live
in `~/.cache/huggingface/hub/`.

- **FP8 KV cache** (Qwen2.5-3B): ~131k-token KV capacity, ~50% more KV blocks than bf16 at
  similar latency (~30ms TTFT, ~70 tok/s). Needs `nvcc` (flashinfer JIT-compiles on first use).
- See `../scripts/memprobe.cu` for the CUDA contiguous-allocation probe used to debunk the
  Jetson "8GB ceiling" myth (`nvcc -arch=sm_72 -o memprobe memprobe.cu`).
