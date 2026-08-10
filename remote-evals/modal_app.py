"""
remote-evals — on-demand rented-GPU evals for jetson-llm, driven from the local box via Modal.

Modal is serverless: each function spins up a GPU on demand, runs, and scales to zero.
There is no instance to forget and no teardown to babysit — you pay only for the seconds a
function actually runs. Model weights live in a persistent Modal Volume so they download
once, not per run. Results come back to the local box and land in remote-evals/results/
next to the Jetson numbers.

Four workloads (see --workload):
  smoke     does the model load in vLLM and generate at all? (cheapest GPU)
  perf      TTFT + decode tok/s across context lengths (same shape as vllm-4070/benchmark.py)
  quality   lm-eval-harness accuracy scores (MMLU, arc, gsm8k, ...) via the vLLM backend
  quantize  load a big BF16 checkpoint on an 80GB GPU, emit a GGUF to bring back to the Jetson

--------------------------------------------------------------------------------------------
Status: authored against Modal's documented API; NOT yet run against a live Modal account here.
Pin the versions below to whatever you standardize on, then `modal run` it. Treat the first
run as the validation.
--------------------------------------------------------------------------------------------

Setup (one time, on the local box):
    pip install modal
    modal setup                       # opens a browser, links your Modal account
    # optional, only for gated/private HF models:
    modal secret create huggingface-secret HF_TOKEN=hf_...

Usage (from the repo root):
    modal run remote-evals/modal_app.py --workload smoke    --model Qwen/Qwen2.5-3B-Instruct
    modal run remote-evals/modal_app.py --workload perf     --model Qwen/Qwen2.5-3B-Instruct --gpu A100-40GB
    modal run remote-evals/modal_app.py --workload quality  --model Qwen/Qwen2.5-3B-Instruct --tasks arc_easy,gsm8k --limit 200
    modal run remote-evals/modal_app.py --workload quantize --model <hf-id> --gpu A100-80GB --gguf-type Q4_K_M
"""
import os
import json
import datetime
from pathlib import Path

import modal

# --------------------------------------------------------------------------------------------
# Pin these for reproducible, comparable eval numbers over time. Bump them deliberately, not
# by accident — an unpinned engine makes two runs' tok/s numbers incomparable.
VLLM_VERSION = "0.26.0"       # adjust to the vLLM you standardize on
LM_EVAL_VERSION = "0.4.12"    # lm-evaluation-harness
LLAMA_CPP_REF = "master"      # pin to a tag/sha for reproducible GGUF conversions
# --------------------------------------------------------------------------------------------

app = modal.App("jetson-llm-evals")

# Persistent weight/artifact cache — models download ONCE, not per run. This is the single
# biggest cost/latency lever: without it every cold start re-pulls tens of GB.
weights = modal.Volume.from_name("jetson-llm-weights", create_if_missing=True)
CACHE = "/cache"                 # volume mount point inside the container
HF_HOME = f"{CACHE}/hf"          # HF cache (weights) lives on the volume
GGUF_DIR = f"{CACHE}/gguf"       # quantized artifacts land here

# Optional HF token for gated/private models. `modal.Secret.from_name` is LAZY — it does not
# fail until the app runs, so a try/except here catches nothing and the app aborts at launch
# with NotFoundError. Instead, only attach the secret when you explicitly ask for it:
#   1) create it once:  modal secret create huggingface-secret HF_TOKEN=hf_...
#   2) opt in per run:   HF_SECRET=1 modal run ... --workload smoke --model <gated-id>
# Public models (including the smoke default) need no token, so the default is no secret.
hf_secrets = [modal.Secret.from_name("huggingface-secret")] if os.environ.get("HF_SECRET") else []

# vLLM image: serves smoke / perf / quality. vLLM pins its own compatible transformers, so
# don't install transformers separately here — let vLLM own it.
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        f"vllm=={VLLM_VERSION}",
        f"lm-eval=={LM_EVAL_VERSION}",   # detects the installed vLLM at runtime
        "hf_transfer",
    )
    # VLLM_USE_FLASHINFER_SAMPLER=0: vLLM 0.26 defaults its sampler to flashinfer, which
    # JIT-compiles a CUDA kernel at warmup and needs `nvcc` — absent from this slim image.
    # Force the native PyTorch top-k/top-p sampler instead (no JIT, same eval numbers).
    .env({"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)

# Quant image: builds llama.cpp's `llama-quantize` and carries the convert deps. The GGUF
# converter is a Python script (no build needed); only the quantizer is compiled.
quant_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential", "cmake")
    .run_commands(
        f"git clone https://github.com/ggml-org/llama.cpp /opt/llama.cpp"
        f" && cd /opt/llama.cpp && git checkout {LLAMA_CPP_REF}",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-quantize -j",
    )
    .pip_install(
        "hf_transfer", "huggingface_hub",
        "torch", "transformers", "numpy", "sentencepiece", "gguf", "protobuf",
    )
    .env({"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# Every function mounts the weight cache and the (optional) HF token. Per-function `timeout`
# is a hard cap so a hung run can't bill forever.
COMMON = dict(volumes={CACHE: weights}, secrets=hf_secrets)


@app.function(image=vllm_image, gpu="L4", timeout=30 * 60, **COMMON)
def smoke(model: str, prompt: str = "Hello, what can you help me with?"):
    """Does it load in the serving engine and generate a coherent reply? Cheapest 'is this real' check."""
    import time
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    t0 = time.time()
    llm = LLM(model=model, enforce_eager=True, max_model_len=4096)
    load_s = time.time() - t0

    # Apply the chat template so an instruct model *answers* instead of continuing raw text.
    # Guarded: base models without a chat template fall back to the raw prompt.
    tok = AutoTokenizer.from_pretrained(model)
    text = prompt
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )

    t1 = time.time()
    out = llm.generate([text], SamplingParams(max_tokens=64, temperature=0.0))
    gen_s = time.time() - t1

    weights.commit()  # persist any freshly-downloaded weights to the volume
    return {
        "workload": "smoke", "model": model, "loaded": True,
        "load_s": round(load_s, 1), "gen_s": round(gen_s, 2),
        "sample": out[0].outputs[0].text[:200],
    }


@app.function(image=vllm_image, gpu="A100-40GB", timeout=60 * 60, **COMMON)
def perf(model: str, context_lengths: str = "128,512,2048,8192",
         max_tokens: int = 128, max_model_len: int = 16384):
    """TTFT + decode tok/s at each context length. Methodology (documented so it's
    reproducible): TTFT = time to generate 1 token (prefill-dominated); decode tok/s =
    (max_tokens-1) / (full_gen_time - ttft). Greedy, ignore_eos so length is fixed."""
    import time
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    # Build a long token stream once, then slice it to each target length.
    filler_ids = tok("The quick brown fox jumps over the lazy dog. " * 6000)["input_ids"]
    llm = LLM(model=model, max_model_len=max_model_len)
    weights.commit()

    def timed(prompt, n):
        t = time.time()
        llm.generate([prompt], SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True))
        return time.time() - t

    rows = []
    for cl in [int(x) for x in context_lengths.split(",")]:
        prompt = tok.decode(filler_ids[:cl])
        timed(prompt, 1)                       # warmup (compile CUDA graphs, page in)
        ttft = timed(prompt, 1)                # prefill-dominated
        full = timed(prompt, max_tokens)       # prefill + decode
        decode_s = max(full - ttft, 1e-6)
        rows.append({
            "prompt_tokens": cl,
            "ttft_ms": round(ttft * 1000, 1),
            "decode_tok_s": round((max_tokens - 1) / decode_s, 1),
        })
    return {"workload": "perf", "model": model, "max_tokens": max_tokens, "results": rows}


@app.function(image=vllm_image, gpu="A100-40GB", timeout=2 * 60 * 60, **COMMON)
def quality(model: str, tasks: str = "arc_easy", limit: int = 0, max_model_len: int = 8192):
    """lm-evaluation-harness accuracy scores via the vLLM backend. `limit` caps examples
    per task (0 = full set) — start small, it's the cost knob here."""
    import lm_eval

    results = lm_eval.simple_evaluate(
        model="vllm",
        model_args=f"pretrained={model},max_model_len={max_model_len}",
        tasks=tasks.split(","),
        limit=(limit or None),
    )
    weights.commit()
    return {"workload": "quality", "model": model, "tasks": tasks.split(","),
            "limit": limit, "results": results.get("results", {})}


@app.function(image=quant_image, gpu="A100-80GB", timeout=3 * 60 * 60, **COMMON)
def quantize(model: str, gguf_type: str = "Q4_K_M"):
    """Load a big BF16 checkpoint, convert to GGUF, quantize, and stash the artifact on the
    volume for you to pull down to the Jetson. NOTE: step 1 (convert) is exactly where a
    brand-new custom architecture — e.g. `muse_glimmer` — fails until llama.cpp ships a
    converter for it. That failure is the real datapoint, not a bug in this script."""
    import os
    import subprocess
    from huggingface_hub import snapshot_download

    src = snapshot_download(model)
    name = model.split("/")[-1]
    os.makedirs(GGUF_DIR, exist_ok=True)
    f16 = f"{GGUF_DIR}/{name}-f16.gguf"
    qout = f"{GGUF_DIR}/{name}-{gguf_type}.gguf"

    # 1) HF safetensors -> f16 GGUF  (custom arch dies here until upstream supports it)
    subprocess.run(
        ["python", "/opt/llama.cpp/convert_hf_to_gguf.py", src,
         "--outfile", f16, "--outtype", "f16"],
        check=True,
    )
    # 2) f16 -> target quant
    subprocess.run(
        ["/opt/llama.cpp/build/bin/llama-quantize", f16, qout, gguf_type],
        check=True,
    )
    size_gb = round(os.path.getsize(qout) / 1e9, 2)
    os.remove(f16)  # keep only the quantized artifact
    weights.commit()
    return {
        "workload": "quantize", "model": model, "gguf_type": gguf_type,
        "artifact": qout, "size_gb": size_gb,
        "pull_cmd": f"modal volume get jetson-llm-weights /gguf/{name}-{gguf_type}.gguf ./",
    }


@app.local_entrypoint()
def main(workload: str, model: str, gpu: str = "", tasks: str = "arc_easy",
         gguf_type: str = "Q4_K_M", context_lengths: str = "128,512,2048,8192",
         max_tokens: int = 128, limit: int = 0):
    """Runs locally; dispatches to the chosen remote function, then writes the result JSON
    into remote-evals/results/ so it lands in the repo alongside the Jetson numbers."""
    fns = {"smoke": smoke, "perf": perf, "quality": quality, "quantize": quantize}
    if workload not in fns:
        raise SystemExit(f"--workload must be one of {list(fns)}")

    fn = fns[workload]
    if gpu:  # override the decorated default per run, e.g. --gpu H100 or --gpu A100-80GB
        fn = fn.with_options(gpu=gpu)

    if workload == "smoke":
        res = fn.remote(model)
    elif workload == "perf":
        res = fn.remote(model, context_lengths=context_lengths, max_tokens=max_tokens)
    elif workload == "quality":
        res = fn.remote(model, tasks=tasks, limit=limit)
    else:
        res = fn.remote(model, gguf_type=gguf_type)

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = model.replace("/", "__")
    out = Path(__file__).parent / "results" / f"{workload}-{safe}-{ts}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\n→ saved {out}")
