# remote-evals — on-demand rented-GPU evals, driven from here

The rest of this repo squeezes models onto a 32GB Xavier (and a 12GB 4070). This directory
is the escape hatch for when a model is simply too big to load locally — or too new to run
locally at all: rent a right-sized GPU **per job**, run the eval, pull the result back into
the repo, and scale to zero. You pay for the minutes you use, not a $2,000 card that's the
wrong size for the next model.

It runs on [Modal](https://modal.com) — serverless GPUs. Each workload is a Python function
that spins up on demand and tears itself down; there's no instance to forget. Model weights
live in a persistent Modal Volume so they download **once**, not per run.

> **Status: authored against Modal's documented API, not yet run against a live account.**
> Pin the versions in `modal_app.py` and treat the first `modal run` as the validation.

## Why rental, not a bigger GPU

Evals are bursty and short. That's the profile rental wins decisively:

- **Per-job VRAM sizing** — an L4 for a smoke test, an 80GB A100 to quantize a 60GB BF16
  checkpoint. Stop betting on one card being right for the next model.
- **Cost math is lopsided** — a 5090 is ~$2,000. Break-even vs renting an H100 (~$2/hr) is
  ~1,000 GPU-hours; vs a 4090 (~$0.40/hr), ~5,000 hours. For on-demand evals that's *years*.
- **Same axis as the Jetson work** — rental solves the *size* wall. It does **not** solve the
  *support* wall: a brand-new custom arch (e.g. `muse_glimmer`) won't load on an H100 either,
  until the engine supports it. But rental *does* give you the RAM to load a 60GB BF16 and
  quantize it the moment modeling code lands — which no board here can.

## Setup (one time)

```bash
pip install modal
modal setup                                        # links your Modal account (browser)
modal secret create huggingface-secret HF_TOKEN=hf_...   # only for gated/private models
```

Public models (including the smoke default) need no token. For a **gated/private** model,
create the secret above, then opt in per run with `HF_SECRET=1 modal run ...` — the token is
attached only when you ask, so a missing secret can never abort a public-model run.

## Run (from the repo root)

```bash
# does it even load + generate? (cheapest GPU)
modal run remote-evals/modal_app.py --workload smoke    --model Qwen/Qwen2.5-3B-Instruct

# TTFT + decode tok/s across context lengths (same shape as vllm-4070/benchmark.py)
modal run remote-evals/modal_app.py --workload perf     --model Qwen/Qwen2.5-3B-Instruct --gpu A100-40GB

# lm-eval-harness accuracy (start with --limit small; it's the cost knob)
modal run remote-evals/modal_app.py --workload quality  --model Qwen/Qwen2.5-3B-Instruct --tasks arc_easy,gsm8k --limit 200

# load big BF16 on an 80GB GPU, emit a GGUF to bring back to the Jetson
modal run remote-evals/modal_app.py --workload quantize --model <hf-id> --gpu A100-80GB --gguf-type Q4_K_M
```

`--gpu` overrides the per-workload default at call time (`L4`, `A10G`, `A100-40GB`,
`A100-80GB`, `H100`, ...). Results are written to `results/<workload>-<model>-<ts>.json`, so
the rented-GPU numbers sit in git next to the Jetson ones.

Pull a quantized artifact down to the Jetson (the run prints the exact command):

```bash
modal volume get jetson-llm-weights /gguf/<name>-Q4_K_M.gguf ./
```

## The three gotchas that decide cheap-vs-leak

1. **Weights cache on the Volume** (`jetson-llm-weights`, mounted at `/cache`, `HF_HOME`
   points into it). Download once; every later run reuses it. This is the #1 cost/latency sink
   if you skip it.
2. **Teardown is automatic** — Modal is serverless, so functions scale to zero when they
   return. The only guard you still want is the per-function `timeout` (already set) so a hung
   run can't bill forever.
3. **Pin the engine** — `VLLM_VERSION` / `LM_EVAL_VERSION` / `LLAMA_CPP_REF` in `modal_app.py`.
   Unpinned, two runs' numbers aren't comparable — which defeats the point of an eval.

## Files

```
modal_app.py   the Modal app: two images, one weight Volume, four GPU functions + local CLI
results/       eval outputs (git-tracked JSON), one file per run
```

## See also

- `vllm-4070/` — the local off-Jetson baseline this extends to rented, bigger GPUs.
- Top-level `README.md` — the on-board memory work rental is the escape hatch from.
