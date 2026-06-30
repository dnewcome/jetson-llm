#!/usr/bin/env python3
"""Measure TTFT and decode tokens/sec at varying prompt lengths."""
import json
import statistics
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8000/v1"
MODEL = "Qwen/Qwen2.5-3B-Instruct"


def stream_request(prompt: str, max_tokens: int):
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "temperature": 0,
            "stream_options": {"include_usage": True},
        }).encode(),
    )
    t0 = time.perf_counter()
    ttft = None
    n_chunks = 0
    completion_tokens = 0
    prompt_tokens = 0
    with urllib.request.urlopen(req) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                completion_tokens = obj["usage"]["completion_tokens"]
                prompt_tokens = obj["usage"]["prompt_tokens"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta", {}).get("content")
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_chunks += 1
    t_end = time.perf_counter() - t0
    return {
        "ttft_s": ttft,
        "total_s": t_end,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def bench(label: str, prompt: str, max_tokens: int = 200, n_runs: int = 3):
    # Warmup
    stream_request(prompt, max_tokens=8)
    runs = [stream_request(prompt, max_tokens) for _ in range(n_runs)]
    ttfts = [r["ttft_s"] for r in runs]
    decodes = []
    for r in runs:
        decode_time = r["total_s"] - r["ttft_s"]
        if decode_time > 0 and r["completion_tokens"] > 1:
            decodes.append((r["completion_tokens"] - 1) / decode_time)
    p_tok = runs[0]["prompt_tokens"]
    c_tok = runs[0]["completion_tokens"]
    print(
        f"{label:<10} prompt={p_tok:>5}t  gen={c_tok:>3}t  "
        f"TTFT={statistics.median(ttfts) * 1000:>6.0f}ms  "
        f"decode={statistics.median(decodes):>6.1f} tok/s"
    )


SHORT = "What is 2+2?"
MEDIUM = ("Summarize the following passage in one sentence.\n\n"
          + ("The quick brown fox jumps over the lazy dog. " * 100))
LONG = ("Summarize the following passage in one sentence.\n\n"
        + ("The quick brown fox jumps over the lazy dog. " * 800))

if __name__ == "__main__":
    print(f"=== vLLM bench (model={MODEL}) ===")
    bench("short",  SHORT,  max_tokens=200)
    bench("medium", MEDIUM, max_tokens=200)
    bench("long",   LONG,   max_tokens=200)
