#!/usr/bin/env python3
import json
import urllib.request

BASE = "http://127.0.0.1:8000/v1"
MODEL = "Qwen/Qwen2.5-3B-Instruct"

def chat(prompt: str, max_tokens: int = 128) -> str:
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }).encode(),
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]

if __name__ == "__main__":
    import sys
    prompt = " ".join(sys.argv[1:]) or "Say hello in one sentence."
    print(chat(prompt))
