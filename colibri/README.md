# colibrì — GLM-5.2 744B on one Xavier, streamed from NVMe

[colibrì](https://github.com/JustVugg/colibri) is a pure-C inference engine that
runs **GLM-5.2 (744B-parameter MoE)** on a machine with ~25 GB of RAM by keeping
the dense part resident and **streaming the routed experts from disk on demand**.
The rest of this repo asks "how big a model fits in the Xavier's 32 GB?"; colibrì
asks the opposite question — how big a model can the Xavier *reach* if the weights
never all have to be in memory at once. The answer is a frontier-class 744B model,
at disk speed.

This directory documents building and running it on the **Jetson AGX Xavier 32GB**.

> **Status: authored-but-not-yet-measured on the Xavier.** The build path and
> flags below are derived from colibrì's source (it has a real aarch64/NEON code
> path) and the community numbers in its README, not from an on-device run here.
> The performance table is **estimates** until someone runs it on this board and
> fills in the measured table. If you run it, record the per-turn stats line.

## Why this actually fits the Xavier

Three of the Xavier's properties line up unusually well with how colibrì works:

- **aarch64 + NEON.** colibrì's integer-dot kernels have a first-class
  `__ARM_NEON` path (`c/glm.c`), not just AVX2. On Linux the Makefile builds with
  `-march=native -fopenmp` and NEON is baseline on ARMv8, so the ARM kernels
  activate automatically — no edits. The closest published datapoint is an **Apple
  M5 Max (also aarch64/NEON, unified memory) hitting ~1.06 tok/s**; the Xavier is
  the same shape of machine, just smaller and slower.
- **32 GB unified LPDDR4X.** The dense resident set is ~9.9 GB at int4, leaving
  room for the expert LRU cache. Because CPU and GPU share the pool, the "RAM you
  give the cache" and "RAM the system needs" come out of the same budget — see
  the `--ram` note below.
- **931 GB NVMe at `/data`.** The int4 model is ~370 GB. That only fits on the
  NVMe, never the 28 GB eMMC. colibrì reads experts with `pread + fadvise` and
  **no `mmap`** (`c/st.h`, "RSS stays flat") — which is exactly the lesson this
  repo learned the hard way in the top-level README (`--no-mmap` stops the
  double-counting that caps single allocations on unified memory). colibrì was
  designed around that constraint from the start.

## The honest reality on this board

colibrì is **disk-bandwidth-bound**, and on a 32 GB machine it is
**RAM-cache-bound on top of that**:

- A cold token costs **~11 GB of random expert reads** (75 layers × 8 experts).
  Throughput is essentially `disk_random_read_bandwidth ÷ 11 GB`.
- With only 32 GB total, the expert cache auto-sizes small (the engine caps the
  LRU from `MemAvailable`), so most tokens stay cold — the same regime as the
  community's 24 GB WSL2 row (0.07–0.11 tok/s), except the Xavier's NVMe should
  be faster than a WSL2 VHDX. Expect somewhere between that row and the native
  "PCIe NVMe, 32 GB → ~0.5–1 tok/s" estimate.
- The A57 cores are **ARMv8.0** — no `dotprod`/SDOT. colibrì detects this
  (`__ARM_FEATURE_DOTPROD`) and falls back to the plain NEON int-dot path, so it
  runs correctly, just below the matmul ceiling a newer ARM core (A78/Apple)
  would hit. On this board disk, not matmul, is the wall anyway.

This is not a chatbot you'll wait on interactively. It's "a 744B model answering
correctly on a $\text{sub-}$H100 edge board" — a benchmark-of-the-extreme, in the
spirit of `distributed-70b/`.

## Storage: use the pre-converted int4 model, skip conversion

colibrì ships an FP8→int4 converter, but it streams the **756 GB** FP8 checkpoint
shard-by-shard and requantizes — hours-to-days of download + CPU on the Xavier.
**Don't.** A pre-converted int4 model exists on Hugging Face:

- **Model (int4, ~370 GB):** https://huggingface.co/jlnsrk/GLM-5.2-colibri-int4
- **int8 MTP heads** (needed for working speculative decoding — the base repo's
  MTP head may be int4 and unusable, see colibrì issue #8):
  https://huggingface.co/mateogrgic/GLM-5.2-colibri-int4-with-int8-mtp

Land it on the NVMe (this is the one big download; `hf` resumes):

```bash
pip install -U "huggingface_hub[cli]"
hf download jlnsrk/GLM-5.2-colibri-int4 \
  --local-dir /data/colibri/glm52_i4
# then drop the int8 MTP heads on top (overwrite the int4 head files):
hf download mateogrgic/GLM-5.2-colibri-int4-with-int8-mtp \
  --local-dir /data/colibri/glm52_i4
```

`/data` has 931 GB — the ~370 GB model leaves comfortable headroom. Keep it on
ext4/NVMe, never the eMMC and never a network mount.

## Build on the Xavier

```bash
bash /path/to/this/repo/colibri/setup-jetson.sh
```

That script clones colibrì to `/data/colibri/src` and runs its `setup.sh`, which
does `make glm ARCH=native` (gcc + OpenMP, NEON auto). Nothing about the CPU build
is x86-specific despite the header comment in colibrì's own `setup.sh`.

### Optional: experimental CUDA backend (Volta sm_72)

colibrì has an opt-in CUDA backend for **resident** tensors only — experts stay on
the CPU/disk path by design (copying a 19 MB expert to the GPU per use would just
trade the disk bottleneck for a PCIe one, and here it'd fight the NvMap ceiling
documented in the top-level README). It's unlikely to move the needle while disk
I/O is the wall, but if you want to try it:

```bash
# The Xavier's CUDA 11.4 nvcc predates `-arch=native` (added in 11.5), so you
# MUST pin the arch — Volta is sm_72:
make -C /data/colibri/src/c CUDA=1 CUDA_ARCH=sm_72 CUDA_HOME=/usr/local/cuda
```

`setup-jetson.sh --cuda` does this for you. Leave it off for the normal run.

## Run

```bash
bash /path/to/this/repo/colibri/run-colibri.sh          # interactive chat
```

Under the hood that flushes the page cache (the repo's `scripts/flush_mem.sh` —
the same fragmentation hygiene the llama.cpp benchmarks need), pins MAXN, and
launches:

```bash
COLI_MODEL=/data/colibri/glm52_i4 \
  /data/colibri/src/c/coli chat --ram 24 --topp 0.7
```

Flag rationale for a 32 GB unified board:

- **`--ram 24`** — hard budget for the expert cache + working set. Leaves ~8 GB
  for the OS and, critically on unified memory, for anything the GPU/display is
  using. Push it toward 26 only on a headless board with nothing else running;
  going too high risks swap, and swap *writes* (unlike colibrì's read-only
  streaming) do wear the NVMe.
- **`--topp 0.7`** — adaptive expert top-p. Reads 30–40 % fewer experts per
  token; on the community's small-RAM machines this alone was a clean ~1.6×
  end-to-end speedup. Best single knob on this board.
- **`DIRECT=1`** (env) — O_DIRECT reads, bypassing the page-cache double-buffer.
  Worth A/B-testing on the Xavier's NVMe; `run-colibri.sh` takes `DIRECT=1`.

Warm it up — colibrì learns which experts your prompts route to and pins the
hottest ones in spare RAM (`.coli_usage` next to the model, auto-pin at startup):

```bash
# record routing, then let the next run pin the hot set (scale PIN_GB to free RAM)
STATS=/data/colibri/stats.txt COLI_MODEL=/data/colibri/glm52_i4 \
  /data/colibri/src/c/coli chat --ram 24 --topp 0.7
PIN=/data/colibri/stats.txt PIN_GB=12 COLI_MODEL=/data/colibri/glm52_i4 \
  /data/colibri/src/c/coli chat --ram 24 --topp 0.7
```

### Measure your disk first (this predicts everything)

Decode throughput ≈ your random-read bandwidth ÷ 11 GB/token. Measure it the way
the engine actually reads:

```bash
cd /data/colibri/src/c
gcc -O2 -fopenmp iobench.c -o iobench
./iobench /data/colibri/glm52_i4/out-00069.safetensors 19 64 8 0   # buffered
./iobench /data/colibri/glm52_i4/out-00069.safetensors 19 64 8 1   # O_DIRECT
```

## Expected vs measured

**Estimates** (from colibrì's back-of-envelope table + the Xavier's ~small-RAM,
NVMe profile — *not measured here*):

| regime | rough expectation |
|---|---|
| cold, `--ram 24`, default | ~0.1–0.3 tok/s (RAM-cap-bound, like the 24 GB WSL2 row) |
| cold, `--topp 0.7` | ~1.6× the above → ~0.15–0.4 tok/s |
| warm + learned PIN | higher hit-rate; gated by how much of the hot set fits in ~12 GB |

**Measured on Xavier AGX 32GB** — _fill in after a real run_
(`iobench` result + the per-turn stats line: tok/s · expert hit-rate · RSS):

| config | iobench (19 MB × 64, 8 thr) | tok/s | expert hit | RSS |
|---|---|---|---|---|
| default | | | | |
| `--topp 0.7` | | | | |
| `--topp 0.7` + PIN | | | | |

If you fill these in, also send them upstream — colibrì explicitly wants
datapoints from real hardware (open an issue on the repo).

### Sanity-checked on an x86 dev box first (i9-14900K + RTX 4070 Super)

Before committing 370 GB to the Xavier, the build and disk path were validated on
this repo's x86 dev box (the same machine as `vllm-4070/`). This is **not** a
full-model run — no experts were streamed — but it grounds the estimates above and
confirms the engine is portable:

- **Builds clean, kernel `idot: avx2`** — the fastest x86 path (the 14900K has no
  AVX-512, so AVX2 is the ceiling; the Xavier gets the NEON equivalent).
- **NVMe random-read** (colibrì's own `iobench`, 19 MB × 64, 8 threads, O_DIRECT):
  **~7.0 GB/s** on a PNY CS2241 2 TB, stable from 8→16 threads.
- **Predicted decode** = 7.0 GB/s ÷ 11.4 GB/token ≈ **~0.6 tok/s cold**, ~0.9–1
  tok/s with `--topp 0.7` — right on colibrì's M5 Max datapoint and **~3–10× the
  Xavier estimate** (faster disk, but its 30 GB RAM is the same cache-bound regime
  as the Xavier's 32 GB).
- **The 4070 is a spectator.** colibrì streams experts on the CPU; the GPU only
  optionally holds the resident dense set, which doesn't move throughput while
  disk is the wall.

The lesson that transfers to the Xavier: **throughput tracks NVMe random-read
bandwidth, not the GPU** — run `iobench` on the board first, and it predicts the
tok/s before you download a single expert.

## Files

```
setup-jetson.sh   clone colibrì to /data, build NEON (and optional CUDA sm_72)
run-colibri.sh    flush cache, pin MAXN, launch chat with Xavier-tuned flags
```

## See also

- Top-level `README.md` — the `--no-mmap` finding colibrì's `st.h` design agrees with.
- `distributed-70b/` — the other "model bigger than one board can hold" approach:
  split a 70B across two Xaviers via RPC instead of streaming from disk.
