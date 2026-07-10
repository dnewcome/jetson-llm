#!/bin/bash
# Launch colibrì GLM-5.2 (744B, int4, expert-streaming) interactive chat on the
# Jetson AGX Xavier 32GB, with the flags tuned for a small-RAM unified board.
#
# Prereqs: setup-jetson.sh has built the engine, and the ~370 GB int4 model lives
# at $COLI_MODEL on the NVMe (see README.md — use the pre-converted HF repo).
#
# Knobs (env overrides):
#   COLI_MODEL   model dir              (default /data/colibri/glm52_i4)
#   COLI_SRC     colibrì checkout       (default /data/colibri/src)
#   RAM          --ram budget in GB     (default 24; leaves ~8 GB for system/GPU)
#   TOPP         adaptive expert top-p  (default 0.7; ~30-40% less disk per token)
#   DIRECT       1 = O_DIRECT reads      (default 0; A/B test it on your NVMe)
#   STATS        path to record routing  (optional; enables the learning cache)
#   PIN / PIN_GB pin hot experts in RAM  (optional; e.g. PIN=stats.txt PIN_GB=12)
#   NOFLUSH      1 = skip the cache flush (default 0)
set -euo pipefail

COLI_SRC="${COLI_SRC:-/data/colibri/src}"
COLI_MODEL="${COLI_MODEL:-/data/colibri/glm52_i4}"
RAM="${RAM:-24}"
TOPP="${TOPP:-0.7}"
COLI="$COLI_SRC/c/coli"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

[ -x "$COLI" ]         || { echo "ERROR: $COLI not found — run setup-jetson.sh first"; exit 1; }
[ -d "$COLI_MODEL" ]   || { echo "ERROR: model dir $COLI_MODEL not found — download it (see README.md)"; exit 1; }

# MAXN + max clocks: this is a memory/disk-bound workload, but there's no reason
# to leave the cores throttled. (Best-effort — ignore if the tools aren't present.)
if command -v nvpmodel >/dev/null 2>&1; then sudo nvpmodel -m 0 || true; fi
if command -v jetson_clocks >/dev/null 2>&1; then sudo jetson_clocks || true; fi

# Drop the page cache + compact memory first — same fragmentation hygiene the
# llama.cpp benchmarks in this repo need before a large load.
if [ "${NOFLUSH:-0}" != "1" ] && [ -x "$REPO_ROOT/scripts/flush_mem.sh" ]; then
  echo "-- flushing page cache (scripts/flush_mem.sh)"
  "$REPO_ROOT/scripts/flush_mem.sh" || true
fi

echo "===== colibrì GLM-5.2 744B on Xavier ====="
echo "model: $COLI_MODEL"
echo "flags: --ram $RAM --topp $TOPP${DIRECT:+  DIRECT=$DIRECT}${STATS:+  STATS=$STATS}${PIN:+  PIN=$PIN PIN_GB=${PIN_GB:-}}"
echo "(cold decode is ~11 GB of expert reads/token — watch the per-turn stats line)"
echo

# Pass through the optional learning-cache / O_DIRECT env knobs only if set.
env \
  COLI_MODEL="$COLI_MODEL" \
  ${DIRECT:+DIRECT="$DIRECT"} \
  ${STATS:+STATS="$STATS"} \
  ${PIN:+PIN="$PIN"} ${PIN_GB:+PIN_GB="$PIN_GB"} \
  "$COLI" chat --ram "$RAM" --topp "$TOPP"
