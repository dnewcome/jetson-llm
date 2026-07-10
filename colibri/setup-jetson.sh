#!/bin/bash
# Build colibrì (GLM-5.2 744B streaming engine) on the Jetson AGX Xavier.
#
# colibrì is pure C with a first-class aarch64/NEON kernel path, so the normal
# CPU build "just works" on the Xavier despite the "Linux x86-64" note in its own
# setup.sh — NEON is baseline on ARMv8 and lights up automatically. The A57 cores
# are ARMv8.0 (no dotprod/SDOT); colibrì detects that and uses the NEON fallback.
#
# The model itself (~370 GB int4) is NOT downloaded here — see README.md. Land it
# on the NVMe at $COLI_MODEL before running run-colibri.sh.
#
#   ./setup-jetson.sh          # CPU/NEON build only (recommended)
#   ./setup-jetson.sh --cuda   # also build the experimental resident-tensor
#                              # CUDA backend for Volta (sm_72)
set -euo pipefail

SRC="${COLI_SRC:-/data/colibri/src}"
REPO="${COLI_REPO:-https://github.com/JustVugg/colibri}"
CUDA=0
[ "${1:-}" = "--cuda" ] && CUDA=1

command -v git >/dev/null || { echo "ERROR: git not found (sudo apt install git)"; exit 1; }
command -v gcc >/dev/null || { echo "ERROR: gcc not found (sudo apt install build-essential)"; exit 1; }
echo 'int main(){return 0;}' | gcc -fopenmp -xc - -o /tmp/_omp_check 2>/dev/null \
  || { echo "ERROR: OpenMP/libgomp missing (sudo apt install libgomp1)"; exit 1; }
rm -f /tmp/_omp_check

echo "===== colibrì setup on $(uname -m) ====="
echo "arch: $(uname -m)   gcc: $(gcc -dumpversion)   cores: $(nproc)"
awk '/MemTotal/{printf "RAM:  %.1f GB\n", $2/1e6}' /proc/meminfo || true
echo "src:  $SRC"
echo

# 1) clone / update
if [ -d "$SRC/.git" ]; then
  echo "-- updating existing checkout"
  git -C "$SRC" pull --ff-only
else
  echo "-- cloning $REPO"
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 "$REPO" "$SRC"
fi

# 2) build the CPU/NEON engine via colibrì's own setup (make glm ARCH=native)
echo
echo "-- building CPU/NEON engine"
( cd "$SRC/c" && ./setup.sh )

# 3) optional CUDA backend for Volta. The Xavier's CUDA 11.4 nvcc predates
#    `-arch=native` (11.5+), so pin the arch explicitly: Volta = sm_72.
if [ "$CUDA" = "1" ]; then
  echo
  echo "-- building experimental CUDA backend (sm_72)"
  CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  [ -x "$CUDA_HOME/bin/nvcc" ] || { echo "ERROR: nvcc not at $CUDA_HOME/bin/nvcc — set CUDA_HOME"; exit 1; }
  make -C "$SRC/c" CUDA=1 CUDA_ARCH=sm_72 CUDA_HOME="$CUDA_HOME"
fi

echo
echo "===== done ====="
echo "engine: $SRC/c/coli   (glm binary: $SRC/c/glm)"
echo
echo "next:"
echo "  1) download the ~370 GB int4 model to the NVMe (see README.md):"
echo "       hf download jlnsrk/GLM-5.2-colibri-int4 --local-dir /data/colibri/glm52_i4"
echo "     then overlay the int8 MTP heads:"
echo "       hf download mateogrgic/GLM-5.2-colibri-int4-with-int8-mtp --local-dir /data/colibri/glm52_i4"
echo "  2) run it:  ./run-colibri.sh"
