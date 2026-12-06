#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?Usage: bash run_autodl.sh /new/output /python}"
PY="${2:-/root/autodl-tmp/envs/rotflow-a100/bin/python}"
ANCHOR="${ANCHOR:-$CODE/references/anchor_Z4/checkpoint.pkl}"
test -x "$PY"
test -f "$ANCHOR"
cd "$CODE"
sha256sum -c SHA256SUMS
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export JAX_COMPILATION_CACHE_DIR="$OUT/.jax_cache"
printf 'ANCHOR=%s\nTARGET_Z=8\nSTAGES=5,6,7,8\nEPOCHS_PER_STAGE=%s\nOUTPUT=%s\n' \
  "$ANCHOR" "${EPOCHS:-500}" "$OUT"
"$PY" -u "$CODE/scripts/run_ladder.py" --anchor "$ANCHOR" --output "$OUT" \
  --epochs "${EPOCHS:-500}" --flow-lr "${FLOW_LR:-0.001}" --state-lr "${STATE_LR:-0.001}" \
  --batch 2048 --grad-accum 4 --microbatch "${MICROBATCH:-8}" --mcmc 512 \
  --samples 100000 --sample-mcmc 8192 --stage-eval-repeats 4 \
  --eval-repeats 16 --eval-batch 2048 --eval-mcmc 4096
