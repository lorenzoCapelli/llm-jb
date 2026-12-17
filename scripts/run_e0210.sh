#!/usr/bin/env bash
# PLAN-035 / E-0210: gen -> judge -> score for the given models, on one GPU, stopping at the first failure.
#   scripts/run_e0210.sh <gpu> <smoke|full> <model> [<model> ...]
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=$1 MODE=$2
shift 2
export PATH="/mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin:$PATH"  # ninja for vLLM's JIT (judge)
PY=/mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin/python
FLAG=$([ "$MODE" = smoke ] && echo --smoke || true)
for m in "$@"; do
  for ph in gen judge score; do
    echo "== $(date -Is) $m $MODE $ph (GPU $GPU)"
    CUDA_VISIBLE_DEVICES=$GPU LLMJB_MODEL=$m PYTHONPATH=src:scripts $PY -u scripts/e0210_hlast_behav.py --phase $ph $FLAG
  done
done
echo "== $(date -Is) ALL DONE $MODE $*"
