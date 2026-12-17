#!/usr/bin/env bash
# E-0213 (PLAN-037): gen -> score for one model on one GPU, stopping at the first failure.
#   scripts/run_e0213.sh <gpu> <smoke|full> <model>
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=$1 MODE=$2 m=$3
PY=/mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin/python
FLAG=$([ "$MODE" = smoke ] && echo --smoke || true)
for ph in gen score; do
  echo "== $(date -Is) $m $MODE $ph (GPU $GPU)"
  CUDA_VISIBLE_DEVICES=$GPU LLMJB_MODEL=$m PYTHONPATH=src:scripts $PY -u scripts/e0213_hlast_transfer.py --phase $ph $FLAG
done
echo "== $(date -Is) DONE $MODE $m"
