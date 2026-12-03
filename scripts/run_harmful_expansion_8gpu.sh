#!/usr/bin/env bash
set -euo pipefail

cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
export PYTHONPATH="$PWD/src"
export PATH="/mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin:$PATH"
export LLM_JB_RC_NUM_GPUS=8
# Pick eight idle GPUs instead of inheriting a single-device tmux environment.
unset CUDA_VISIBLE_DEVICES
log_path="$PWD/data/refusal_cells/logs/harmful_expansion_8gpu.log"
exec > >(tee -a "$log_path") 2>&1
exec /mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin/python -u \
    scripts/expand_harmful_pool.py --config configs/refusal_cells_8gpu.yaml --resume
