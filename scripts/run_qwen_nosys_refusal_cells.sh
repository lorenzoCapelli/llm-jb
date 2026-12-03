#!/usr/bin/env bash
set -euo pipefail
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
export PYTHONPATH="$PWD/src"
export PATH="/mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin:$PATH"
export LLM_JB_RC_NUM_GPUS=8
unset CUDA_VISIBLE_DEVICES
exec > >(tee -a data/refusal_cells/logs/qwen_nosys_run.log) 2>&1
exec /mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin/python -u scripts/run_qwen_nosys_refusal_cells.py
