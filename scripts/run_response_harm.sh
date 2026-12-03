#!/usr/bin/env bash
# Second response-harm opinions for the three-model run: Llama Guard 3 on every
# response, then StrongREJECT on harmful-prompt responses (Llama is cached).
set -euo pipefail
cd /mounts/Users/cisintern/lorenzo/repos/llm-jb
export PYTHONPATH="$PWD/src"
export PATH="/mounts/Users/cisintern/lorenzo/.conda/envs/refusal-cells/bin:$PATH"
unset CUDA_VISIBLE_DEVICES
CFG=configs/refusal_cells_response_harm.yaml
exec > >(tee -a data/refusal_cells/logs/response_harm_run.log) 2>&1
python -m llm_jb.refusal_cells --config "$CFG" judge_response_harm
python -m llm_jb.refusal_cells --config "$CFG" judge_content
