# E-0160 — how to run (any machine)

Design, rules and code hash: [report.md](report.md). Do not change the script before the full run: its sha256 must match the report.

## Needs
- 1 GPU with >= 24 GB free (Llama-3-8B-Instruct, bf16). Estimated 15-30 min (not yet measured on GPU).
- Hugging Face access to `meta-llama/Meta-Llama-3-8B-Instruct` (gated: `huggingface-cli login`, or a local copy in the HF cache).
- Python env for gen: torch (tested 2.13.0+cu126), transformers (tested 5.16.1), safetensors, pandas, pyarrow. Score also needs scipy.
- From this repo: `scripts/plan022_judge.py`, `scripts/plan022_sweep.py`, `scripts/plan022_confirm.py`, `scripts/plan_model.py`, `src/llm_jb/` (only `data/positions.py` is used).
- Data bundle (NOT in Git, prompt texts include harmful requests; copy privately, e.g. scp):
  `/mounts/work/lorenzo/llm-jb/plan022/judge/bundle_e0160.tar.gz` (1 MB) =
  `prompts.parquet` sha256 61d9e4a0c95eef775e10f0abb96a1def5b4c9b9ae5e41e9c3131bec283573264 (E-0154 Llama prompts)
  `vectors.safetensors` sha256 894b260ebed312e361ebba8bafc8053a5b56971a194458e0a4c0bb163a4a8cdf (PLAN-022 phase 0 Llama vectors)

## Run
```bash
tar -xzf bundle_e0160.tar.gz && (cd bundle_e0160 && sha256sum -c SHA256SUMS)
cd <repo>
sha256sum scripts/plan022_judge.py        # must equal the hash in report.md
export PYTHONPATH=src:scripts LLMJB_MODEL=llama3_8b_instruct \
       E0160_DATA=$PWD/../bundle_e0160 E0160_OUT=$PWD/../e0160_out CUDA_VISIBLE_DEVICES=0
python -u scripts/plan022_judge.py --phase gen     # resumes per template if interrupted
python scripts/plan022_judge.py --phase score      # metrics.json, table_cells.csv in E0160_OUT
```
Optional check first: add `--smoke` to both commands (16 prompts, 2 templates; on GPU about a minute).

## Bring back
Copy the whole `E0160_OUT` folder (judge_*.parquet, passive.parquet, meta.json, metrics.json, table_cells.csv; no generated text, only log-probs)
to `/mounts/work/lorenzo/llm-jb/plan022/judge/llama3_8b_instruct/` and stop the waiting runner here: `tmux kill-session -t e0160`.
`meta.json` records the prompt and vector hashes and the device used.
