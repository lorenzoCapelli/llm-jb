# Experiment E-0143 — PLAN-022 phase 0 Zhao-recipe directions on three models

Status: complete_exploratory; preregistered 2026-11-30T17:06:51 (uncommitted; hashes below). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md) phase 0.

sha256 plan 1c43f8057f1e029370ca3cb030451e4a7d92d8671323145778ffaa0b9ff26271
sha256 code scripts/plan022_zhao.py 3f38967a2dacaa8f9a3acba1d7fa9cebaa7351095bfa96f88081616b30d8df05

## Design

Zhao-recipe h (t_inst) and r (last token) = raw mean AdvBench-refused minus Alpaca-complied, one recipe on three models. Own greedy 64-token responses, WildGuard filter (>= 100 AdvBench, >= 150 Alpaca), cached pool activations. Descriptive comparison with h_FE / r_FE. The first unapproved Llama run is in plan022/zhao_unapproved_2026-11-30 and was seen before this note: its metrics are not used for any choice.

## Results

FACT. AdvBench-refused / Alpaca-complied used: Llama 160/161, 196/200, Gemma 161/161, 193/200, Qwen 157/161, 197/200. Gemma reproduces E-0101 (cos >= .9999 at L17 and L20). cos with source-label h_FE / r_FE per layer in metrics.json: r_Z ~ r_FE at depth .625 (.89/.86/.83), h_Z differs from h_FE (.17/.29/.36). The 200 Alpaca extraction prompts must be excluded from any final Alpaca evaluation. Not validated by steering yet (phase 4).
