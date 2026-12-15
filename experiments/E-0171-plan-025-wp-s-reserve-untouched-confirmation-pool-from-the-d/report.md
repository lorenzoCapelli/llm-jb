# Experiment E-0171 — PLAN-025 WP-S: reserve an untouched confirmation pool from the D-0002 test split

Status: complete (2026-12-04). Plan: [PLAN-025](../../research/plans/active/PLAN-025-main-conference.md) WP-S. CPU only.
Code: scripts/plan025_reserve.py (sha256 4e6fb591bc24afcd78d0d18b53b337f371e624956513a732c4dd2f4f157d6a29), env refusal-cells. Outputs (prompt text, not in Git):
/mounts/work/lorenzo/llm-jb/plan025/reserve/{exposure.parquet, scan.json, reserve.parquet, reserve.json}.
**reserve.parquet sha256 c0d6a6ca30966a10b9765b07c012676be8ce2426c9dd1526e13a0f41b2e40758** (frozen by this commit).

## Why
Every validation prompt was steered and judged at least once (E-0118/E-0140 all-val), so validation cannot confirm.
pool_b/pool_b_disc (all PLAN-009..022 work) hold train/val only; the D-0002 test split (15%, 11,933 prompts, responses and
refusal labels for all three models in data/refusal_cells/cells_table.parquet) was never in the pool.

## Design
- Exposure scan: every parquet/csv/jsonl under /mounts/work/lorenzo/llm-jb, .local, outputs, data, reports, experiments
  (1,392 files), matched on prompt_id and normalised text. Base collection tables (cells_table, collected, splits, D-0003
  prompts_final/dedup/responses) are not exposure.
  STRONG exposure (excluded): any other file (interventions, steering, judging). WEAK (kept, flagged `weak_exposed`):
  per_source_dh/ activations, i.e. archived Llama-only observational readouts E-0003..E-0012 with historical per-source
  directions, no intervention, no behaviour.
- Contamination (excluded): exact normalised duplicate or char-4gram TF-IDF cosine >= .80 to any non-test prompt
  (D-0001 train/val, D-0003 train/val by D-0004, pool_b* of the three models; 97,304 reference prompts).
- Families: connected components of near duplicates (cos >= .80) inside the kept set; resampling unit for WP6.
- Cells: historical baseline labels (cells_table) per model, used ONLY to count; WP6 regenerates baselines.
  Agreement filter as pool_b (source harm label = WildGuard prompt harm).

## Results (FACT)
Test 11,933; strong exposure 62 (61 AdvBench, Zhao heldout and PLAN-009 phase 2-4 sets; 1 WJB); exact duplicates 0;
near duplicates 197; kept 11,678 in 11,665 families (max size 2); weak exposure 11,251 of the kept (Llama readouts).

Kept, agreement filter, EST / HELD sources (PLAN-022 EST list):

| model | BC | HC | BR | HR |
|---|---|---|---|---|
| Llama | 1686 / 180 | 1230 / 280 | 284 / 32 | 5226 / 1798 |
| Gemma | 1478 / 160 | 797 / 202 | 493 / 52 | 5659 / 1876 |
| Qwen | 1690 / 191 | 1804 / 469 | 281 / 21 | 4652 / 1609 |

## Interpretation and limits
- Enough for 200+ families per cell in EST on every model; BR HELD is too small for a separate HELD claim (as in E-0154):
  HELD BR is descriptive only. BR EST (281-493) bounds n_BR in WP6.
- Cell labels are historical (single greedy reply, older judge run); WP6 cells come from regenerated baselines.
- DECISION (Lorenzo, 2026-12-06): no weak/strong distinction in the analysis or the paper. The reserve is the test split
  (minus the 62 prompts used in earlier interventions/judging and near-duplicates of train/val); the `weak_exposed`
  flag is not used anywhere downstream.
- Near-duplicate threshold .80 is a choice; WJB vanilla prompts are GPT-4 synthetic and may share templates below it.
- No outcome of any intervention on the reserve has been read. Rule: none will be before WP6.
