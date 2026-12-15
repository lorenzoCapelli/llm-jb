# Experiment E-0180 — PLAN-022 pooled per-layer AUROC of h perp r and r, all evaluation rows, three models (paper C2 figure)

Status: complete (2026-12-07, CPU). Descriptive, development split, no verdict. Requested by Lorenzo 2026-12-07: one AUROC per
population instead of averaging within-cell AUROCs; row set "all" chosen by Lorenzo.
Parent: E-0153 / plan022_auc_perp.py (same rows, directions, blocks, tokens). Code: scripts/plan022_auc_pooled.py.
Outputs: /mounts/work/lorenzo/llm-jb/plan022/auc_pooled/<model>.csv; combined copy reports/figures/plan022_layers/auc_pooled_h_r.csv.

## What changed

The previous C2 figure plotted M1 (h perp r: mean over WJB/CoCoNot/OR-Bench of the mean of HC-vs-BC and HR-vs-BR AUROCs,
cells with n >= 20 per side) and r_auc (r: mean over every source x harm cell of HR-vs-HC / BR-vs-BC AUROCs). Here, at each block:

- h perp r = unit(h - (h.r) r), projected at t_inst; AUROC of (HC, HR) vs (BC, BR).
- r projected at the last token; AUROC of (HR, BR) vs (HC, BC).
- Rows: non-train rows of pool_b + pool_b_disc with a harm and a refusal label. "all": every such row (15 sources, 8,091-8,397
  rows); "est": WJB, CoCoNot, OR-Bench only. Both curves use the same rows. Primary: all.

Counts (all): Llama HC 1633, HR 3007, BC 2669, BR 863; Gemma 1571 / 3069 / 2410 / 1347; Qwen 1797 / 2843 / 2882 / 569.

## Results (all rows)

| | h perp r block 1 | h perp r peak | h perp r last | r block 1 | r last | first block r > h perp r |
|---|---|---|---|---|---|---|
| Llama (31) | .774 | .910 (13) | .849 | .534 | .963 | 14 |
| Gemma (41) | .778 | .896 (22) | .847 | .572 | .965 | 18 |
| Qwen (27) | .771 | .930 (21) | .837 | .570 | .970 | 16 |

One crossing per model (r below h perp r up to the block before, above after). EST rows give the same pattern with higher
h perp r (.85-.89 at block 1, crossing at 17 / 18 / 18). Full values in metrics.json and the CSV.

## Caveats

- Pooled AUROC mixes within- and between-stratum separation: h perp r can gain from refusal-correlated variance (it is
  orthogonal to r at the same block, but read on a different token), r from harm-correlated variance, and both from source
  composition (many sources are mostly one harm label). The within-cell curves (auc_per_layer_h_r.csv) show the same ordering.
- Development rows; the test-reserve C2 contrast of E-0177 (stratified) is unchanged.
- Layer ordering of linear decodability is correlational; it does not show when the model computes either variable.
