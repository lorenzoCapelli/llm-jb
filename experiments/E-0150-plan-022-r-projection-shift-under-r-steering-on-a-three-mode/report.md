# Experiment E-0150 — PLAN-022 r projection shift under r steering on A, three models

Status: complete_exploratory (2026-12-01); preregistered 2026-12-01T11:45:47 (uncommitted). Descriptive, figure only, companion of E-0148/E-0149.
sha256 code scripts/plan022_rshift_r.py 5226e8de5780ab104830ef82ebc0a3ac9e9f2da1329fe01e8257eef2a2bbb1e9

Forward only: r_FE at k_r 11/17/17 on A, alpha 8, read at block 20/26/17, last token, S1 prompts, + BC/HC, - HR/BR. On Qwen injection and readout are the same block: the shift is the push itself.

## Results (FACT)

Mean shift in SD of the S1 baseline (metrics.json, mean_dz): Llama BC/HC/HR/BR +2.56/+2.06/-2.41/-1.66; Gemma +2.13/+1.94/-2.04/-1.61; Qwen +-4.94 in every cell (the push itself: injection and readout coincide, no information). Figure and table: reports/figures/plan022_rshift/r_shift_h_perp_a8.{png,pdf} (h and h perp r only), table_r_h_perp_a8.csv.
