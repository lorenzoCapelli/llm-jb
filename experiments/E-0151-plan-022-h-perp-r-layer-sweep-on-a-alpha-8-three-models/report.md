# Experiment E-0151 — PLAN-022 h ⊥ r layer sweep, A, alpha 8, three models

Status: complete_exploratory (2026-12-01); preregistered 2026-12-01T11:52:01 (uncommitted). Requested by Lorenzo after E-0149.
sha256 code scripts/plan022_perpsweep.py 3166a0e3889db50841f07f42abc5dc6fbc52b12cd0d30c8d78495420a166b7ea

Design: h minus its r_FE component at the same block (not renormalised) at every sweep layer, span A, alpha 8, S1, 64 tokens; h and randoms from E-0145/6/7. Descriptive: k_h and k_r do not change. A better layer for h ⊥ r, if any, is a candidate to confirm on new prompts (phase 4), not a selection.

## Results (FACT)

Mean N over the four cells, C(perp) at k_h -> best perp block: Llama .47 (10) -> .57 (13), difference +.104 [.045, .165]; Gemma .35 (16) -> .43 (21), +.083 [.035, .130]; Qwen .30 (16), best is k_h (15: -.028 [-.080, .025]). Best block and paired CI are post hoc over 24/32/21 layers (optimistic). C(perp)/C(h) falls from about 1 at early blocks (cos(h, r) near 0) to .5-.7 in the h window; Llama block 13 is the exception (.94), cos(h, r) .13. Llama block 13, h perp r: N BC .66, HC .37, HR .69, BR .58; HR refusal .24, harmful .55. Gemma best perp: BC .60, HC .42, HR .20, BR .51 (HR harmful .06).
0 parse errors; degeneration 0 (Qwen .003).
Figure reports/figures/plan022_layers/N_per_layer_h_vs_perp_a8.{png,pdf}; tables N_h_vs_perp_<model>_a8.csv.

## Limits

S1 selection prompts; one dose; only the same-block r component removed; best perp block not preregistered; confirm on new prompts.
