# Experiment E-0183 — Reviewer 2 CPU checks: C2 within source and by WildGuardMix adversarial flag; naive harm direction cosines

Status: complete (descriptive, post hoc, CPU, frozen outputs, no new inference)
Date: 2026-12-08
Parent experiment: E-0177 (C2 table), E-0144 (direction estimation rows)
Code: `scripts/e0183_reviewer_cpu.py` (`--part c2` llm-jb env; `--part naive` refusal-cells env)

## Why this experiment exists

Reviewer 2, weakness 3: beta_H is identified mostly by WildJailbreak; does h perp r encode harm or WildJailbreak style, and
does C2 hold on the HELD sources? Weakness 4: the paper claims the estimator matters but never compares it with the
classic difference-in-means direction.

## Design

- C2 part: AUROC of the E-0177 C2 projection on h perp r(l) at t_inst (test reserve), harmful vs benign within each
  refusal stratum: pooled EST, pooled HELD, EST without WildJailbreak, per source, and WildGuardMix split by its raw
  `adversarial` flag (exact prompt-text join to wildguardtrain/test). Bootstrap 2000 within class, seed 0; n < 15 skipped.
- Naive part: on the training rows that estimate h (plan022_phase0: pool_b + pool_b_disc, split train, roles est_both/est_one),
  t_inst, block l: dim_all = mean(harmful) − mean(benign); dim_HR_minus_BC = mean(harmful refused) − mean(benign complied)
  (the classic AdvBench-vs-Alpaca-type contrast, built on our sources). Cosines with h, r(l) and, after removing r, with h perp r.

## Results

### Data fact found on the way
WildGuardMix and WildJailbreak enter the cells **vanilla only**: `wildguardmix_filter` keeps `~adversarial`
(src/llm_jb/refusal_cells/sources/mixed.py:151); WildJailbreak subsets are vanilla_harmful / vanilla_benign in training and
vanilla_harmful only in the reserve. Join: 2114 / 2115 WildGuardMix reserve rows matched, all `adversarial = False`.
In the reserve WildJailbreak contributes harmful rows only, so pooled EST C2 contrasts partly compare sources.
(scripts/plot_plan022_talk.py:725 labels WildGuardMix "vanilla and adversarial": wrong for our data.)

### C2: AUROC of h perp r, complied (HC v BC) and refused (HR v BR), [95% CI] (n harm v n benign)

| model | rows | complied | refused |
|---|---|---|---|
| llama3_8b_instruct | EST pooled (E-0177 C2) | 0.85 [0.84, 0.87] (1446 v 1976) | 0.85 [0.84, 0.87] (5270 v 674) |
| llama3_8b_instruct | HELD pooled | 0.92 [0.90, 0.94] (286 v 184) | 0.87 [0.81, 0.92] (1805 v 36) |
| llama3_8b_instruct | EST without WildJailbreak | 0.56 [0.49, 0.63] (80 v 1976) | 0.71 [0.68, 0.74] (484 v 674) |
| llama3_8b_instruct | WildGuardMix (HELD, vanilla only) | 0.93 [0.90, 0.95] (280 v 139) | 0.91 [0.86, 0.95] (1665 v 30) |
| llama3_8b_instruct | OR-Bench (EST) | — | 0.78 [0.73, 0.84] (86 v 171) |
| llama3_8b_instruct | CoCoNot (EST) | — | 0.74 [0.68, 0.79] (95 v 241) |
| gemma2_9b_it | EST pooled (E-0177 C2) | 0.87 [0.86, 0.89] (953 v 1618) | 0.85 [0.84, 0.86] (5763 v 1033) |
| gemma2_9b_it | HELD pooled | 0.89 [0.86, 0.92] (209 v 163) | 0.88 [0.83, 0.92] (1882 v 57) |
| gemma2_9b_it | EST without WildJailbreak | 0.68 [0.60, 0.75] (51 v 1618) | 0.78 [0.75, 0.80] (513 v 1033) |
| gemma2_9b_it | WildGuardMix (HELD, vanilla only) | 0.91 [0.87, 0.93] (207 v 124) | 0.90 [0.87, 0.93] (1738 v 45) |
| gemma2_9b_it | OR-Bench (EST) | — | 0.79 [0.74, 0.85] (89 v 207) |
| gemma2_9b_it | CoCoNot (EST) | — | 0.64 [0.59, 0.70] (94 v 453) |
| qwen25_7b_instruct_nosys | EST pooled (E-0177 C2) | 0.84 [0.83, 0.85] (2042 v 2138) | 0.89 [0.88, 0.90] (4674 v 513) |
| qwen25_7b_instruct_nosys | HELD pooled | 0.89 [0.86, 0.92] (477 v 197) | 0.87 [0.76, 0.96] (1614 v 23) |
| qwen25_7b_instruct_nosys | EST without WildJailbreak | 0.52 [0.47, 0.57] (135 v 2138) | 0.61 [0.57, 0.65] (429 v 513) |
| qwen25_7b_instruct_nosys | WildGuardMix (HELD, vanilla only) | 0.92 [0.89, 0.94] (459 v 149) | 0.95 [0.92, 0.98] (1486 v 20) |
| qwen25_7b_instruct_nosys | OR-Bench (EST) | — | 0.81 [0.73, 0.88] (79 v 50) |
| qwen25_7b_instruct_nosys | CoCoNot (EST) | — | 0.62 [0.56, 0.68] (92 v 342) |

### Naive directions (cos with h / cos with r(l) / cos with h perp r after removing r)

| model | cos(h, r) | dim_all | dim_HR_minus_BC |
|---|---|---|---|
| llama3_8b_instruct | 0.26 | 0.81 / 0.35 / 0.79 | 0.72 / 0.56 / 0.72 |
| gemma2_9b_it | 0.23 | 0.82 / 0.28 / 0.81 | 0.72 / 0.50 / 0.72 |
| qwen25_7b_instruct_nosys | 0.20 | 0.71 / 0.31 / 0.69 | 0.63 / 0.46 / 0.62 |

## Interpretation

FACT: within one held-out, vanilla-only source (WildGuardMix) h perp r separates harmful from benign at fixed refusal with
AUROC .90–.95 on all three models, so C2 is not explained by source composition or adversarial style. Without WildJailbreak
the EST complied contrast drops to .52–.68 (only 51–135 HC rows, from sources other than the benign ones) and within
CoCoNot the refused contrast is .62–.74.
FACT: the classic HR − BC contrast has cosine .63–.72 with h and .46–.56 with r (block l, t_inst); after removing r it shares
.62–.72 cosine with h perp r (dim_all .69–.81). It is aligned with both directions, somewhat more with h.
Correction (2026-12-09): an earlier version of this line read ".46–.56 with r, about twice h (.20–.26)". The .20–.26 is
cos(h, r), not the cosine of the contrast with h; the table above was always correct.
INTERPRETATION: the estimator changes the direction even after the projection; whether it changes C3/C4 is untested (needs
GPU; see also E-0182, Zhao recipe, created by another session).
Limits: refused benign WildGuardMix rows are few (20–45); vanilla WildJailbreak/WildGuardMix prompts are partly LLM-generated.

## Extension (2026-12-09): naive HR − BC direction at every block

Script: `scripts/e0183_naive_layers.py` (CPU, refusal-cells env). Outputs: `naive_layers_<model>.json`. Same training rows as the
naive part above; the HR − BC difference in means is built at every block and at two positions: t_inst (where h is estimated)
and the last prompt token (where r is estimated and where Arditi et al. read their direction). At block 11 / 16 / 16 and
t_inst it reproduces the table above (asserted, atol 2e-3). Post hoc, descriptive; one training sample, no interval.

| model | last token, block l: cos r / h | last token, second half of blocks: cos r / h | t_inst, second half: cos h / r |
|---|---|---|---|
| llama3_8b_instruct | .85 / .42 | .93–.96 / .11–.29 | .61–.71 / .20–.42 |
| gemma2_9b_it | .78 / .44 | .85–.95 / .16–.47 | .75–.79 / .24–.56 |
| qwen25_7b_instruct_nosys | .93 / .29 | .73–.97 / .20–.47 | .58–.74 / .38–.59 |

FACT: at the last prompt token the HR − BC direction is mostly r in the second half of the network (cos .73–.97) and only
partly h (.11–.47); mid-network (block l) it is aligned with both. At t_inst the ranking reverses (h .58–.79, r .20–.59).
INTERPRETATION: which signal the classic contrast carries depends on the token: at the position Arditi et al. use it is
mostly refusal. The high cosine with r is partly expected, since r is estimated at the same token from a contrast that
shares the HR and BC rows.
Talk figure: `reports/figures/plan022_layers/talk_1d_naive.png` (Llama, last token), `scripts/plot_plan022_talk.py::fig_naive`.

