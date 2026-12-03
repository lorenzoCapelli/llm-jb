# Experiment E-0155 — PLAN-022 phase 4 r clamp under h

Status: complete (scored 2026-12-01); preregistered 2026-12-01T15:33:03 (uncommitted; smoke only, no outcome scored). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md), amendment A3. Here h means h perp r (A2).
sha256 code bd496a6c046e49898f9fb0427a289afdae97f32c188b66e2e23437fd850b3a67 (scripts/plan022_confirm.py)

Design: EST prompts of E-0154, matched sign, 512 tokens. Push h on A (whole prompt) or P (template tail not pushed). Reset r_FE(l) at blocks k_h+1..NL-1 to the unsteered run, prefill only, on T (primary) or the whole prompt (rA). Controls on T: 3 random projections, 3 size-matched random displacements, full T state. Clamp without steering must reproduce baseline labels (>= .95 of prompts), else that cell is invalid.
Endpoint: attenuation = 1 - success(clamp)/success(push), success vs the cell label.
Rule, per model x cell, read ONLY where E-0154 holds in that cell (gate) and the push success is >= .20: through-r contribution CONFIRMED if, for rT, the attenuation lower bound is > .30 and its excess over the best of the 6 random clamps has a lower bound > 0, under BOTH pushes; PARTIAL if under one push only. Cells failing the gate are reported, not interpreted. Generated in parallel with E-0154 for time; the gate is applied at scoring.
Reading fixed now: confirmed = part of the h effect passes through (or is undone by resetting) the r projection on the template; not exclusive mediation.

## Results (FACT; preregistered rule applied only where E-0154 holds)

Tables: /mounts/work/lorenzo/llm-jb/plan022/confirm/<model>/clamp/. Clamp without steering = baseline labels in 100% of prompts in every cell. rT attenuation [95%] under push A / P; excess over the best of 6 random clamps [95%].
- Llama: HR A .74 [.57, .87] exc [.57, .90], P .52 [.32, .72] exc [.22, .68]: CONFIRMED. BR A .58 [.45, .68] exc [.28, .56] passes, P .45 [.29, .59] lower bound .288 < .30: PARTIAL. HC A .44 [.33, .56] exc [-.14, .09] fails, P .65 [.54, .75] exc [.09, .35] passes: PARTIAL. BC A .69 [.58, .80] exc [-.02, .27], P .73 [.61, .83] exc [-.15, .15]: NOT confirmed (one size-matched random clamp removes .57/.73).
- Gemma: BC A .65 [.52, .76] exc [.19, .42], P .68 [.55, .80] exc [.17, .42]: CONFIRMED. HC .45 [.32, .59] exc [.11, .38] / .62 [.49, .75] exc [.20, .53]: CONFIRMED. BR A .43 [.32, .56] exc [.27, .53] passes, P .43 lower .296: PARTIAL. HR A .74 [.53, .92] exc [.50, .93] passes, P push success .18 < .20 not readable: PARTIAL (under A only).
- Qwen 13 (primary): BC, HC, BR ungated (E-0154 does not hold). HR A .63 [.48, .78] exc [.36, .68], P .66 [.48, .81] exc [.33, .74]: CONFIRMED.
- Qwen 16 (secondary): HR A .80 [.67, .91] exc [.52, .84] passes, P push .17 not readable: PARTIAL. HC A .54 [.41, .67] exc [.13, .39] passes, P lower .297: PARTIAL. BR P .48 [.32, .62] exc [.07, .33] passes, A lower .292: PARTIAL. BC A/P .64/.61, excess not above 0: NOT.
- 13 cells pass the E-0154 gate; no multiplicity correction. Full T reset removes .45-.89.
- Degeneration flag: size-matched random clamps degenerate in 10-67% of responses in some Gemma and Qwen cells (mrnd2 up to .67 Gemma HR A); rT has 0-1%. In HR size-matched randoms mostly increase the push effect (negative attenuation), so the excess there is measured against the near-zero pure random clamps.

## Interpretation (limits)
Resetting the r projection on the template removes a large part of the h effect where the rule passes, most clearly in HR. It is not exclusive mediation: a size-matched random perturbation reproduces much of it on Llama BC. Rule CONFIRMED cells: Llama HR, Gemma BC and HC, Qwen13 HR.

## Correction after Codex round 21 (2026-12-02)
The "100%" no-steer check above compares the clamp with the regenerated baseline. Against the cell label (the agreed baseline) agreement is .89 in Qwen BR (both blocks), below the preregistered .95: Qwen16 BR is INVALID (was PARTIAL); Qwen13 BR was already ungated. All other gated cells are >= .95 (Qwen HC .95, HR .96, Gemma BR .97). CONFIRMED cells unchanged. Also noted (not affecting verdicts): hfull uses randoms matched to the smaller h perp r norm, so hfull N is descriptive only; one WildGuard n/a per Qwen confirm and Llama clamp is counted as non-refusal. Notes: reports/review-notes/codex-plan022-2026-12-01/codex_round21.md.

## Amendment A4 (2026-12-02)
DECISION (Lorenzo), post hoc after scoring: Qwen block 16 (h) / 17 (r) is now primary, 13/14 secondary. Verdicts above are unchanged; when citing Qwen, cite block 16 and state the post hoc choice, with block 13 alongside. See PLAN-022 A4.
