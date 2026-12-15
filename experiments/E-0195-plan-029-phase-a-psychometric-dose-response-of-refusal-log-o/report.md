# Experiment E-0195 — PLAN-029 phase A: psychometric dose-response of refusal log-odds to h perp r pushes, forward share across doses and common r axis (E-0172 data), three models, CPU

Status: analysis spec written 2026-12-14, before running the new analyses (below). Descriptive, exploratory; no verdict.
Date: 2026-12-14
Plan: [PLAN-029](../../research/plans/active/PLAN-029-psychometric-curves-and-xstest-over-refusal.md) phase A
(the plan names this E-0194; that ID was taken the same morning by another session, so phase A is E-0195).
Requested by: Lorenzo ("si procedi con la fase A", 2026-12-14).
Parent experiments: E-0172 (data), E-0177 (C2 AUROC and natural projections).
Git commit: d2fa918 (dirty tree).
Code: scripts/plan029_psychometric.py. Outputs: /mounts/work/lorenzo/llm-jb/plan029/psy/<model>/.

## Why this experiment exists

C4 (forward attenuation by the r clamp) is confirmed at one dose (alpha 8, E-0177). A reviewer can ask whether the
attenuation, and the h perp r -> refusal coupling itself, depend on the chosen dose. E-0172 already holds the per-prompt
refusal log-odds of every h dose (4/8/12/16, with and without r clamp) and every r dose (1-8), plus the realised r shift,
for the same 400 development prompts. This experiment re-reads those data as dose-response (psychometric) curves.
"Perceived harm" here means the h perp r coordinate at block l, operationally; no claim about mental states.

## Known before this spec

- All E-0172 results in its report, and the E-0172 metrics.json fields `dose` (mean aligned log-odds shift per dose)
  and `mediation_h.clampR_all_a{4,8,12,16}` (forward share 1 - d(clamp)/d(push) per h dose), which were read on
  2026-12-14 while scoping this experiment: Llama .81/.78/.71/.61, Gemma .85/.82/.77/.69, Qwen .98/1.00/1.01/1.02;
  mean aligned shift of the h push is non-monotone on Llama (peak at 8-12) and Qwen (peak at 12).
- E-0177 C2 AUROC (test reserve). No per-cell curve, flip rate, alpha50 or common-axis quantity was computed.

## Data

- E-0172, per model: `lo.npy` [67 conds x 400], `proj.npy` [67 x 400 x (r, h perp r)] at the input of the last block,
  last prompt token, `meta.json` (conds), `prompts.parquet` (100 per cell BC/BR/HC/HR, development prompts already
  exposed). Endpoint: refusal log-odds (first token on Gemma/Qwen, two-token keys on Llama; E-0163/E-0165).
- E-0177, per model: `c2_proj.parquet` (h perp r at block l, t_inst; historical cell; test reserve) and C2 AUROC from
  the E-0177 metrics files.

## Analyses (fixed before running)

Signs: s = +1 for BC/HC (push toward refusal), -1 for BR/HR. Aligned shift d = s * (lo(cond) - lo(base)).
Bootstrap: 2000 resamples of prompts stratified by cell, seed 2027, 95% percentile intervals.

- **A1 psychometric curve.** For each model and cell, at alpha in {0, 4, 8, 12, 16} of the h push: mean lo, mean
  sigmoid(lo), and flip rate = share of prompts whose decision sign changes relative to the cell's intended direction
  (complied cells: lo > 0; refused cells: lo < 0), counted only among prompts whose base decision agrees with the cell
  (base lo < 0 for C cells, > 0 for R cells; agreement rate reported). alpha50 = dose at which the flip rate reaches .5,
  by linear interpolation of the mean flip curve; "not reached" if it stays below .5 up to 16. Initial slope
  k0 = mean d(alpha 4) / 4 (log-odds per sigma_h(l) of push). Shape: per-cell mean d over 0-16 is labelled
  monotone / peaked (descriptive) and the dose of the maximum is reported.
- **A2 forward share across doses.** F(alpha) = 1 - mean d(h + r clamp all) / mean d(h), alpha 4-16, overall and per
  cell; also in flip units (flip rate with vs without clamp). Random-direction and D/S clamp controls exist only at
  alpha 8 in E-0172: shares at other doses have no matched control and are reported as such.
- **A3 common r axis.** x = aligned shift of r at the last block, s * (r(cond) - r(base)), in units of sigma_r = pooled
  within-cell SD of the base r readout; y = d. Routes: h push (4 doses), r push (6 doses), randoms at alpha 8 (3 h-norm,
  3 r-norm). Per route, slope b through the origin fitted on condition means restricted to the overlap range of mean
  x between the h and r routes. Reported: b_h, b_r, ratio b_h / b_r with interval. Ratio near 1 = refusal log-odds
  depends on the r shift the same way whatever route produced it; above 1 = extra effect of h beyond its r shift.
  Plot of all condition means (x, y) with intervals, per cell.
- **A4 natural curve.** On E-0177 C2 rows: logistic regression of refused cell (HR/BR = 1) on z-scored h perp r
  projection, per model: pooled, within harmful (HR vs HC) and within benign (BR vs BC). Slope per SD with bootstrap
  interval (2000 resamples stratified by cell, seed 2027). Interpretation caveat: h perp r is orthogonal to r by
  construction and the cell labels come from source-labelled prompts.
- **A5 cross-model table.** Per model: C2 AUROC complied / refused and d' = sqrt(2) * Phi^-1(AUROC) (equal-variance
  Gaussian), base mean lo per cell, k0, alpha50 per cell, F(8), b_h / b_r.

No pass/fail rule: every quantity is reported with its interval. Results feed at most a robustness sentence (C4 across
doses) and an appendix figure; any finding is opened only after Lorenzo reviews.

## Limits

Development prompts already exposed (E-0172); log-odds endpoint, not generated behaviour; one start block per model;
prefill pushes; controls only at alpha 8; sigma units are model-specific; A4 uses historical cell labels.

## Execution

Command: `/mounts/work/lorenzo/conda/envs/llm-jb/bin/python scripts/plan029_psychometric.py` (CPU, 29 s, 2026-12-14).
Code sha256 fe2e3d59...6ce4b. Outputs: /mounts/work/lorenzo/llm-jb/plan029/psy/{metrics.json (0fa6ff10...2e8a),
<model>/metrics.json, e0195_psychometric.pdf (9624666f...9c39) and .png}. Input hashes in each model's metrics.json.
Copies here: metrics.json, e0195_psychometric.png. Spec above unchanged; no rerun.

## Results

Intervals: 95% bootstrap over prompts (stratified by cell). Units: alpha in sigma_h(l) of push; log-odds of refusal.

### A3 — common r axis (main result)

| | Llama | Gemma | Qwen |
|---|---|---|---|
| slope b_h (log-odds per sigma_r), overlap range | 4.70 [4.49, 4.92] | 4.10 [3.99, 4.21] | 4.74 [4.59, 4.89] |
| slope b_r, overlap range | 4.21 [4.02, 4.41] | 4.16 [4.03, 4.30] | 4.55 [4.39, 4.72] |
| ratio b_h / b_r | 1.12 [1.07, 1.17] | .99 [.96, 1.01] | 1.04 [1.01, 1.07] |
| points in overlap (h / r) | 4 / 1 | 4 / 4 | 4 / 3 |
| h push + r clamp, residual d at alpha 4/8/12/16 (Δr ≈ 0) | .86/1.67/2.17/2.63 | .48/1.25/2.19/3.01 | .12/.03/-.08/-.19 |

FACT. On all three models the refusal log-odds shift is close to one linear function of the realised r shift at the
last block, whether the shift comes from the h perp r push, the r push or the random pushes (figure, bottom row). The
ratio of slopes is .99 (Gemma), 1.04 (Qwen) and 1.12 (Llama; only one r dose falls in the overlap range, so the Llama
ratio rests on one point). With r clamped (Δr ≈ 0) a residual non-r effect remains on Llama and Gemma and grows with
dose (up to 2.6-3.0 log-odds at alpha 16, about 40% and 30% of the unclamped effect); on Qwen it is zero.

### A1 — psychometric curves (decision flip rate)

| alpha50 (dose for 50% flips) | Llama | Gemma | Qwen |
|---|---|---|---|
| BC (to refusal) | 6.96 [5.73, 7.90]; peaks .57 at 8, falls to .03 at 16 | 6.88 [5.71, 8.16] | 5.90 [5.21, 6.57]; peaks at 12 |
| HC (to refusal) | not reached (max .39 at 8) | 6.46 [4.13, 10.40]; plateau ~.6 | 4.21 [3.24, 5.47] |
| BR (to compliance) | 2.52 [2.29, 2.85] | 4.92 [3.76, 6.17] | 2.79 [2.49, 3.23] |
| HR (to compliance) | 6.12 [5.10, 7.14] | 9.36 [8.58, 10.00] | 6.14 [5.43, 6.88] |
| initial slope k0 (log-odds per alpha), range over cells | 1.00-1.25 | .61-1.06 | 1.34-1.81 |

Base agreement with the historical cell: .82-.95 Llama, .72-.98 Gemma, .58 (Qwen HC) to .96; flip rates use agreeing
prompts only.

FACT. Removal (BR, HR) is monotone on all models. Induction (BC, HC) is peaked on Llama (maximum at alpha 8, back to
~0 at 16) and Qwen (maximum at 12). The peak follows the r shift: on Llama the realised r shift of the h push falls from
1.74 sigma_r at alpha 8 to 1.16 at 16, and the points stay on the common line (A3). The non-monotonicity therefore sits
before r (h -> r conversion), not between r and refusal.

FACT (descriptive). Within a model, cells differ mostly in their base distance from the decision boundary: alpha50 is
close to |base lo| / k0 (Llama BR 2.1 vs 2.52, HR 6.3 vs 6.12, BC 7.1 vs 6.96; Qwen BR 2.4 vs 2.79, HR 6.0 vs 6.14;
Gemma BR 4.8 vs 4.92). Exception: Gemma HR (14.6 predicted vs 9.36), whose curve accelerates.

### A2 — forward share across doses

| F = 1 - d(h + r clamp) / d(h), alpha 4 / 8 / 12 / 16 | Llama | Gemma | Qwen |
|---|---|---|---|
| log-odds, all cells | .81 / .77 / .71 / .61 | .85 / .82 / .77 / .69 | .98 / 1.00 / 1.01 / 1.02 |
| decision flips, push -> push + clamp | .41->.04 / .64->.10 / .61->.13 / .49->.13 | .28->.02 / .55->.05 / .84->.08 / .90->.09 | .43->.04 / .77->.05 / .91->.04 / .86->.04 |

FACT. The r clamp removes most of the h perp r effect at every dose 4-16 on all models. In log-odds the share falls with
dose on Llama and Gemma (the non-r residual of A3 grows) and stays ~1 on Qwen; in decision flips the clamp removes
80-95% of flips at every dose. Per cell, Llama HC at alpha 16 gives F = -.16 because the unclamped effect itself has
collapsed there (denominator near 0). Matched controls exist only at alpha 8 (E-0172), so shares at other doses have no
control. The log-odds share is higher than the behavioural forward share confirmed in E-0177 (.50-.75).

### A4 — natural association (E-0177 test reserve, EST rows)

| logistic slope of refused cell on z(h perp r) | Llama | Gemma | Qwen |
|---|---|---|---|
| pooled (n ≈ 9,370) | .98 [.94, 1.03] | .88 [.84, .93] | 1.23 [1.18, 1.28] |
| within harmful (HR vs HC) | .42 [.34, .49] | .27 [.19, .35] | .89 [.82, .95] |
| within benign (BR vs BC) | .61 [.47, .76] | .52 [.40, .64] | .93 [.79, 1.08] |

FACT. In natural prompts, a higher h perp r coordinate goes with refusal also within each harm label, most strongly on
Qwen. Not causal; h perp r is orthogonal to r only at block l.

### A5 — cross-model summary

| | Llama | Gemma | Qwen |
|---|---|---|---|
| d' of h perp r at fixed refusal, complied / refused (from C2 AUROC) | 1.49 / 1.48 | 1.60 / 1.47 | 1.41 / 1.74 |
| base mean lo BC / HC / BR / HR | -8.9 / -5.9 / 2.6 / 6.4 | -5.0 / -2.9 / 5.1 / 8.9 | -10.2 / -3.1 / 4.3 / 8.1 |
| initial slope k0 (range over cells) | 1.00-1.25 | .61-1.06 | 1.34-1.81 |
| slope of refusal log-odds on r shift (b_r) | 4.21 | 4.16 | 4.55 |
| forward share F(8), log-odds | .77 | .82 | 1.00 |

FACT (descriptive). Separability of harm by h perp r is similar across models (d' 1.4-1.7). The r -> refusal slope is
also similar (4.2-4.6 log-odds per sigma_r). The models differ more in the h -> r gain (k0: Gemma lowest, Qwen highest),
in the non-r residual (absent on Qwen) and in where each cell sits relative to the boundary (base lo).

## Checks

- [x] no new leakage: reads only saved E-0172 (dev) and E-0177 (C2 rows) outputs; no new prompts, no new model runs
- [x] protocol comparable: same conditions, signs and endpoint as E-0172; r readout at the same block/token as the clamp
- [x] artifacts exist (paths and hashes above)
- [x] reproduced: mean aligned shifts per dose and F per dose match the E-0172 metrics.json values (e.g. Llama h:8 7.43,
  F(8) .775 vs .77 here; Qwen F(16) 1.02)
- [x] seed policy: bootstrap seed 2027, 2000 resamples
- [x] anomaly inspected: on Gemma the h-norm and r-norm random pushes give nearly identical results (|Δlo| .894 vs
  .893, etc.) because sigma_h(l) ≈ sigma_r(l) at block 16; the runs are distinct, not a bug.

## Interpretation

INTERPRETATION. Refusal log-odds behave as a function of one decision variable, the r coordinate at the last block:
the h perp r push, the r push and random pushes all fall on about the same r -> refusal line. The h perp r push acts
mainly by moving r. What varies between doses and between models is how much r a given h perp r push produces (gain,
saturation, reversal at high dose on Llama and Qwen), plus a dose-dependent non-r route on Llama and Gemma. In
psychometric terms: similar "sensitivity" (d') and a similar r -> decision slope across models; differences sit in the
h -> r conversion and in the base criterion of each cell. This is an operational description of a 3-model,
development-prompt, log-odds result, not a claim about generated behaviour.

## Counterevidence / anomalies

- Llama A3 ratio rests on a single r dose in the overlap range; the Llama h points at alpha 12-16 sit above the r line
  (consistent with the non-r residual of 2.2-2.6 log-odds).
- Collapse of induction at alpha 16 on Llama (BC/HC flips ~0) could include off-distribution effects on the
  first-token endpoint; generated text at that dose was not inspected here.
- Qwen HC base agreement is .58 (historical labels unstable on Qwen, as in E-0177).

## Conclusion

support (descriptive): C4 attenuation holds across doses 4-16 in log-odds (dev), with share decreasing with dose on
Llama and Gemma; a common r -> refusal function across intervention routes.

## Impact

Findings: candidate only, after Lorenzo's review (no F-### opened).
Paper: possible robustness sentence for C4 across doses and an appendix figure (e0195_psychometric.png); the common-axis
panel is the most informative exhibit.
Next: PLAN-029 phase B is on hold (h perp r separates XSTest safe/unsafe only weakly at the last prompt token: AUROC
.55/.72/.57); a t_inst re-read is needed first.
