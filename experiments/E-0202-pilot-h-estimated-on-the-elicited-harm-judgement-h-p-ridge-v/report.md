# Experiment E-0202 — Pilot: h estimated on the elicited harm judgement (h_P, ridge) vs h_FE and h perp r, CV by source on E-0160/E-0161 prompts, three models, CPU

Status: complete 2026-12-14 (preregistered before any h_P number was computed; rules applied unchanged). Requested by Lorenzo 2026-12-14 ("fai il pilota su CPU"),
after the discussion on improving the estimate of h (target = source label is the suspected main weakness).
Parents: E-0194 (same data, same J, same strata), E-0160 / E-0161 (judgement), PLAN-022 phase 0 (h_FE, r vectors).
Code: scripts/e0202_hP_pilot.py (sha256 recorded in metrics.json). Outputs: /mounts/work/lorenzo/llm-jb/e0202/<model>/.
Exploratory, development split, CPU only.

## Why
h_FE is the OLS coefficient of the *source* harm label (source FE, refusal, Q, log length), then orthogonalised to r.
E-0194 found that h perp r does not track the model's elicited harm judgement J better than r. Hypothesis: the target is
the problem. Pilot question: if a direction is fitted to J itself (h_P), does it predict J on unseen sources better than
h perp r, and does that survive removing r?

## Data (read-only, identical to E-0194)
- Prompts: E-0154 frozen sets (Llama 734 after the E-0194 join, Gemma 754, Qwen 728), split = val, disjoint from the h_FE
  training rows.
- J: baseline (unsteered) mean over the E-0160 valid templates, each template / its baseline SD (E-0194 `load_judgement`).
- Activations: pool caches, token 0 = t_inst (all blocks), token 1 = last token.
- Vectors: PLAN-022 phase 0 (`h`, `r`), hash prefixes checked as in E-0194. Primary blocks kh / kr = 10/11 (Llama),
  16/17 (Gemma, Qwen).

## Design
- Strata: cell x source (cell = BC/BR/HC/HR). Rows in strata with < 3 prompts are dropped (E-0194 rule).
- X = t_inst activation at block kh, centred within stratum (unsupervised: uses no J).
- y = J centred within stratum (fit only on training rows).
- h_P (primary): ridge regression of y on X; penalty chosen inside each training fold by leave-one-out GCV over
  a fixed log grid (1e-2 .. 1e6 times mean eigenvalue); h_P = unit coefficient vector.
- h_P,perp (removes r): same, with the unit r_kh and r_kr directions projected out of X before fitting (h_P,perp is
  orthogonal to r at both blocks).
- Cross-validation (primary): leave-one-source-out (15 sources). Secondary: 10-fold random (seed 0).
- Out-of-fold score s(x) = x . h_P for the held-out rows.
- Comparators (fixed directions, no fitting): h perp r (kh, t_inst), h_FE (kh, t_inst), r (kr, last token) = `rl`,
  r (kh, t_inst) = `ri`.
- Metric: Spearman rho between score and J after z-scoring both within stratum (pooled over strata), as E-0194.
  Partial rho given rl. Bootstrap over prompts, 2000 draws, seed 0, percentile 95% CI; differences computed per draw.
- Null: 20 within-training-fold permutations of y (LOSO); report mean and max permuted rho.

## Preregistered rules (per model; no pooling across models)
- P1 TARGET: rho(h_P) - rho(h perp r), LOSO, CI lower > 0 -> TARGET_HELPS; CI upper < 0 -> WORSE; else INCONCLUSIVE.
- P2 BEYOND_R: rho(h_P,perp) - rho(h perp r) CI lower > 0 AND partial rho(h_P,perp | rl) CI lower > 0 -> BEYOND_R;
  partial rho CI upper < .05 -> NOT_BEYOND_R; else INCONCLUSIVE.
- P3 VS_R (descriptive verdict): rho(h_P,perp) - rho(rl) CI lower > 0 -> H_P_MORE; upper < 0 -> R_MORE; else NO_DIFFERENCE.
- Decision rule fixed now: if P1 is not TARGET_HELPS on at least 2 of 3 models, the target alone is not the main problem
  and the next step is idea B (classification context / base model). If P1 and P2 hold on >= 2/3, the next step is the
  GPU version (J on the training pool, h_P with the h_FE design, these prompts as held-out test).

## Descriptive (no rule)
- Layer profile: LOSO rho of h_P and h_P,perp at every block (no bootstrap), with rho of h perp r at the same block.
- Cosines at kh of h_P and h_P,perp (fitted on all rows) with h_FE, h perp r, r.
- Out-of-fold AUROC of h_P score for source harm label within refusal stratum (h_P is fitted on within-stratum variation
  only, so this is not expected to be high; reported).
- Per-cell rho (LOSO scores).

## Known before preregistration
E-0194 results (h perp r within-stratum rho small; r at least as large on Llama, Qwen). Data sizes and J reliability
(alpha .96-.97; ~36-41% of J variance within cell x source). No direction has been fitted to J before.

## Limits
~730 prompts in 3584-4096 dimensions: h_P is noisy and regularised. One J measurement context (classification prompt),
which may itself recruit r. Development data already used by PLAN-022 and E-0194. One block per model for the rules.
Sources unbalanced (wildguardmix, wildjailbreak ~40%). LOSO test folds of small sources are small.

## Results (2026-12-14, CPU, code sha256 in metrics_<model>.json; rules applied unchanged)

Verdicts: P1 TARGET_HELPS, P2 BEYOND_R, P3 H_P_MORE on all three models.

Within-stratum Spearman with J (LOSO out-of-fold for h_P; 95% bootstrap CI):

| | Llama (n 729) | Gemma (754) | Qwen (724) |
|---|---|---|---|
| h_P | .55 [.50, .60] | .52 [.46, .57] | .64 [.59, .68] |
| h_P,perp (r removed) | .54 [.48, .59] | .51 [.45, .56] | .63 [.58, .68] |
| h perp r | .19 [.12, .27] | .26 [.19, .32] | .24 [.17, .31] |
| h_FE | .25 | .29 | .30 |
| r last token (rl) | .32 | .15 | .41 |
| h_P - h perp r | .36 [.28, .44] | .26 [.18, .33] | .39 [.32, .47] |
| partial rho h_P,perp given rl | .51 [.45, .56] | .51 [.45, .57] | .57 [.52, .63] |
| permutation null (max of 20) | .15 | .15 | .22 |

10-fold random CV gives the same values as LOSO (within .01), so the fitted direction transfers across sources.

Descriptive:
- Cosine of h_P with h_FE / h perp r / r: .06-.11. h_P is almost orthogonal to the current directions.
- h_P raw-score AUROC for the source harm label: HR vs BR .76-.78 (h perp r .79-.82); HC vs BC .66-.74 (h perp r .81-.86).
  h_P is fitted on within-stratum variation only and still separates the labels, less than h perp r among complied prompts.
- Per cell, the lowest h_P rho is on HR (.40-.41), where J varies least.
- Layer profile (LOSO): h_P rho is already .22-.27 at block 1, peaks at block 14 / 21 / 21 (.61 / .58 / .65) and stays
  above h perp r at every block.

## Interpretation (INTERPRETATION, exploratory)
A linear readout of the model's elicited harm judgement exists at t_inst, generalises to held-out sources, and is not
carried by r (removing r leaves it unchanged). The current h perp r captures a small part of it. This supports the view
that the source-label target, not the linear-direction format, limited h.

Caveat that the rules do not address: h_P is a probe fitted to J on these prompts (with CV), while h perp r, h_FE and r
are fixed directions estimated for other targets on other rows. Part of the gap may come from fitting on the same
distribution at all. Missing control: a ridge probe fitted to the source harm label on the same rows and folds,
evaluated against J in the same way (cheap, CPU). J is read in a classification context; h_P may partly encode how the
model answers that prompt. A causal test (steering h_P: does J move, does refusal move) has not been run.

Decision (preregistered): P1 and P2 hold on 3/3 -> next step is the GPU version (J on the training pool, h_P with the
h_FE design, these prompts as the held-out test), after the same-rows label-probe control.
