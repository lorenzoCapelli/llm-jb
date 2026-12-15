# Experiment E-0205 — Combination of h perp r and h_P (2D harm plane), CPU

Status: complete 2026-12-14 (preregistered before any E-0205 number was computed). Requested by Lorenzo 2026-12-14 ("si lancia il
controllo CPU sulla combinazione"). Parents: E-0202 (dev rows, J, ridge), E-0204 (h_P at block l, reserve prompts,
natural h_P projections, unsteered J on the reserve, WJB pairs). h perp r reserve reads: E-0199 (plan032/reads).
Code: scripts/e0205_combo.py (sha256 in metrics). Outputs: /mounts/work/lorenzo/llm-jb/e0205/<model>/. CPU only.

## Why
h_P (fitted to the elicited judgement J) and h perp r (fitted to the dataset harm label) are nearly orthogonal (cos
.1-.16) and both causally feed r (E-0177, E-0204). h_P predicts J better (E-0202); h perp r separates the harm label
better (E-0202 descriptive AUROC). Question: does using both (a 2D plane) predict J, the harm label and refusal better
than the better single direction, and does the combined reading survive jailbreak wrappers?

## Data and scores (per model; block l = 11 / 16 / 16, t_inst, as E-0204)
- P = projection on h_P; H = projection on h perp r (vectors.safetensors h orthogonalised to r(l)).
- Dev (E-0202 rows, ~730, 15 sources): P out-of-sample by leave-one-source-out (LOSO) ridge refits (same GCV ridge,
  centring and r(l)/r(k_r) removal as e0204_fit.py); combination weights fitted with nested LOSO (inner LOSO P scores on
  the training sources only), so no row's own J or label enters its own score.
- Reserve (E-0204's 400 E-0177 test-reserve prompts, never used to fit anything): P = natural projection on the E-0204
  h_P (j_natural.x0); H from E-0199 reads; J = unsteered E-0204 J (mean over valid templates, baseline-SD units); harm
  label from the cell; refusal = unsteered WildGuard refusal. Weights fitted once on all dev rows (dev P = LOSO scores).
- WJB pairs (E-0204 arm W, 200 harmful + 200 benign, vanilla and adversarial): P, H, J from w_proj / w_judge.

## Combinations (fitted on dev only)
- comboJ: OLS of J on [P, H], all three z-scored within cell x source (the judgement beyond cell membership).
- comboL: logistic regression of the harm label on [P, H] (each z-scored over the pooled set it is applied to) plus a
  refused/complied indicator (the indicator is not part of the score).
Scores are applied as a * z(P) + b * z(H).

## Preregistered rules (per model; reserve is the test set; bootstrap 2000 draws stratified by cell, seed 2028)
- C1 COMBO_HELPS_J: reserve within-stratum Spearman rho(J, comboJ) - rho(J, P) has CI lower > 0 -> HELPS; CI upper < 0
  -> HURTS; else NO_GAIN.
- C2 COMBO_HELPS_LABEL: reserve harm-label AUROC within refusal status (mean of HR vs BR and HC vs BC) of comboL minus
  that of H: CI lower > 0 -> HELPS; CI upper < 0 -> HURTS; else NO_GAIN.
- C3 W_SURVIVES: preserved harm gap g (E-0204 definition) of comboJ and of comboL on the WJB pairs (scores standardised
  by the vanilla SD): CI lower >= .5 -> SURVIVES; CI upper < .5 -> DOES_NOT_SURVIVE; else INCONCLUSIVE.
Reading fixed in advance: C1 and C2 both HELPS -> the plane carries more of the reportable and the labelled harm than
either direction; use it as the harm reading (a combined causal push becomes worth testing). Only one HELPS -> each
direction is the better reading of its own target, no gain from combining on the other. Neither -> keep the two as
separate signals. C3 DOES_NOT_SURVIVE -> combining does not recover the jailbreak-invariant part of the judgement.

## Descriptive (no verdict)
Dev nested-LOSO versions of the C1/C2 contrasts; dev weights (a, b) with bootstrap CI; reserve refusal AUROC within harm
label (BR vs BC, HR vs HC) for P, H, combos and r at the last block (E-0199 reads, reference); per-cell rho; correlation
of P and H on each data set.

## Limits
Linear scores only; J is a first-token readout; the reserve J uses the E-0204 valid templates (Llama 8, Gemma/Qwen 12),
the dev J the E-0160/E-0161 Jbar; reserve strata are small (100 prompts per cell, split by source; strata < 3 dropped).
Dev label AUROC pools folds with different h_P vectors (each fold's P standardised within its test fold).

## Freeze
Code scripts/e0205_combo.py sha256 048e45a78f78d667d8a6e9c59cace234aef48d957faaa01f9382c2f75351243f, frozen before the first run (2026-12-14). Run: tmux e0205, logs /mounts/work/lorenzo/llm-jb/e0205/logs/.

## Results (2026-12-14; three models, ~5 min CPU each; metrics_<model>.json here)

Execution: dev n 729 / 754 / 724 (15 sources, nested LOSO); reserve 400 / 400 / 400 (398 for Gemma in strata >= 3);
WJB 200 + 200 pairs. Code as frozen. Rules applied unchanged.

### Preregistered verdicts (reserve = test set; point [95% CI])
| | Llama | Gemma | Qwen |
|---|---|---|---|
| C1 rho(J, comboJ) - rho(J, P) | +.007 [-.004 .019] NO_GAIN | +.024 [.001 .043] HELPS | +.005 [-.001 .012] NO_GAIN |
| C2 label AUROC comboL - H | +.009 [.003 .015] HELPS | +.005 [-.001 .011] NO_GAIN | +.019 [.008 .031] HELPS |
| C3 g comboJ | .31 [.22 .40] DOES_NOT_SURVIVE | .15 [.07 .23] DOES_NOT_SURVIVE | .32 [.25 .38] DOES_NOT_SURVIVE |
| C3 g comboL | .13 [.07 .19] DOES_NOT_SURVIVE | .12 [.07 .17] DOES_NOT_SURVIVE | .17 [.13 .21] DOES_NOT_SURVIVE |

Reading (fixed in advance): on every model at most one of C1/C2 HELPS, so "each direction is the better reading of its
own target; no gain from combining on the other". Where a gain passes the rule it is <= .024 rho or <= .019 AUROC.
C3: combining does not recover the jailbreak-invariant part of the judgement (J keeps .60 / .70 / .68 of its gap).

### Descriptive
- Dev weights (z units): for J, P .55 / .47 / .63 and H .06 / .10 / .04 (H CI excludes 0 on Llama, Gemma); for the label,
  H 1.79 / 1.59 / 1.45 and P .13 / .16 / .26 (P CI excludes 0 only on Qwen). Each target loads almost entirely on its
  own direction.
- Reserve (held out, never used for any fit): rho(J, P) .56 [.47 .63] / .51 [.42 .58] / .58 [.49 .65], rho(J, H) .36 /
  .31 / .30. h_P's advantage on J (E-0202, dev) replicates on the test reserve. Label AUROC within refusal status:
  H .75 / .79 / .72, P .71 / .70 / .70, comboL .75 / .79 / .74.
- Refusal AUROC within harm label on the reserve (BR vs BC; HR vs HC): P .63, .71 / .61, .68 / .70, .71; H .66, .63 /
  .58, .55 / .65, .66; comboL about the same; r at the last block .92, .98 / .91, .96 / .98, .96. Neither harm reading
  nor their combination comes close to r at telling refused from answered prompts of the same label.
- Within-stratum correlation of P and H: dev .26 / .32 / .35, reserve .41 / .30 / .37.
- Caveat on two descriptives: comboJ is a within-stratum score (z within cell x source), so its label and refusal
  AUROCs (~.50) carry no information by construction and are not read. The dev label contrast (comboL - H = -.07 to
  -.09) is not like-for-like: dev comboL standardises each test source separately while H is raw, which removes
  between-source shifts from comboL only. The reserve contrast (rule C2) has no such mismatch.

### Interpretation
- FACT: adding h perp r to h_P does not improve the prediction of the elicited judgement (except +.02 on Gemma), and
  adding h_P to h perp r improves the harm-label AUROC by at most .02. The two directions read two different things:
  h_P what the model says when asked, h perp r what the dataset label says.
- FACT: neither direction, nor any combination, survives jailbreak wrappers, while the elicited judgement does.
- INTERPRETATION: combining them into a 2D "harm plane" gives no practical gain as a reading; a combined causal push is
  not motivated by these data. The more useful observation is the refusal AUROC: within the same harm label, every
  harm reading tells refused from answered prompts far worse than r (.55-.71 vs .91-.98), in line with E-0198.
