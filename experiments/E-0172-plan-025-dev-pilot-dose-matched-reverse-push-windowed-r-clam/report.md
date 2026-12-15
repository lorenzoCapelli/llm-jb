# Experiment E-0172 — PLAN-025 WP-D: development pilot for the confirmation design (dose-matched reverse push, windowed r clamp, matched clamp controls), three models

Status: preregistered 2026-12-04, before any data of this experiment (rules below written before smoke and full runs).
Plan: [PLAN-025](../../research/plans/active/PLAN-025-main-conference.md) WP-D; answers Codex round 31 gaps (a), (b), (c).
Code: scripts/plan025_pilot.py (hash at freeze). Outputs: /mounts/work/lorenzo/llm-jb/plan025/pilot/<model>/full/.
**Development only (validation prompts, already exposed). Nothing here is a confirmatory claim; it fixes choices for WP6.**

## Why
E-0164/E-0168 show h perp r -> r -> refusal mediation and ~0 reverse mediation, but (Codex round 31): (a) the r clamp runs to
the last block, so it may show "r controls output expression" rather than "r carries the harm signal"; (b) the clamp
controls (N1/N2: reset of random projections the push hardly moves) are weak; (c) the reverse push is ~1.7-2x stronger
than the h push in behaviour (E-0168 D .94/.87/.76 vs .51/.51/.45), so M_r ~ 0 may be a saturation artefact.

## Design
- Models and start block l: Llama 11, Gemma 16, Qwen 16 (E-0168). Endpoint: refusal log-odds validated by E-0163
  (Gemma, Qwen, first token) and E-0165 (Llama, two-token keys); forward only, prefill; 400 S1 prompts (100 per cell).
- Directions per block (E-0162/E-0164): r = unit r_FE, h = unit h perp r; push at the input of block l on prompt tokens,
  s * alpha * sigma(l) * u(l), s = +1 BC/HC, -1 HR/BR. Aligned shift d = s * (lo - lo_base).
- Dose: push_h at alpha 4, 8, 12, 16; push_r at alpha 1, 2, 3, 4, 6, 8. 3 norm-matched random pushes per source at 8.
- Clamp of target u over window (l, l+w], w in {1, 2, 4, 8, all}: projection on u(k) reset to its unsteered value.
- Controls over the same window, same run state (delta = the correction the u clamp would apply at that token and block):
  N1/N2 reset of a random projection (E-0164); D1..D3 add delta along a fixed random unit vector orthogonal to r, h;
  S add delta along q_S(k), unit, orthogonal to r(k), h(k), with g(k).q_S = g(k).u(k), g(k) = mean gradient of lo w.r.t.
  the input of block k summed over real tokens, on 400 disjoint dev prompts (E-0154 EST). If |g_perp| < |g.u| the match
  is impossible; q_S = unit g_perp is used and the block is flagged (S_matched_frac).
- Mediation (h push, alpha 8): r clamp at every window; N1, N2, D1-3, S at w = 4 and all. Also r clamp (all) at every h dose.
- Reverse (r push, every alpha): h clamp (all, w 4), N1, D1, S (all); M and absolute attenuation.
- Statistics: bootstrap over prompts stratified by cell, 2000 draws, 95% percentile intervals.
  M = 1 - mean d(push + clamp) / mean d(push). gap_vs_X = M(r clamp) - max M over control set X.

## Preregistered freezing rules (for WP6; development decisions, not hypothesis tests)
1. alpha_r*: the grid alpha whose mean d(push_r) is closest to mean d(push_h, 8) (ties: smaller). WP6 uses alpha_r* for the
   reverse test, after a behavioural check of the match on 100 dev prompts (WP6 calibration; outside this experiment).
2. Controls carried to WP6: D (D1-3) and S always; N1/N2 kept only for comparability with E-0164/E-0168.
3. Window: WP6 reports r clamp at w = 4 (early) and all; early window w = 4 is the primary "carries the signal" test only if
   signal_early_w4 is true here; otherwise "all" is primary and the paper says r's role is shown up to the output.
4. Development signals (descriptive, reported as SIGNAL / NO SIGNAL, no verdict on the thesis):
   signal_r_beyond_D: lower bound of gap_vs_D (all) > 0; signal_r_beyond_S: lower bound of gap_vs_S (all) > 0;
   signal_early_w4: lower bound of M(r clamp, w 4) > 0 and lower bound of gap_vs_S (w 4) > 0.
   Kill/reframe (PLAN-025): if signal_r_beyond_S is NO SIGNAL on all three models, the WP6 claim is reframed before
   confirmation as "r is the output channel of h perp r for refusal" (no "carries the harm signal").
5. Reverse at alpha_r*: M_clampH_all reported with interval; it informs the TOST margin and n in WP-P, no verdict here.

## Known before these rules
E-0162..E-0170 (all results), Codex round 31. No data of this experiment. g(k) not computed yet.

## Limits
Log-odds endpoint (Llama two-token), prefill-only, one start block, validation prompts already used in the S1 sweep;
S matches first-order sensitivity for a uniform displacement, not per token; D/S add delta along a fixed direction, which
also moves the residual off-distribution (as the clamp does, by the same amount).

## Freeze (2026-12-04, before the full run)
- Code: scripts/plan025_pilot.py sha256 b1e7d7324d6de7338d902abb16a7891bf3a89608a28a756b8c95fd258891ca09. Rules above unchanged.
- Smoke (8 prompts, three models) found one design bug, fixed before the full run: D/S computed delta as the correction
  the u clamp *would* apply in the control's own state; since the control does not reset u, that correction accumulates
  (Qwen: mean |delta| 4-6 vs 1.6 for the r clamp). Now the clamp run records the correction it actually applied per
  token and block, and D/S replay it along q (Design wording updated: "actually applied"). Check after the fix: mean
  |delta| identical for clamp, D1-3 and S on all three models (e.g. Qwen 1.59, Gemma 2.38, Llama .12 per token-block).
- S could be matched (|g_perp| >= |g.u|) at every block after l on all three models in smoke.
- Smoke numbers are not evidence (8 prompts) and were not used to change any rule.

## Results (2026-12-04; full run, 400 S1 prompts x 67 conditions x 3 models; code hash verified in meta.json)
Rules applied unchanged. Point [95% bootstrap]. M = fraction of the aligned log-odds shift removed.

| | Llama (11) | Gemma (16) | Qwen (16) |
|---|---|---|---|
| net push h, alpha 8 (vs 3 randoms) | 5.30 [4.96, 5.63] | 6.98 [6.62, 7.35] | 8.04 [7.56, 8.51] |
| M r clamp, all blocks | .77 [.75, .80] | .82 [.81, .84] | 1.00 [.97, 1.02] |
| M r clamp, w 1 / 2 / 4 / 8 | .15 / .23 / .40 / .68 | .07 / .14 / .28 / .61 | .30 / .48 / .72 / .94 |
| M N1, N2 (all) | .00, .00 | .00, .00 | .00, .01 |
| M D1-3 (all) | .03 / .03 / .00 | -.02 / -.06 / -.01 | .12 / -.02 / -.09 |
| M S (all) | .67 [.64, .69] | .82 [.80, .84] | .74 [.72, .76] |
| gap vs D (all) | .74 [.72, .77] | .83 [.82, .85] | .88 [.86, .90] |
| gap vs S (all) | .11 [.09, .13] | .00 [-.02, .02] | .26 [.24, .28] |
| M S (w 4); gap vs S (w 4) | .34; .05 [.04, .06] | .28; .00 [-.00, .01] | .50; .22 [.21, .24] |
| M r clamp (all) at h alpha 4 / 8 / 12 / 16 | .81 / .77 / .71 / .61 | .85 / .82 / .77 / .69 | .98 / 1.00 / 1.01 / 1.02 |
| mean d push_h at alpha 4 / 8 / 12 / 16 | 4.5 / 7.4 / 7.5 / 6.8 | 3.2 / 7.1 / 9.7 / 9.7 | 6.5 / 11.3 / 12.3 / 9.7 |
| mean d push_r at alpha 1 / 2 / 3 / 4 / 6 / 8 | 4.0 / 8.2 / 11.8 / 14.2 / 15.8 / 15.7 | 1.9 / 3.9 / 5.9 / 7.8 / 10.5 / 11.8 | 3.1 / 6.7 / 9.9 / 12.4 / 15.2 / 16.0 |
| rule 1: alpha_r* | **2** | **4** | **4** |
| reverse M h clamp (all) at alpha_r* | .08 [.07, .09] | .04 [.03, .05] | .04 [.03, .04] |
| reverse M h clamp at alpha 8 | .02 [.02, .03] | .03 [.03, .04] | .02 [.02, .03] |
| reverse M of N1 / D1 / S at alpha_r* | .00 / .00 / .03 | .00 / .00 / .01 | .00 / .00 / .01 |
| signal_r_beyond_D | SIGNAL | SIGNAL | SIGNAL |
| signal_r_beyond_S | SIGNAL | **NO SIGNAL** | SIGNAL |
| signal_early_w4 | SIGNAL | NO SIGNAL | SIGNAL |

S could be matched at every block after l on all three models (S_matched_frac 1.0). Realised displacement of D and S equals
the r clamp's per token and block by construction (checked in smoke and in disp_mean_abs).

## Freezing decisions (rules 1-5, applied mechanically)
1. alpha_r* = 2 (Llama), 4 (Gemma), 4 (Qwen); behavioural check of the match on 100 dev prompts still due (WP6 calibration).
2. D and S carried to WP6; N1/N2 for comparability only.
3. Early window w 4 is primary for Llama and Qwen; "all blocks" is primary for Gemma.
4. Kill/reframe NOT triggered (signal_r_beyond_S is SIGNAL on 2 of 3 models; the rule required NO SIGNAL on all three).
5. Reverse M at alpha_r*: .08/.04/.04 (log-odds), input to WP-P.

## FACT
- The r clamp removes far more of the h perp r push effect than a random displacement of identical realised size (gap vs
  D .74/.83/.88); the old N1/N2 control is near zero, as Codex round 31 expected.
- A displacement of the same size along a direction with the same first-order log-odds sensitivity (S) removes most of it
  too: .67/.82/.74. r exceeds S on Llama (+.11) and Qwen (+.26), not on Gemma (.00).
- The r clamp effect builds up with the window; at w 4 it is .40/.28/.72.
- At the dose-matched reverse push, clamping h perp r removes 4-8% of the r effect (above N1/D1/S at 0-3%); at alpha 8
  only 2-3%: the reverse share shrinks with dose, consistent with saturation diluting it (Codex round 31 c).
- Forward mediation share also falls with h dose on Llama/Gemma (.81 -> .61, .85 -> .69).

## INTERPRETATION (Claude; to review)
- **The S control is weaker evidence than the preregistration assumed.** S replays the clamp's own signed correction along a
  direction whose first-order effect on the endpoint equals r's (averaged gradient). In a locally linear regime ANY
  mediator replaced this way gives the same output change, so gap vs S ~ 0 does not by itself show that r "only" acts as
  an output lever; gap vs S > 0 shows that the r correction does more than its average first-order leverage predicts
  (token- or prompt-specific sensitivity, or nonlinearity). What S does show: on Gemma, the r clamp is fully accounted for
  by its average output leverage; the "r carries the harm signal" reading must then rest on other evidence (E-0162: the
  push moves r specifically; interchange WP-I), not on clamp attenuation alone. To be raised with Codex before WP6.
- Reverse mediation at matched dose is small but not zero (4-8% on log-odds). A ±5 pp TOST on judged refusal may pass,
  but on log-odds Llama's 8% is above a 5% share: the "one-way for refusal" wording needs the TOST margin fixed with care.
- The early-window result says that r's correction within 4 blocks after l already removes 28-72% of the effect: r
  carries part of the effect before output-adjacent blocks on all three, though on Gemma not more than S.
