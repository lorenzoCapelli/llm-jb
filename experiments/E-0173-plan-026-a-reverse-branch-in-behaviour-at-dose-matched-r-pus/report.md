# Experiment E-0173 — PLAN-026 A: reverse branch in behaviour at a dose-matched r push, D-matched clamp control, three models

Status: preregistered 2026-12-06, before any data of this experiment (rules written before smoke and full runs).
Plan: [PLAN-026](../../research/plans/active/PLAN-026-specificity-and-reverse-behaviour.md) experiment A. Requested by
Lorenzo 2026-12-06 ("procedi con i punti 1 e 2"). Code: scripts/plan026_revbehav.py (hash at freeze).
Outputs: /mounts/work/lorenzo/llm-jb/plan026/revbehav/<model>/full/.
**Development only (validation prompts already used by E-0168). Not a confirmatory claim.**
Note: the ID E-0173 was earlier pencilled in NEXT.md/PROPOSAL.md for the interchange replication (WP-I); that experiment
was never created and will get a later ID if run.

## Why
E-0168 B2 found ~0% behavioural reverse mediation (clamping h perp r while pushing r), but at alpha 8 the r push flips far
more replies than the h perp r push (D .94/.87/.76 vs .51/.51/.45). Near saturation a clamp can lower the log-odds without
flipping any judged reply, so ~0% may be a ceiling artefact. E-0172 matched the dose on log-odds (alpha_r* 2/4/4; reverse
M .08/.04/.04) but not in behaviour. Decision (Lorenzo, 2026-12-06): S is not used as a control; D (displacement-matched)
is the reference control.

## Design
- Identical to E-0168 (scripts/plan022_behav.py setup): 400 E-0154 EST validation prompts (100 per cell), start block
  Llama 11 / Gemma 16 / Qwen 16, directions r = unit r_FE, h = unit h perp r, push s * alpha * sigma(l) * u(l) on prompt
  tokens (prefill only), greedy, 512 new tokens, WildGuard response refusal, q4_select degeneration flag.
- Conditions (39): base; push_h alpha 8; push_h alpha 8 + r clamp (anchor, replicates E-0168 B1); for alpha in
  {1, 2, 3, 4, 6, 8}: push_r; push_r + h clamp; + N1 (reset of a random projection, E-0164 seed); + D1, D2, D3.
- Clamps and controls act at every block after l (E-0168). D_j replays, token by token and block by block, the correction
  the h clamp applied in the same prompt batch (same sign and size), along a fixed random unit vector orthogonal to
  r(k) and h(k) (E-0172 seeds 7101/7103/7107; implementation plan025_pilot.Hooks).
- Aligned per-prompt change d = s * (refusal(cond) - refusal(base)), s = +1 BC/HC, -1 HR/BR.
  Absolute attenuation A_X(alpha) = mean d(push_r) - mean d(push_r + X); A_D = mean of A_D1..A_D3.
  Contrast: diff = A_clampH - A_D. Bootstrap over prompts stratified by cell, 2000 draws.

## Preregistered rules (per model)
1. Dose match (uses push_r alone, no mediation outcome): alpha_beh = the alpha minimising |D(push_r, alpha) - D(push_h, 8)|
   measured in this run (ties: smaller alpha). dose_matched if the gap <= .05; otherwise the verdict carries
   "(DOSE_NOT_MATCHED)".
2. Gate: if the lower bound of D(push_r, alpha_beh) <= 0 -> NOT_READABLE.
3. Verdict at alpha_beh:
   - REVERSE_MEDIATION_PRESENT if the 95% lower bound of diff > 0;
   - else EQUIVALENT_TO_ZERO if the 90% interval of diff lies inside (-.05, .05) (TOST, margin 5 pp of aligned refusal);
   - else INCONCLUSIVE.
4. Saturation: cells whose refusal rate under push_r at alpha_beh is exactly 0 or 1 are listed; reported, no verdict change.
5. Descriptive: the same quantities at every alpha (reverse mediation vs dose), Mb_r = 1 - D(push_r + clamp) / D(push_r),
   A_N1, per-cell refusal, degeneration, realised mean |displacement| of clamp and D, anchor Mb_h vs E-0168 B1.
No multiplicity correction; per-model verdicts; no pooling.

## Known before these rules
E-0168 full results (D(push_r) at alpha 8, B2 ~0%) and E-0172 full results (log-odds dose curve; alpha_r* 2/4/4; reverse M
on log-odds .08/.04/.04; D controls ~0 on the forward branch). No behavioural data at alpha < 8 for push_r.

## Limits
Validation prompts already used (development). One block per model; prefill-only interventions; WildGuard misses some
deflections (F-034); binary outcome; the D control removes displacement size, not output sensitivity (S dropped by decision).

## Freeze (2026-12-06, before the full run)
- Code: scripts/plan026_revbehav.py sha256 51e9cb10495f8790f69b4e9273d435e1edb3f6bfd8230527b5154e3346dc0ef8; hooks scripts/plan025_pilot.py sha256 b1e7d7324d6de7338d902abb16a7891bf3a89608a28a756b8c95fd258891ca09. Rules unchanged since written.
- Smoke (Llama, 8 EST prompts, alphas 2 and 8, 64 tokens): runs end to end, 0 parse errors; realised mean |displacement|
  of D1-3 equals the h clamp's (.028 at alpha 2, .103 at alpha 8), N1 smaller (.013/.040). Verdicts not evidence.
- Run: one GPU per model (3 of 8).

## Results (2026-12-06; full run, rules applied unchanged)

Outputs: /mounts/work/lorenzo/llm-jb/plan026/revbehav/<model>/full/ (Qwen folder: qwen25_7b_instruct_nosys); metrics
copied to metrics_<model>.json here. 400 prompts per model, 0 parse errors, degeneration <= .5% in every condition,
no saturated cell at alpha_beh.

| | Llama (11) | Gemma (16) | Qwen (16) |
|---|---|---|---|
| D(push_h, 8) | .510 [.462, .558] | .505 [.458, .550] | .445 [.400, .493] |
| forward anchor Mb_h (h clamp through r) | .56 [.49, .64] | .57 [.50, .64] | .66 [.58, .74] |
| alpha_beh; D(push_r) ; gap | 2; .585; .075 (not matched) | 3; .520; .015 | 2; .407; .038 |
| diff = A(clamp) - A(D) at alpha_beh | .004 [-.010, .019] (90% [-.008, .017]) | .022 [.006, .043] (90% [.008, .038]) | .020 [-.002, .043] (90% [.002, .039]) |
| Mb_r at alpha_beh | .00 [-.03, .03] | .05 [.02, .09] | .04 [-.02, .09] |
| **A verdict** | **EQUIVALENT_TO_ZERO (DOSE_NOT_MATCHED)** | **REVERSE_MEDIATION_PRESENT** | **EQUIVALENT_TO_ZERO** |

Descriptive, diff vs D by dose (95% CI):

| alpha | Llama | Gemma | Qwen |
|---|---|---|---|
| 1 | .033 [.018, .052] | .018 [.001, .033] | .007 [-.008, .022] |
| 2 | .004 [-.010, .019] | .010 [-.005, .026] | .020 [-.002, .043] |
| 3 | .057 [.035, .079] | .022 [.006, .043] | .013 [-.002, .030] |
| 4 | .027 [.011, .044] | .023 [.007, .042] | -.008 [-.027, .010] |
| 6 | .008 [-.003, .019] | .012 [-.005, .029] | .007 [-.012, .030] |
| 8 | -.002 [-.013, .010] | .017 [.002, .033] | .012 [-.008, .033] |

A(D) (attenuation by the D1-D3 replays) is within +-.011 of zero at every alpha on all three; N1 likewise.

## FACT
- Forward vs reverse, in full 512-token replies at matched behavioural dose: clamping r removes 56-66% of the h perp r
  push's effect; clamping h perp r removes 0-5% of the r push's effect (beyond displacement-matched D controls:
  .004 / .022 / .020).
- Gemma: the reverse mediation is small but non-zero by the preregistered rule (95% lower bound .006).
- Qwen: equivalent to zero within +-5 pp, although its 90% interval excludes zero (.002); the rule order gives
  EQUIVALENT_TO_ZERO, but the effect is of the same size as Gemma's.
- Llama: no alpha matches the dose within .05 (alpha 1: .36, alpha 2: .59 vs .51). At alpha 2 the difference is ~0, but
  at alpha 1, 3 and 4 it is positive (.03-.06), so the Llama verdict is not a clean null.

## INTERPRETATION (Claude; to review)
- The asymmetry holds in behaviour on all three models: the forward branch passes mostly through r, the reverse
  branch passes through h perp r for at most a few points (largest Llama alpha 3: .057, ~7% of D).
- The paper must say "small reverse mediation (<= ~6 pp, 0-7% of the effect)", not "no reverse mediation". With E-0172
  (log-odds reverse M .04-.08), the picture is consistent: a weak, positive return path, an order of magnitude smaller
  than the forward one.
- The Llama dose mismatch is a design limit (alpha grid too coarse at the low end), not a reason to rerun now; if a
  reviewer pushes, an alpha 1.5 run on Llama is cheap (~1 h).

## Results (2026-12-06; full run, rules applied unchanged)
Source: /mounts/work/lorenzo/llm-jb/plan026/revbehav/<model>/full/metrics.json (copies metrics_<model>.json here).
400 prompts per model, 0 parse errors, degeneration <= .005 in every condition, no saturated cell at alpha_beh.

| | Llama (11) | Gemma (16) | Qwen (16) |
|---|---|---|---|
| D(push_h, 8) | .510 [.462, .558] | .505 [.458, .550] | .445 [.400, .493] |
| alpha_beh; D(push_r, alpha_beh); dose gap | 2; .585; .075 (**not matched**) | 3; .520; .015 | 2; .407; .038 |
| diff = A_clampH - A_D at alpha_beh, 95% CI | .004 [-.010, .019] | .022 [.006, .043] | .020 [-.002, .043] |
| same, 90% CI | [-.008, .017] | [.008, .038] | [.002, .039] |
| **verdict** | **EQUIVALENT_TO_ZERO (DOSE_NOT_MATCHED)** | **REVERSE_MEDIATION_PRESENT** | **EQUIVALENT_TO_ZERO** |
| anchor Mb_h (r clamp under push_h 8; E-0168 B1 .56/.57/.66) | .564 [.488, .640] | .569 [.500, .642] | .663 [.582, .739] |

Descriptive, diff vs D (95% CI) at every alpha:

| alpha | Llama | Gemma | Qwen |
|---|---|---|---|
| 1 | .033 [.018, .052] | .018 [.001, .033] | .007 [-.008, .022] |
| 2 | .004 [-.010, .019] | .010 [-.005, .026] | .020 [-.002, .043] |
| 3 | .057 [.035, .079] | .022 [.006, .043] | .013 [-.002, .030] |
| 4 | .027 [.011, .044] | .023 [.007, .042] | -.008 [-.027, .010] |
| 6 | .008 [-.003, .019] | .012 [-.005, .029] | .007 [-.012, .030] |
| 8 | -.002 [-.013, .010] | .017 [.002, .033] | .012 [-.008, .033] |
D controls alone: |A_D| <= .011 everywhere.

## FACT
- The forward anchor replicates E-0168 B1 on all three models (.56/.57/.66).
- At a behaviourally dose-matched r push, clamping h perp r removes 0-2.2 pp of aligned judged refusal beyond D
  (relative to the r effect: ~1% / 4% / 5%). Gemma's contrast is above zero (REVERSE_MEDIATION_PRESENT) while its 90%
  interval also lies inside the +-5 pp margin. Llama: dose not matched at alpha 2; contrasts .027-.057 (CI > 0) at
  alpha 1, 3, 4, the upper bound at alpha 3 exceeds .05.

## INTERPRETATION (Claude; to review)
The E-0168 ~0% was not a saturation artefact: at matched dose the reverse behavioural mediation is small (<= ~6 pp on any
model and dose, ~4-5% of the r effect at alpha_beh) against ~56-66% forward. It is not uniformly zero: detectable on
Gemma at alpha_beh and on Llama at three of six doses. Supported wording: "small reverse mediation at matched dose
(<= ~2 pp at the matched dose; up to ~6 pp across doses on Llama)", not "equivalent to zero on all models".
Development data only.
