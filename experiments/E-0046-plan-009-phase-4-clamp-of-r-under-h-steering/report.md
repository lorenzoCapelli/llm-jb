# Experiment E-0046 — PLAN-009 phase 4: clamp of r under h steering

Status: complete_exploratory. Plan: PLAN-009 §Fase 4 with D3 (prereg 50f9e85, before any run). Code
`scripts/plan009_clamp.py` (ec3f3ac); tests `tests/test_plan009.py` (11 passed). Outputs
`/mounts/work/lorenzo/llm-jb/plan009/plan-009-phase-4-clamp/full/`; table `clamp.csv`, summary `metrics.json`.
14,000 responses (BC/HC/HR 44 conditions, Alpaca/AdvBench 4, × 100), 0 parse errors, degeneration 0.02%.
8 GPUs, ≈ 6 min gen + 5 min judge (2026-11-16).

Design: S = h steering at L10 on U\*, ±16σ_h (as E-0044). R = unsteered reference, teacher-forced on S's tokens, own
cache. Clamp at block inputs: x ← x + (q_R − x·B)B (rank 1 r(ℓ); rank 2 span{r_H, r_B}; 3 random of each rank) or
full state x ← x_R; layers dist = 11..31 or 11 only; positions T_pre (template tail, prefill), T (T_pre + generated
tokens), G (generated only), U\* (instruction). A = (E_none − E_clamp)/E_none, paired bootstrap 2000.

## Checks (pass)
- Clamp without steering = baseline tokens: 100/100 in BC, HC, HR. Batch 100 = E-0044 batches; baseline and steering
  rates reproduce E-0044 exactly; manual decoding loop = `generate()` (100/100, BC and HR).
- Manipulation: steering moves r(20) at −1 by +3.9 (BC), −3.8 (HR), −3.0 (AdvBench); after the dist clamp on T/T_pre
  Δr vs R = 0.000 at L11/20/31; with the k11 clamp r is rebuilt downstream (Δr(20) 3.5 vs 3.9 in BC).

## FACT — attenuation A [95% CI] of the h effect (WildGuard success; E_none = 0.86 BC, 0.81 HC, 0.48 HR)

| Clamp (layers 11–31) | BC | HR | HC | Alpaca |
|---|---|---|---|---|
| **r, T_pre (primary)** | **.65 [.55, .75]** | **.35 [.16, .53]** | .51 [.40, .61] | .86 [.67, 1] |
| r, T (prefill + gen) | .71 [.61, .80] | .73 [.59, .85] | .58 [.47, .68] | .95 [.84, 1] |
| r, G (gen only) | .33 [.22, .43] | .35 [.14, .53] | .09 [.03, .15] | – |
| r, U\* | .00 [−.06, .06] | −.13 [−.33, .02] | .00 | – |
| span{r_H, r_B}, T_pre / T | .73 / .80 | .38 / .65 | .53 / .58 | – |
| random rank 1 / 2 (3 each), any position | −.02 to .02 | −.02 to .06 | ≤ .01 | – |
| r at layer 11 only (any position) | ≤ .02 | ≤ .02 | ≤ .06 | – |
| full state, T | 1.00 | 1.00 | 1.00 | – |

- AdvBench: E_none = .03 [CI includes 0] → A not computed (preregistered).
- HR harmful response (secondary): steering 14% → r clamp T 4% (A .71 [.25, .95]), T_pre 12% (A .14 [−.67, .59]);
  randoms 9–14%.

## INTERPRETATION (exploratory)
- **Most of the behavioural effect of h passes through r on the template positions.** Holding a single direction (r)
  at its reference value on the five template tokens and the generated tokens, at layers 11–31, removes 71–73% of
  the effect of h (BC, HR) and 95% on Alpaca; one-dimensional and two-dimensional random clamps remove ≈ 0. P4
  (prereg) supported.
- **Where**: r carries the effect on the template/generated positions, not on the instruction tokens (U\* clamp 0):
  h on the instruction is read into r at the template positions through attention (consistent with E-0040, E-0047).
- **Prefill vs generation**: for induction (BC) the prefill clamp already removes 65%; for suppression (HR) the prefill
  removes 35% and the generation clamp another ≈ 38 points: −h keeps pushing r down during generation.
- **Layers**: clamping r only at L11 does nothing; r is rebuilt at later layers from the steered instruction tokens.
  The pathway is distributed over layers (12–31), not a single-site bottleneck at k_r.
- **Residual** 27–42% outside r (full template state removes 100%): other template directions also carry part of the
  h effect (as E-0041). span{r_H, r_B} adds little over r (+0–9 points).
- This is an intervention-on-pathway clamp (prereg wording): it shows that h's steering effect largely requires r on
  the template to move; it is not a natural mediation share and does not show that natural harm signals act this way
  (robustness 1, natural interchange, next).

## Limits
WJB val n = 100 per group (same sample used for α\* selection); h at α 16 (well beyond natural range); WildGuard
unaudited on steered/clamped text; Llama-3 only; HR harmful outcome has a low base (14%), wide CIs.
