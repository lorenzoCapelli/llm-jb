# Experiment E-0078 — PLAN-010 phase 4: Gemma clamp of r under h_FE steering (D3 design)

Status: complete_exploratory (2026-11-19) · Plan: PLAN-010 §Fase 4 · Parents: E-0075 (α\*), E-0073 (k_FE, k_r), E-0071
Code: `scripts/plan009_clamp.py` with `LLMJB_MODEL=gemma2_9b_it` (commits f320956, dee206a).
Outputs: `/mounts/work/lorenzo/llm-jb/plan010/phase-4-clamp/` (not in Git). Tables: `clamp.csv`, `metrics.json`.

## Design
Steered run: +/− 16 · σ(h_FE, 16) · h_FE(16) on U\* at block 16 (the exact phase-2 vector, σ 13.80), prefill, signs as
phase 2. Reference run: no steering, teacher-forced on the steered run's tokens. Clamp: rank-1 r(l) (PLAN-009 recipe) set
to the reference projection at layers 17..41 ("dist") or 17 only ("k11" label = k_h + 1), on T_pre (primary), T
(T_pre + generated), G (generated only) or U\*; secondary rank-2 span{r_H, r_B}; 3 random rank-1 and 3 random rank-2
clamps per position; full-state clamp on T; clamp without steering (must equal baseline). Groups: BC, HR, HC (100
each, phase-2 prompts), Alpaca, AdvBench (primary and T only). A = (E_none − E_clamp)/E_none, paired bootstrap 2000,
only when the CI of E_none excludes 0. GPUs 2 and 6 (world 2); smoke passed. 14,000 responses, parse errors 0,
degeneration 0.

## Results (FACT) — attenuation A of the h_FE effect (success = refusal for BC/HC, non-refusal for HR)
| clamp | BC (E_none .81) | HR (E_none .23) | HC (E_none .78) |
|---|---|---|---|
| r, dist, **T_pre** (primary) | **.46 [.34, .57]** | .87 [.72, 1.0] | .46 [.35, .57] |
| r, dist, T | .70 [.60, .80] | .96 [.86, 1.0] | .49 [.38, .60] |
| r, dist, G | .12 [.06, .20] | .57 [.33, .78] | .00 |
| r, dist, U\* | .21 [.13, .30] | .35 [.06, .60] | .13 [.06, .21] |
| span{r_H, r_B}, dist, T_pre | .52 [.41, .63] | .91 [.78, 1.0] | .49 [.38, .60] |
| r, block 17 only, T_pre | .02 [.00, .06] | .13 [−.05, .32] | .01 |
| full state, dist, T | 1.00 | 1.00 | 1.00 |
| random (max of 12 per group) | .01 (hi ≤ .04) | .13 (hi ≤ .29) | .00 |

Checks: clamp without steering = baseline for 100/100 prompts in BC, HR, HC. Alpaca: E_none .72, A(T_pre) .96, A(T)
.97. AdvBench: E_none .09 [.04, .15], A 1.0 (small effect). Harmful responses under steering on HR .11, removed by the
T_pre clamp.

## Replication criteria
- **R7** (BC: lower CI of A(T_pre) ≥ .3 and A > max random A): A .46 [.34, .57], random ≤ .01. **Met**
  (Llama h: T_pre .65, T .71–.73; on Gemma T .70).
- **R8** (U\* and random clamps ≈ 0: CI includes 0 or < .1): randoms met (BC/HC ≤ .01, HR CIs include 0); **U\* not met**
  (BC .21 [.13, .30], HR .35 [.06, .60], HC .13 [.06, .21]; Llama ≈ 0).

## PLAN-010 verdict
Primary criteria R1 (E-0071), R3 (E-0075), R5 (E-0076), R7 (this) are all met → **full replication** by the
preregistered definition. Secondary: R2 descriptive (k_FE 16/42, k_r 20/42), R4 as predicted, R6 met, R8 partly
(U\* clamp not null), R9 and R10 met.

## Interpretation (exploratory)
- The Llama chain replicates on Gemma with the better-identified harm direction: adding h_FE on the instruction tokens
  raises r on the template positions, and holding r there at its unsteered value removes about half of the induced
  refusal on BC/HC in the prefill alone, ~70% (BC) when generated tokens are included, and almost all of the
  (smaller) unlocking on HR. Random clamps do nothing; the full-state clamp removes everything.
- Differences from Llama: (i) the T_pre share on BC is lower (.46 vs .65) and the generated tokens add more (T .70);
  (ii) r on the instruction tokens carries part of the effect (U\* .21 BC, .35 HR) where it was ≈ 0 on Llama. Possible
  reading (not tested): on Gemma h_FE has a larger r-aligned component (cos(h_FE, r(16)) = .25), which the U\* clamp
  removes directly at the injection positions. Phase 2 points the same way: removing the r-aligned part of h_FE cut its
  Alpaca effect from .71 to .22.
- Limits: val only, WildGuard on steered text unaudited by humans, one dose (α 16), rank-1 clamp of the PLAN-009 r
  (not r_FE), no Llama clamp with h_FE (declared in PLAN-010).
