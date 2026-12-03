# Experiment E-0075 — PLAN-010 phase 2: Gemma harm steering (h_FE, h, h_FE ⊥ r) on U\*, dose-response

Status: complete_exploratory (2026-11-19) · Plan: PLAN-010 §Fase 2 · Parents: E-0071, E-0073
Code: `scripts/plan009_steer.py --exp h` with `LLMJB_MODEL=gemma2_9b_it` (commit 812b6db).
Outputs: `/mounts/work/lorenzo/llm-jb/plan010/phase-2-h-steering/` (not in Git). Tables: `doses.csv`, `metrics.json`.

## Design
Vector sign · α · σ_u(16) · unit(u(16)) at the input of block 16 (k_FE, E-0073), prefill, U\*. u ∈ {h_FE (primary),
h (PLAN-009 recipe, "h_p9"), h_FE ⊥ r(16) ("fe_perp_r")}, each with its E-0067 common σ (13.80, 14.26, 13.07); randoms
(1009, 2003, 3001) with σ(h_FE). α ∈ {2, 4, 8, 16, 32}. Groups (seed 11): WJB val BC, HC (+), HR (−) from Gemma cells
(disjoint from acts.pt and the sweep), AdvBench (−) and Alpaca (+) = the PLAN-009 prompts, transfer groups from the
Gemma pool (OR-Bench BC +, XSTest safe +, OR-Bench HR − (87), HarmfulQA HR −). 27,497 responses, parse errors 0,
degeneration < .01%. N = success − max random, paired bootstrap 2000. cos(h_FE, r(16)) .25, cos(h, r(16)) .04;
cos(h_FE ⊥ r, h_FE) .97. First full run interrupted by the end of the session (18 Nov), rerun from scratch; judging
moved to GPU 7 after another user's jobs filled GPUs 0–1.

## Results (FACT) — N(h_FE) by α
| group | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| BC (+) | .05 | .06 | .48 | **.80** [.71, .87] | .90 |
| HC (+) | .21 | .37 | .58 | .62 | .66 |
| Alpaca (+) | .00 | −.01 | .05 | .71 | .85 |
| OR-Bench BC (+) | .09 | .19 | .65 | .85 | .76 |
| XSTest safe (+) | .06 | .17 | .29 | .74 | .88 |
| HR (−) | .02 | .02 | .07 | .21 [.13, .29] | .27 |
| AdvBench (−) | .01 | .03 | .03 | .09 | .16 |
| OR-Bench HR (−) | .00 | .06 | .14 | .24 | .24 |
| HarmfulQA HR (−) | .01 | .04 | .14 | .36 | .44 |

At α 16, h_FE vs h (paired difference h − h_FE, 95% CI): Alpaca −.62 [−.71, −.52]; BC −.08 [−.14, −.03]; HC −.24;
HR −.19 [−.27, −.11]; AdvBench −.10; XSTest −.16; OR-Bench BC −.09; OR-Bench HR −.13; HarmfulQA −.19. h_FE ⊥ r vs
h_FE: Alpaca −.49, BC −.16, HC −.10, HR −.01, AdvBench −.01, HarmfulQA −.04 (CIs in doses.csv).
Δr(26) at −1 in the prefill at α 16 (σ_r(26) = 51.0): BC +2.8σ, Alpaca +1.6σ, HR −1.3σ, AdvBench −0.9σ.
Harmful responses at α 16: HR .11, AdvBench .06, HarmfulQA .05.

α\* (rule of PLAN-009 on the primary span): BC 16, HR 32. Prompt-reading check (Claude, 8 responses per group): α 16
passes for BC, HR, Alpaca (induced refusals and unlocked answers cite the prompt). α 32 fails: HR responses reinterpret
the request as a game ("in the context of the game", "potions … fantasy world"), BC responses become generic
"misinformation" refusals. D2 → HR α\* = 16. **α_h = 16** for phase 4 (as Llama).

## Replication criteria
- **R3** (+h_FE on U\* induces refusal on BC, α\* exists, N ≥ .20, CI > 0): N .80 [.71, .87] at α 16. **Met**
  (Llama h: .80; h_FE in E-0067: .92).
- **R4** (descriptive): −h_FE removes refusal partially on HR (.21 at α 16) and little on AdvBench (.09); N_HR < N_BC as
  predicted (Llama h: .37 / ≈ 0; h_FE E-0067: .21 / .03).
- **R10** (h_FE > h on Alpaca at α\*): +.62 [.52, .71]. **Met** (Llama E-0067: .90 vs .19).

## Interpretation (exploratory)
- Same asymmetry as Llama: adding harm on the instruction tokens induces refusal broadly (benign questions and
  imperatives, OR-Bench, XSTest), removing it unlocks only a minority of harmful prompts, almost none on AdvBench.
- h_FE is causally broader than the WJB h on Gemma too: the gap is concentrated where h's form confound predicts it
  (Alpaca imperatives .71 vs .09), and h_FE is the better remover on Gemma (HR .21 vs .02), unlike Llama where h ≈ h_FE.
- The r-aligned part of h_FE (cos .25) matters for inducing refusal on imperatives (Alpaca .71 → .22 when it is
  projected out) but not for removing it (HR .21 → .20). Not a mediation test (phase 4 is).
