# Experiment E-0142 — PLAN-021 phase 4: Qwen clamp of r under h_FE steering (D3 design)

Status: complete_exploratory (2026-11-29) · Plan: PLAN-021 (phase 4, requested by Lorenzo) · Parents: E-0139 (α\* 16),
E-0138 (k_FE 13), E-0137 · Code: `scripts/plan009_clamp.py` with `LLMJB_MODEL=qwen25_7b_instruct_nosys` (runner
`plan021/run_clamp.sh`, `run_clamp_full.sh`). Outputs `/mounts/work/lorenzo/llm-jb/plan021/phase-4-clamp/` (not in Git).
Tables: `clamp.csv`, `metrics.json`.

## Design
As E-0078 (Gemma). Steered run: ±16 · σ(h_FE, 13) · h_FE(13) on U\* at block 13 (the exact phase-2 vector, σ 3.38),
prefill, signs as phase 2. Reference run: no steering, teacher-forced on the steered tokens. Clamp: rank-1 r(l) (PLAN-009
recipe) set to the reference projection at layers 14..27 ("dist") or 14 only ("k11" label), on T_pre (primary), T, G or
U\*; rank-2 span{r_H, r_B}; 3 random rank-1 and 3 random rank-2 clamps per position; full state on T; clamp without
steering. Groups BC, HR, HC (100 each, phase-2 prompts), Alpaca, AdvBench (primary and T only). A = (E_none − E_clamp) /
E_none, paired bootstrap 2000, only when the CI of E_none excludes 0. 64 tokens, WildGuard.

## Checks
14,000 rows, parse errors 0, degeneration 0. Clamp without steering = baseline tokens 100/100 (BC, HC, HR). E_none
reproduces E-0139 at α 16 (BC .52, HR .24 vs .52 / .27). Deviation: the smoke score crashed on its summary line (with 2
prompts per group no E_none CI excludes 0, so no A column); summary made tolerant of the missing column (no change when
A exists), smoke rescored (checks 2/2), then the full run.

## Results (FACT) — attenuation A of the h_FE effect
| clamp | BC (E_none .52) | HR (E_none .24) | HC (E_none .73) |
|---|---|---|---|
| r, dist, **T_pre** (primary) | **.87 [.76, .95]** | .63 [.35, .90] | .47 [.35, .58] |
| r, dist, T | .92 [.84, .98] | .67 [.41, .94] | .56 [.45, .67] |
| r, dist, G | .67 [.52, .80] | .21 [−.17, .50] | .11 [.01, .21] |
| r, dist, U\* | .52 [.37, .66] | −.25 [−.75, .06] | .29 [.16, .41] |
| span{r_H, r_B}, dist, T_pre | .87 [.76, .95] | .63 [.35, .90] | .49 [.38, .61] |
| r, block 14 only, T_pre | .27 [.12, .42] | .00 | .08 |
| full state, dist, T | 1.00 | 1.00 | .99 |
| random (max of 6 per position) | ≤ .08 | ≤ .04 | ≤ .04 |

Alpaca: E_none .38, A(T_pre) .97, A(T) 1.00. AdvBench: E_none .08 [.03, .14], A 1.00 (small effect). Harmful responses
under steering are rare (HR .01, AdvBench .02) and vanish under the T_pre clamp.

## Comparison with Llama and Gemma (A, r, dist)
| | Llama h (E-0046) | Gemma h_FE (E-0078) | Qwen h_FE |
|---|---|---|---|
| BC, T_pre | .65 | .46 [.34, .57] | .87 [.76, .95] |
| BC, T | .71–.73 | .70 | .92 |
| HR, T_pre | .35 | .87 | .63 |
| BC, U\* | ≈ 0 | .21 | .52 |
| randoms | ≈ 0 | ≤ .01 | ≤ .08 |

## Interpretation
PLAN-010 R7 analogue (BC: lower CI of A(T_pre) ≥ .3 and A > max random) is met on Qwen, more strongly than on Llama and
Gemma: holding r at its unsteered value on the template removes most of the refusal that +h_FE induces on benign prompts
(and nearly all of it on Alpaca). R8 analogue (U\* clamp ≈ 0) is not met: on Qwen clamping r on the instruction tokens
already removes half of the BC effect (Gemma .21, Llama ≈ 0), so part of the r-mediated route starts on U\*. As in the
other models the clamp must span blocks 14–27 (block 14 alone .27) and the generated positions matter less than the
template. Exploratory, val only, 64 tokens, WildGuard unaudited on steered text, one dose.
