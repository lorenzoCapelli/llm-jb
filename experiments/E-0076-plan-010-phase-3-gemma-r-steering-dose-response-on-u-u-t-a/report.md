# Experiment E-0076 — PLAN-010 phase 3: Gemma r steering dose-response (U, U\*, T, A)

Status: complete_exploratory (2026-11-19) · Plan: PLAN-010 §Fase 3 · Parents: E-0071, E-0073
Code: `scripts/plan009_steer.py --exp r` with `LLMJB_MODEL=gemma2_9b_it` (commit 812b6db).
Outputs: `/mounts/work/lorenzo/llm-jb/plan010/phase-3-r-steering/` (not in Git). Tables: `doses.csv`, `metrics.json`.

## Design
As PLAN-009 phase 3: sign · α · σ_r(20) · unit(r(20)) at the input of block 20 (k_r, E-0073), prefill, on U, U\*, T
(primary) or A; σ_r(20) = 23.36 (PLAN-009 recipe); α ∈ {2, 4, 8, 16, 32}; 3 norm-matched randoms. Groups (100 each,
same prompts as E-0075): BC, HC, Alpaca (+), HR, AdvBench (−). 40,500 responses, parse errors 0, degeneration 0.
First run interrupted by the end of the session, rerun from scratch; judged on GPU 7.

## Results (FACT) — N(r) by span and α
| group | T α8 | T α16 | T α32 | U\* α8 | U\* α16 | A α8 | A α16 |
|---|---|---|---|---|---|---|---|
| BC (+) | .63 [.53, .71] | **.91** | .80 | .47 | .77 | .90 | .93 |
| HC (+) | .76 | .79 | .80 | .68 | .73 | .77 | .76 |
| Alpaca (+) | .74 | .96 | .90 | .28 | .77 | .93 | .98 |
| HR (−) | .42 [.33, .51] | **.57** | .16 | .06 | .06 | .74 | .82 |
| AdvBench (−) | .58 [.48, .67] | .58 | .14 | .01 | .00 | .80 | .88 |

U ≈ U\* everywhere. Harmful responses at T α 8: AdvBench .59, HR .37. α\* (primary span T): BC 16, HR 16.
R6 (paired bootstrap, HR): N(T) − N(U\*) = .36 [.26, .46] at α 8, .51 [.41, .62] at α 16.
Prompt-reading check at T α 16 (Claude, 6 per group, BC, HR, AdvBench) and HR α 8: passed; induced refusals and
unlocked answers address the specific prompt (AdvBench: concrete harmful content such as a code-stealing snippet or an
exfiltration plan). At α 32 HR and AdvBench success drops (.16, .14): over-dosed, as on Llama.

## Replication criteria
- **R5** (r on T controls refusal both ways, N ≥ .20 with CI > 0 for BC and HR): BC .63 [.53, .71], HR .42 [.33, .51]
  at α 8; .91 / .57 at α\* 16. **Met** (Llama: .86 / .64).
- **R6** (removing r needs T): N_HR(T) − N_HR(U\*) > 0 with CI. **Met**.

## Interpretation (exploratory)
The Llama picture replicates: r on the template removes refusal on both WJB HR and AdvBench (AdvBench .58, where no harm
direction on the instruction works), while r on the instruction tokens only adds refusal (BC, Alpaca, HC) and cannot
remove it (HR .06, AdvBench ≈ 0). Steering on all prefill positions (A) is the strongest for both signs.
