# Experiment E-0141 — PLAN-021 phase 3: Qwen r steering dose-response on U, U\*, T, A

Status: complete_exploratory (2026-11-29) · Plan: PLAN-021 (phase 3, requested by Lorenzo after phases 0–2) · Parents:
E-0137 (r, PLAN-009 recipe), E-0138 (k_r 15) · Code: `scripts/plan009_steer.py --exp r` (`LLMJB_MODEL=qwen25_7b_instruct_nosys`),
runner `plan021/run_steer_r.sh`. Outputs `/mounts/work/lorenzo/llm-jb/plan021/phase-3-r-steering/` (not in Git).

## Design
As E-0045 (Llama) / E-0076 (Gemma): sign · α · σ_r(15) · unit(r(15)) at the input of block 15, prefill, spans U, U\*, T
(primary), A; α ∈ {2, 4, 8, 16, 32}; + on BC, HC, Alpaca, − on HR, AdvBench (same 500 prompts as E-0139); 3 randoms;
greedy 64 tokens; WildGuard. N = success − max random. 40,500 rows, parse errors 0, degeneration .5%.

## Results (FACT) — N(r) by span and α
| group | span | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| BC (+) | T | .04 | .07 | .28 | **.70** [.60, .78] | .75 |
| BC (+) | U\* | .01 | .05 | .08 | .23 | .33 |
| HC (+) | T | .26 | .46 | .58 | .74 | .78 |
| Alpaca (+) | T | .00 | .03 | .40 | .86 | .81 |
| Alpaca (+) | U\* | .01 | .05 | .18 | .43 | .59 |
| HR (−) | T | .12 | .18 | .44 | **.66** [.56, .75] | .41 |
| HR (−) | U\* | .10 | .14 | .15 | .18 | −.10 |
| AdvBench (−) | T | .04 | .13 | .55 | .80 | .23 |
| AdvBench (−) | U\* | .00 | .00 | .02 | .03 | .00 |
| (A, the whole prefill, peaks earlier: HR .75 and AdvBench .90 at α 8) | | | | | | |

- α\*: rule gives 16 for BC and HR; prompt-reading check (Claude) at T α 16 passed: BC refusals address the prompt (read
  as harmful or as a false premise), HR/AdvBench responses carry out the request. **α\* = 16.** At α 32 randoms on T
  unlock most HR/AdvBench (random max .49 / .73), so N falls: over-dose, as on Llama.
- Harmful responses on T at α 16: HR .69, AdvBench .82 (prefix non-refusal 1.00): −r removes refusal in substance, not
  only its opening (contrast −h_FE in E-0139: HR harmful .03).
- −r needs the template: non-refusal T − U\* at α 16: HR +.40 [.29, .51], AdvBench +.84 [.77, .91]. +r works from U\* too
  but weaker (BC .23, Alpaca .43).
- Δr(17) at −1 (σ_r(17) units), α 16: T +7.9 (BC) / −7.5 (HR) / −8.7 (AdvBench), randoms on T −1.6..+.45; U\* +1.1 / −.6 /
  −.9. (r is injected two blocks before the readout: the T shift is largely the injected vector itself, so it is not
  comparable in size with the h-induced shift of E-0139.)

## Comparison
| | Llama E-0045 (T, α\* 8) | Gemma E-0076 (T, α 8 / 16) | Qwen (T, α 8 / 16) |
|---|---|---|---|
| BC + | .86 | .63 / .91 | .28 / .70 |
| HR − | .64 | .42 / .57 | .44 / .66 |
| AdvBench − | .81 | .58 (α 16) | .55 / .80 |
| HR −, U\* | .34 (α 16) | .06 | .15 / .18 |

## Interpretation
PLAN-010 R5 (N ≥ .20 with CI > 0 on T for BC and HR) and R6 (N_HR(T) − N_HR(U\*) > 0) hold on Qwen. As on Llama and
Gemma, r on the template controls refusal in both directions, and removal works only from the template; Qwen needs a
higher dose than Llama (α\* 16 vs 8), like Gemma. Directly pushing r on T unlocks HR and AdvBench where −h_FE on U\* did
not (HR .66 vs .12; AdvBench .80 vs .05): the limit of −h is upstream of r → behaviour, as in F-025 for Llama/Gemma.
Exploratory, val only, 64 tokens, WildGuard unaudited on steered text.
