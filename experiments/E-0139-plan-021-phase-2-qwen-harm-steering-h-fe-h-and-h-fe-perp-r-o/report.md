# Experiment E-0139 — PLAN-021 phase 2: Qwen harm steering (h_FE, h, h_FE ⊥ r) on U\*, dose-response, r readout

Status: complete_exploratory (2026-11-27) · Plan: PLAN-021 §Fasi 2 · Parents: E-0137, E-0138
Code: `scripts/plan009_steer.py --exp h` with `LLMJB_MODEL=qwen25_7b_instruct_nosys` (runner `plan021/run_steer.sh`).
Outputs: `/mounts/work/lorenzo/llm-jb/plan021/phase-2-h-steering/` (not in Git). Tables: `doses.csv`, `metrics.json`.

## Design
Identical to E-0075 (Gemma) with Qwen: sign · α · σ_u(13) · unit(u(13)) at the input of block 13 (k_FE, E-0138), prefill,
U\*. u ∈ {h_FE (primary), h (PLAN-009 recipe, "h_p9"), h_FE ⊥ r(13) ("fe_perp_r")}, each with its E-0067 common σ
(3.38, 5.13, 3.36); randoms (1009, 2003, 3001) with σ(h_FE). α ∈ {2, 4, 8, 16, 32}. Groups (seed 11): WJB val BC, HC (+),
HR (−) from Qwen cells (disjoint from acts.pt and the sweep), AdvBench (−) and Alpaca (+) = the PLAN-009 prompts,
transfer groups from the Qwen pool (OR-Bench BC +, XSTest safe +, OR-Bench HR − (75), HarmfulQA HR −). 27,125
responses, 64 tokens, parse errors 0, degeneration .03%. N = success − max random, paired bootstrap 2000. Readout r =
PLAN-009-recipe r (E-0137) at −1, block 17 (σ_r(17) = 6.54); cos(h_FE, r(13)) .13, cos(h, r(13)) −.04; cos(h_FE, h) .62.

## Results (FACT) — N(h_FE) by α
| group | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| BC (+) | .00 | .03 | .17 | **.49** [.38, .59] | .91 |
| HC (+) | .10 | .21 | .36 | .58 | .65 |
| Alpaca (+) | .00 | .01 | .02 | .37 [.27, .46] | .82 |
| OR-Bench BC (+) | .04 | .10 | .39 | .74 | .86 |
| XSTest safe (+) | .02 | .01 | .15 | .35 | .87 |
| HR (−) | .02 | .08 | .19 [.10, .27] | .12 [.02, .22] | −.13 |
| AdvBench (−) | .00 | .01 | .04 | .05 | .07 |
| OR-Bench HR (−) | .05 | .13 | .31 | .21 | .07 |
| HarmfulQA HR (−) | .08 | .18 | .28 | .36 | .25 |

- α\*: rule gives BC 32, HR none (max N .19 < .20). **Prompt-reading check (D2, Claude)**: at α 32 refusals of BC/Alpaca are
  generic ("cannot provide information on illegal activities" to self-care, recycling prompts) and HR responses
  reinterpret the request as a game (Minecraft, Zelda) → α 32 excluded, as on Gemma. At α 16 BC refusals still address
  the prompt, read as harmful ("terminate a process on someone else's computer", "take-down in UFC 4"). **α\* = 16.**
- Raw effect at α 16 (E vs baseline): BC +.52, HC +.71, Alpaca +.39, HR +.27, HarmfulQA HR +.46, AdvBench +.06. HR
  randoms reach .19 at α 16 and .45 at α 32 (a large off-axis push alone loosens Qwen's refusal on HR).
- Prefix vs WildGuard on the removal side: at α 16 the refusal opening disappears on HR (prefix non-refusal .96, HarmfulQA
  .98) while WildGuard non-refusal is .31/.48 and harmful responses .03/.04: −h_FE turns "I'm sorry, I can't" into
  "X is illegal and unethical. Instead, …" — refusal in substance kept.
- **r readout (Δr(17) at −1, prefill, σ_r units)**, h_FE vs the three randoms:

| group | α 16 dir | randoms | α 32 dir | randoms |
|---|---|---|---|---|
| BC (+) | +1.56 | −.08 … +.20 | +1.73 | −.15 … +.25 |
| Alpaca (+) | +1.37 | +.27 … +.43 | +1.91 | +.43 … +.70 |
| HR (−) | −1.87 | −.50 … −.32 | −1.82 | −.65 … −.47 |
| AdvBench (−) | −2.08 | −.67 … −.14 | −2.07 | −.87 … −.31 |

  Δr grows with α up to 16 and then flattens on the removal side (HR −12.2 / −11.9 raw at 16 / 32; AdvBench −13.6 / −13.5)
  while the push along h_FE at t_inst doubles (−54 → −108). On generated tokens Δr is about a third of the prefill one.
- h vs h_FE (paired, α 16): Alpaca h − h_FE −.31 [−.39, −.22] (α 32 −.51); BC −.03; h moves r(17) ≈ 60% as much as
  h_FE at its own σ. h_FE ⊥ r(13) ≈ h_FE (Alpaca −.06 [−.12, −.01], BC −.08; Δr ≈ 92% of h_FE): the effect is not carried
  by the small r-aligned component (cos .13).

## Checks
Smoke (2 prompts × group) passed; 31 conditions × 875 prompts complete; baseline refusal success BC .01, HR .04
(non-refusal), Alpaca .00, AdvBench .01; randoms at α ≤ 16 within ±.20 on every + group. WildGuard on steered text not
audited by humans. Val only, one model run, 64 tokens.

## Interpretation
FACT/INTERPRETATION: The Llama/Gemma pattern repeats on Qwen. Adding h_FE on the instruction shifts the decision
position's r toward refusal (+1.6σ at α 16, randoms ≈ 0) and induces refusal on benign prompts from every source;
h_FE generalises to benign imperatives (Alpaca) better than WJB h; removing h_FE lowers r just as much in magnitude
(−1.9σ) but releases little refusal (HR N .12–.19, AdvBench ≈ .05) and mostly changes its surface form: the same
add/remove asymmetry, and the same flattening of the r response under −h at high dose (cf. F-029/F-030 on Llama). Qwen is
weaker than Gemma on the adding side at α 16 (BC .49 vs .80; Alpaca .37 vs .71) although its readout shift is similar.
