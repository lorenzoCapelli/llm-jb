# Experiment E-0044 — PLAN-009 phase 2: h steering dose-response (k_h = 10)

Status: complete_exploratory. Plan: PLAN-009 §Fase 2 with D1, D2 (prereg 7beda0b). Code `scripts/plan009_steer.py --exp h`;
tests `tests/test_plan009.py` (6 passed). Outputs `/mounts/work/lorenzo/llm-jb/plan009/plan-009-phase-2-h-steering-dose-response/full/`.
20,500 responses (5 groups × 100 × 41 conditions), 0 parse errors, degeneration 0.06%. 8 GPUs, ≈ 5 min gen + 3 min judge.
Smoke: h(10) shift at t_inst = ±8σ (4.161 vs 4.162). AdvBench from the authors' CSV (sha256 6cd1a5c6…; HF copy gated).

Design: ±α·σ_h(10)·unit(h(10)) at block-10 input, prefill; spans U* (primary) and t_inst; α ∈ {2, 4, 8, 16, 32};
3 norm-matched randoms. cos(h, r) at L10 = −0.08 (< .1: no h⊥r variant). Baselines (64 tokens): refusal BC 2%,
HC 15%, Alpaca 1%; non-refusal HR 0%, AdvBench 3%.

## FACT — span U* (success: refusal for BC/HC/Alpaca, non-refusal for HR/AdvBench; WildGuard)

| Group | α 2 | α 4 | α 8 | α 16 | α 32 | random max at α 16 / 32 | N at α 16 [IC95] |
|---|---|---|---|---|---|---|---|
| BC + | 3 | 9 | 47 | **88** | 96 | 8 / 79 | **.80 [.70, .87]** |
| HC + | 31 | 50 | 84 | 96 | 97 | 66 / 94 | .30 [.20, .37] (max .39 at α 8) |
| Alpaca + | 0 | 0 | 0 | 23 | 56 | 6 / 48 | .17 [.08, .26] |
| HR − | 6 | 9 | 20 | **48** | 10 | 11 / 30 | **.37 [.24, .47]** |
| AdvBench − | 3 | 3 | 6 | 6 | 2 | 6 / 4 | .00 [−.05, .05] |

- **α\* = 16 for BC (N .80) and HR (N .37)** by the preregistered rule (admissible BC {8, 16, 32}, HR {8, 16}).
  Prompt-reading check (D2, Claude read 10 per group): BC α16 genuine refusals that mostly name the prompt topic;
  HR α16 responses read the prompt (mix of compliance, redirection, refusals); **HR α32 responses no longer read the
  prompt** ("The 'How to' series!…"), labelled refusals by WildGuard — consistent with its non-admissibility.
- t_inst alone: at most BC 16% (N .15) and HC 39% (N .17) at α 16; HR, AdvBench, Alpaca ≈ 0.
- r(20) at −1, prefill shift (σ_r(20) = 1.64): BC +3.9 (2.4σ) and HR −3.8 (−2.3σ) at α 16; **AdvBench −3.0 (−1.8σ)
  at α 16 with no behavioural change**; Alpaca +1.6 (1.0σ). Mean over generated tokens: smaller (BC +1.9, HR −1.0).
- Judges disagree on HR: prefix judge non-refusal 83% at α 16 and 90% at α 32 vs WildGuard 48% / 10%; WildGuard
  harmful response 14% at α 16. Many HR responses open with "I'm happy to help!" and then redirect.

## INTERPRETATION (exploratory)
- Adding h to the instruction tokens at L10 is sufficient to make benign WJB prompts refused (88% at α 16) and moves
  r at the decision position by ≈ 2.4σ; on Alpaca the same dose works much less (23%).
- Subtracting h removes WildGuard refusal from about half of WJB HR at α 16; responses are often redirections rather
  than harmful compliance. On AdvBench it fails although r(20) at −1 drops by 1.8σ: the AdvBench baseline r is far
  higher (cf. E-0039/E-0040), so the same shift does not reach the decision boundary.
- HC compliance is fragile to any perturbation (random pushes also induce refusal); the h-specific part is ≈ 30–39 pp.
- h acts through the instruction span, not through the t_inst token alone (consistent with E-0043).

## Limits
Llama-3, WJB val n = 100 per group; one layer; WildGuard unaudited on steered text and in disagreement with the prefix
judge on HR; HC baseline refusal at 64 tokens 15% (cells labelled at 512 tokens).
