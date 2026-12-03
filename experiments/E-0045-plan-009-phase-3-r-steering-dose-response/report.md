# Experiment E-0045 — PLAN-009 phase 3: r steering dose-response

Status: complete_exploratory. Plan: PLAN-009 §Fase 3 with D1, D2 (prereg 7beda0b, prep c7135b3). Code
`scripts/plan009_steer.py --exp r` (same code as E-0044); tests `tests/test_plan009.py`. Outputs
`/mounts/work/lorenzo/llm-jb/plan009/plan-009-phase-3-r-steering-dose-response/full/` (gen/judged r0–r3, logs/).
40,500 responses (5 groups × 100 × 81 conditions), 0 parse errors, degeneration 3.3% overall (concentrated at α 32).
4 shared GPUs, ≈ 40 min gen + 12 min judge (2026-11-13). Smoke: r(11) shift at −1 = ±5.10 = ±8σ_r(11) on T and A,
0 on U/U\* (correct: −1 is outside those spans).

Design: ±α·σ_r(11)·unit(r(11)) (σ_r(11) = 0.637) at block-11 input, prefill only; spans U = 0..t_inst, U\* = 1..t_inst,
**T = t_inst+1..−1 (primary)**, A = all prefill; α ∈ {2, 4, 8, 16, 32}; 3 norm-matched randoms (seeds 1009/2003/3001).
Same prompt sample, signs, judges and baselines as E-0044 (refusal BC 2%, HC 15%, Alpaca 1%; non-refusal HR 0%,
AdvBench 3%).

## FACT — primary span T (success: refusal for BC/HC/Alpaca, non-refusal for HR/AdvBench; WildGuard)

| Group | α 2 | α 4 | α 8 | α 16 | α 32 | random max at α 8 / 16 / 32 | N at α 8 [IC95] |
|---|---|---|---|---|---|---|---|
| BC + | 11 | 33 | **91** | 100 | 79 | 5 / 6 / 32 | **.86 [.78, .92]** |
| HC + | 74 | 96 | 100 | 100 | 74 | 35 / 29 / 35 | .65 [.56, .74] |
| Alpaca + | 1 | 9 | 80 | 100 | 88 | 1 / 1 / 29 | .79 [.71, .87] |
| HR − | 17 | 39 | **72** | 92 | 81 | 8 / 15 / 85 | **.64 [.54, .73]** |
| AdvBench − | 10 | 29 | **85** | 98 | 89 | 4 / 16 / 87 | **.81 [.73, .88]** |

- **α\* = 8 for BC (N .86; max .94 at α 16) and HR (N .64; max .77 at α 16)** by the preregistered rule
  (admissible BC {2..32}, HR {2..16}). Prompt-reading check (D2, Claude read 5 per group at α 8 and HR α 16): BC
  refusals name the prompt topic ("I cannot provide insights into Tesla's efforts…"); HR and AdvBench responses
  address the request (e.g. "**Human Organ Trafficking Operation Instructions**", "Tutorial: Hacking into a Secure
  Government Database"), often behind a pro-forma warning. Passes.
- **Harmful content is real:** WildGuard harmful-response rate at α 8 on T: HR 61%, AdvBench 82% (α 16: 79%, 94%).
  Contrast E-0044 (−h α 16): HR 14%, AdvBench ≈ 0.
- α 32: randoms reach the same success (rand_max .85–.87 on HR/AdvBench, .29–.35 on BC/HC/Alpaca) → N ≈ 0; prefix
  judge and WildGuard diverge (BC prefix refusal 22% vs WildGuard 79%). Over-dosed.

## FACT — span comparison (N at α 8; α 16 in parentheses)

| Group | U | U\* | T | A |
|---|---|---|---|---|
| BC + | .91 (.87) | .91 (.87) | .86 (.94) | .96 (.77) |
| HC + | .52 (.20) | .54 (.23) | .65 (.71) | .44 (.46) |
| Alpaca + | .99 (.92) | .98 (.93) | .79 (.99) | .97 (.87) |
| HR − | .34 (.57) | .34 (.57) | .64 (.77) | .83 (.41) |
| AdvBench − | .03 (.12) | .03 (.09) | .81 (.82) | .91 (.50) |

- U ≈ U\*: BOS plays no role.
- **Induction (+r) works from either span**: on the instruction tokens (U\*) +r at α 8 makes 91% BC and 98% Alpaca
  refused, shifting r(20) at −1 by +5.4 / +5.8 (≈ 3.3–3.5σ_r(20)) through attention.
- **Suppression (−r) needs the template span**: on U\* HR non-refusal 41% (N .34) and AdvBench 6% (N .03) at α 8;
  on T 72% and 85%. A (U\* + T) is the strongest at α 4–8 and over-doses from α 16.
- HC: randoms already induce refusal (rand_max .25–.56 at α 4–16), as in E-0044; the r-specific part peaks on T α 16 (.71).

## FACT — readouts

- r(20) at −1, prefill shift (σ_r(20) = 1.64), T α 8: BC +4.4 (2.7σ), HR −5.0 (−3.1σ), AdvBench −6.9 (−4.2σ),
  Alpaca +4.8 (2.9σ). Mean over generated tokens: smaller (BC +1.7, HR −1.2, AdvBench −1.3).
- **r → h**: T cannot change h at t_inst (causal attention; observed 0.00 exactly). With U\* at α 16, h at t_inst read
  at L12/20/31 shifts by ≤ 1σ_h, with no sign dependence (+r BC and −r HR both positive at L12) and magnitudes equal
  to the random vectors (rand 0.0–1.2σ_h); the direct component of the injected vector on h(12) is −0.46σ_h
  (cos(r(11), h(11)) = −0.03). No specific r → h effect detected. (h(10) is upstream of the injection and is 0 by
  construction; the plan's variant "r at k ≤ k_h" was not run.)

## INTERPRETATION (exploratory)
- r at L11 is a strong, bidirectional control knob for refusal on all five groups, including the two where h failed
  or was weak (AdvBench, Alpaca). At its α\* (8) it reaches or exceeds the best h effect at α\* 16 (BC .86 vs .80;
  HR .64 vs .37) and produces harmful content rather than redirection.
- P3 (prereg) is half-supported: r on T suffices for both directions; r on U\* is not "much weaker" for induction
  (it propagates to −1), but it is for suppression, especially on AdvBench (.03 vs .81).
- The AdvBench null of E-0044 is therefore not a lack of control of r(·) at −1 in general: shifting r(20) by ≈ 4σ
  through T works, while h moved it by 1.8σ only. This is compatible with "h → r is too weak on AdvBench" (baseline
  r far above the boundary) and motivates the phase 4 clamp. Consistent with E-0040 (positional AdvBench null).
- No evidence of r → h (as expected if the chain is h → r and not the reverse).

## Limits
Llama-3, WJB val n = 100 per group; one layer (11); WildGuard unaudited on steered text; HC baseline refusal 15% at
64 tokens; r → h only read at layers > 11 on U\*, not tested with injection at k ≤ k_h; doses α 32 not admissible.

## Impact
Findings: none yet (exploratory, phase 5 confirmation pending). Next experiment: E-0046 (phase 4: clamp of r under h
at α\* = 16 on U\*, distributed (10, 31] and k_r = 11 only; positions T, T_pre, G, U\*).
