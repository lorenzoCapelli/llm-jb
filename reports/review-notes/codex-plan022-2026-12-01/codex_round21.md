### Scoring and verdicts

- **E-0154 verdicts reproduce.** `phase_score` uses cell-label success and recomputes the strongest random control in each paired bootstrap draw. Two bugs remain: `h_FE` reuses controls matched to the smaller orthogonalized h norm, and WildGuard `n/a` counts as non-refusal. Metrics record one such label in Qwen confirmation and one in Llama clamp, with zero parse errors. The aggregates do not identify their rows or allow independent reconstruction of the intervals. [Scorer](/mounts/Users/cisintern/lorenzo/repos/llm-jb/scripts/plan022_confirm.py:244) · [E-0154](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0154-plan-022-phase-4-confirmation-on-new-prompts-512-tokens-thre/report.md)
- **E-0155 misclassifies Qwen16 BR.** The reported 100% measures agreement with regenerated outputs. Agreement with the cell label is **89%**, below the preregistered 95%, at both Qwen blocks. Qwen16 BR is **invalid** and Qwen13 BR also fails the E-0154 gate. Of 13 cells passing that gate, 12 pass baseline validity. Qwen16 BC’s P push also misses the .20 floor (.18). Its eligible A push fails the excess test. All four CONFIRMED verdicts stand. [E-0155](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0155-plan-022-phase-4-r-clamp-under-h-perp-r-three-models/report.md:6) · [Qwen clamp metrics](/mounts/work/lorenzo/llm-jb/plan022/confirm/qwen25_7b_instruct_nosys/clamp/metrics.json) · [Clamp table](/mounts/work/lorenzo/llm-jb/plan022/confirm/qwen25_7b_instruct_nosys/clamp/table.csv)

### FACT

- **Separation.** All three primary blocks pass raw and length-only HELD separation. With post hoc question-form × length matching, BC–HC / BR–HR AUROCs are **.755/.727** Llama, **.819/.885** Gemma, **.787/.725** Qwen13, and **.814/.766** Qwen16. Only Qwen13 misses the two-contrast rule, with BR–HR CI **[.47,.93]** and 27 matched benign prompts. [E-0153](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0153-plan-022-h-perp-r-harm-separation-at-fixed-refusal-on-held-o/report.md)
- **Steering and HR.** At 512 tokens, h passes **4/4, 4/4, 1/4, 4/4** EST cells and **3/4, 4/4, 2/4, 3/4** HELD cells in the same order. Qwen13 passes HR on EST and BC/HC on HELD. EST HR refusal under −h versus −r is **62/12%, 77/20%, 57/17%, 55/6%**. The interim 64-token audit preserves the ordering across WildGuard, Claude and Codex (**71/59/51%** versus **20/16/13%**). Human scoring is pending. [E-0154](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0154-plan-022-phase-4-confirmation-on-new-prompts-512-tokens-thre/report.md) · [E-0156](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0156-plan-022-blind-llm-audit-of-wildguard-refusal-labels-with-hu/report.md)
- **Clamp.** Both pushes pass in Llama HR, Gemma BC/HC and Qwen13 HR. Their rT attenuation is **45–74%** and every excess interval clears zero. Some size-matched controls degenerate in up to **67%** of responses. [E-0155](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0155-plan-022-phase-4-r-clamp-under-h-perp-r-three-models/report.md)

### INTERPRETATION

h tracks source-labeled harm beyond the measured length and question-form controls in Llama and Gemma. Qwen13’s refused contrast remains inconclusive. Steering changes judged refusal on prompts excluded from fitting and layer sweeps, with uneven transfer to reserved sources. The clamp supports a functional contribution from downstream r in specific cells. All three show greater HR refusal under −h than −r at the tested settings. The broader four-cell pattern is layer-sensitive in Qwen, where block 16 was prespecified as secondary.

The evidence falls short of a model-internal harm judgment, exclusive mediation, source-independent generalization, or human-validated refusal effects at 512 tokens.

### Next steps, cheapest first

1. Correct the scorer and verdicts, including explicit cell-label agreement, missing-label handling and norm-matched `h_FE` controls.
2. Finish Lorenzo’s 40-label audit. Apply the **17/20** random-item rule to each annotator.
3. Preregister a fresh, source-balanced Qwen13/16 comparison with more HELD BR prompts and a harm-judgment-only endpoint.