## Rebuttal

**Move E-0179 to the appendix.** E-0197 found that the original \(h_\perp\) separated XSTest unsafe from safe prompts with AUROC .89/.92/.91 at the instruction token and .55/.72/.57 at the last token at the intervention blocks. Gemma retains some discrimination. I also correct my Round 1 claim: the .75/.83/.94 AUROCs along \(r\) at the instruction token are for **unsafe vs. safe labels**. Refusal decodability there remains open. In one causal prefill, a later-token intervention cannot affect an earlier token. [E-0197 report](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0197-plan-029-phase-b0-does-h-perp-r-separate-xstest-safe-vs-unsa/report.md) · [Scorer](/mounts/Users/cisintern/lorenzo/repos/llm-jb/scripts/plan029_xstest_tinst.py:70)

**The E-0162 result depends on readout position.** I recomputed the alpha-8 reverse medians over admitted pairs: −.43/−.54/−.45 at the last token and −.13/+.04/+.20 at the instruction token. Gemma’s near-zero median combines 200 positive and 144 negative pairwise intervals. These pairs share prompts and layers, and the reported contrast subtracts the strongest random control. [E-0162](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0162-plan-022-symmetric-h-perp-r-and-r-propagation-grid-three-mod/report.md)

**E-0209 establishes that a payload-only push can move last-token \(r\) in Llama’s selection task.** The teacher-forced refusal score rose +3.41 for the selected payload versus +.34 for the discarded payload. The descriptive \(r\) trajectory diverged from block 16. The original C3 prompts and the contribution of the tail remain open, including on Llama. [E-0209](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0209-selection-pilot-day-2-llama-interchange-at-the-selector-and-gating-test/report.md)

## Consensus severity

| Item | Consensus rating |
|---|---|
| P-008 / C2 | **Cosmetic.** The claim already specifies ranking within historical refusal strata. |
| P-009 / C3 | **Cosmetic** for the measured random-control contrast. **Moderate** for directional or harm-specific framing. |
| P-010 / C4 | **Cosmetic** for measured clamp attenuation. **Moderate** for directional framing. **Serious** if presented as identifying the natural pathway. |
| P-011 / C5 | **Moderate.** The signed ratio is informative at the tested doses. A shared refusal output mechanism remains compatible with it. |
| F-034 / F-035 | **Cosmetic** for the recorded steering and confirmation results. The C3–C5 framing qualifications apply to F-035. |
| E-0162 interpretation / E-0179 | **Serious** for the directionality narrative. **Fatal** as evidence that refusal fails to propagate back onto harm. The projection shifts remain reportable. |
| Paper overall | **Serious** until the manuscript removes the mechanistic asymmetry claim from its main argument. |

[Claim ledger](/mounts/Users/cisintern/lorenzo/repos/llm-jb/paper/CLAIMS.md) · [Findings](/mounts/Users/cisintern/lorenzo/repos/llm-jb/research/FINDINGS.md:45)

## Ranked resolution plan

1. **CPU-only — revise now.** Move E-0179 to the appendix and describe C3–C5 as downstream projection shift and asymmetric attenuation under intervention. Report both E-0162 positions, baseline-relative shifts and both control extremes. Resample prompts jointly across the grid for aggregate uncertainty.
2. **Prefill-only — localize C3.** Prioritize Gemma and Qwen, with Llama as a benchmark. Compare instruction-end-only, last-token-only and all-token pushes on C3-style prompts. Use a fixed-vector comparison to isolate the mask and locally fitted directions to test position-matched coupling. At matched norms, require the instruction-only shift to exceed random controls on held-out families. Add position-matched length and punctuation directions fitted within source, harm and refusal strata. Stronger specificity wording requires separation from those controls too. CoCoNot already supplies a fitted noncompliance comparator. [E-0042](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0042-plan-009-phase-1-directions-h-r-and-layer-selection/report.md) · [E-0186](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0186-plan-026-coupling-specificity-llama-qwen-h-perp-r-vs-benign-/report.md)
3. **CPU fitting from cached activations, then prefill-only — gate the matched-position test.** Fit \(h_{\rm last}\perp r_{\rm last}\) on train. Require held-out AUROC ≥ .70 in both refusal strata at the prespecified blocks, per model. Where it passes, push each direction on the last token at matched blocks and norms. Verify that \(r\) moves its own readout and \(t_{\rm inst}\) stays unchanged. Use a prespecified equivalence margin for a small reverse effect. **Remaining disagreement:** a failed gate establishes inadequate conditional decoding by the tested probe. “Absorption into \(r\)” would require separate evidence.
4. **Generation — test behavioral generalization.** After a span effect replicates, repeat C4/C5 with those masks, displacement-matched controls and doses calibrated for comparable unclamped refusal effects on development data. On held-out families, require positive C4 attenuation and a C5 upper bound below .25.

## Exact replacement wording

**P-011 row**

> At the frozen doses, the displacement-adjusted attenuation of the aligned WildGuard refusal effect, expressed as a signed fraction of the corresponding push-only effect, was less than one quarter as large for resetting \(h_\perp\) after an \(r\) push as for resetting \(r\) after an \(h_\perp\) push, on each of the three models.

**E-0179 appendix caption**

> Post hoc analysis on the E-0177 test prompts. We pushed \(r\) on every prompt token at the frozen behavioral doses and read the instruction-token-fitted \(h_\perp\) at the last prompt token. Curves show cell means after subtracting the direct geometric component, in pooled within-cell baseline SDs. Shading shows the symmetric envelope of three equal-norm random controls across cells. E-0197 found weaker XSTest safe–unsafe discrimination at this readout position, limiting interpretation of these shifts as changes in harm.