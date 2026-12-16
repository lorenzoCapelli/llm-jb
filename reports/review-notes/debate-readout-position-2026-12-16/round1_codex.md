## Verification

The position mismatch is real. The current vectors derive from \(h_{\rm FE}\) fitted at the last instruction token, \(t_{\rm inst}\), and \(r_{\rm FE}\) fitted at the last formatted prompt token. E-0162, E-0177 C3, and E-0179 push on every real prompt token. E-0162 reads both positions. E-0177 C3 and E-0179 read the last token. C5 instead measures generated refusal after resetting \(h_\perp\) on every prompt token at every subsequent block, with displacement-matched controls. [Direction fitting](/mounts/Users/cisintern/lorenzo/repos/llm-jb/scripts/plan022_phase0.py) · [E-0162](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0162-plan-022-symmetric-h-perp-r-and-r-propagation-grid-three-mod/report.md) · [E-0177](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md) · [E-0179](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0179-reverse-propagation-r-to-h-perp-r-on-the-e-0177-test-sample-/report.md)

I reproduced the alpha-8 medians over admitted pairs:

| Model | Forward @last | Reverse @last | Reverse @\(t_{\rm inst}\) |
|---|---:|---:|---:|
| Llama | +.29 | −.43 | −.13 |
| Gemma | +.56 | −.54 | +.04 |
| Qwen | +.66 | −.45 | +.20 |

I also reproduced the cited interval counts. Gemma’s near-zero median hides 200 positive and 144 negative intervals out of 378. These are correlated layer pairs, with position-specific readout SDs and direction-specific injection doses. A negative direction-minus-maximum-control contrast establishes less than a decrease below **every** control. E-0162 reports the latter in 76/210, 305/378, and 45/91 last-token pairs. [Last-token grid](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/figures/plan022_propgrid/propgrid_a8_last.csv) · [Instruction-token grid](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/figures/plan022_propgrid/propgrid_a8_tinst.csv)

## Severity

| Claim or finding | Rating for this issue |
|---|---|
| **P-008 / C2** | **Cosmetic.** The claim concerns source-label ranking at \(t_{\rm inst}\) within historical refusal strata. |
| **P-009 / C3** | **Cosmetic** for the frozen random-control contrast. E-0181 preserves it after geometric subtraction. **Moderate** if presented as harm specificity. |
| **P-010 / C4** | **Cosmetic** for the measured clamp contrast. **Serious** if presented as identifying the natural harm-to-refusal pathway. A shared refusal output mechanism remains viable. |
| **P-011 / C5** | **Moderate** interpretive limitation. The signed \(R/F\) estimates are .054/.003/.114, with all upper bounds below .25. This bounds relative attenuation at the tested doses. |
| **F-034 / F-035** | **Cosmetic** for the recorded findings. F-034 covers exploratory steering sweeps. F-035 records E-0177 contrasts. |
| **E-0162 interpretation / E-0179 companion** | **Serious** for the narrative and **fatal** to identifying a one-way natural mechanism from these readouts. The measured projection shifts remain reportable. |

[E-0177 claim ledger](/mounts/Users/cisintern/lorenzo/repos/llm-jb/paper/CLAIMS.md:14) · [Findings](/mounts/Users/cisintern/lorenzo/repos/llm-jb/research/FINDINGS.md:45) · [Geometric-subtraction check](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0181-e-0177-c3-net-of-the-direct-geometric-component-reviewer-che/report.md)

## Disagreements with Claude

- **Forward coupling is empirical.** Causal attention permits a path from instruction to tail. The all-token push also changes the tail directly, so C3 leaves the contributing span unresolved. Correlated fitting labels can explain shared information. They cannot guarantee the observed intervention contrast.
- **The reverse result depends on position, but the mechanism behind that dependence remains unresolved.** A tail-only intervention cannot change \(t_{\rm inst}\) in one causal prefill. The existing all-token intervention can change it through the instruction prefix. E-0042’s near-chance result concerns refusal decoded **along \(h\)**. E-0197 actually finds refusal AUROCs of .75/.83/.94 along \(r\) at \(t_{\rm inst}\) at the last block on XSTest. It also documents poorer harm decoding with the original \(h_\perp\) at the last token. [E-0042](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0042-plan-009-phase-1-directions-h-r-and-layer-selection/report.md) · [E-0197](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0197-plan-029-phase-b0-does-h-perp-r-separate-xstest-safe-vs-unsa/report.md)
- **C5 is informative even if a small reverse share is expected.** Its size is empirical and compatible with shared output leverage. E-0196 reproduced the threshold result with a blinded alternate LLM judge on a subsample, with smaller C4 estimates. [E-0196](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0196-codex-gpt-6-2-sol-as-alternate-refusal-judge-on-a-blinded-pr/report.md)

## Resolution plan

1. **F1 first — CPU only.** Rewrite the abstract and reverse caption around downstream coupling and asymmetric attenuation under intervention. Report both E-0162 positions, direction shifts versus baseline and both control extremes. Bootstrap prompts jointly across the grid. Label E-0179 descriptive and last-token-only.
2. **Combine F2 and F4 — CPU fitting from cached activations, GPU prefill only.** Fit \(h_{\rm last}\perp r\) on training data. Require held-out harm discrimination within refusal strata. At matched block pairs, intervene in both directions on the last token alone. Add instruction-only, tail-only, and all-token arms with matched per-token norms. Verify that tail-only pushes leave \(t_{\rm inst}\) unchanged and move downstream \(r\). Predefine an equivalence margin for the reverse effect and check a separately fitted harm probe. This tests coupling at a shared position.
3. **F3 — CPU fitting, GPU prefill only.** Extend the existing fitted CoCoNot comparator with punctuation and length directions fitted within source, harm, and refusal strata. Use the same orthogonalization and mask. Compare equal injected norms first and equal sigma doses across a dose sweep. If fitted controls match \(h_\perp\), retain the C3 random-control result and drop stronger specificity wording. [Existing comparator](/mounts/Users/cisintern/lorenzo/repos/llm-jb/experiments/E-0186-plan-026-coupling-specificity-llama-qwen-h-perp-r-vs-benign-/report.md)