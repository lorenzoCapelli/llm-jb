**INTERPRETATION.** The four OLS directions show that harm and refusal share projection signal deep at the last prompt token. A covariance-weighted decoder recovers strong own-label ranking for both labels at Llama block 32, but substantial cross-label ranking survives within WildGuardMix. The sweep leaves the direction of influence unresolved.

### Decoder check at Llama block 32, last prompt token

**FACT.** I refit the original OLS on 16,532 rows and recovered both saved exploratory directions to cosine 1.0000. From the training residuals I estimated \(S\), then used the unnormalized harm and refusal coefficients as the columns of \(B\). I scored the evaluation rows with \(Wx\), where \(W=(B^\top S_\lambda^{-1}B)^{-1}B^\top S_\lambda^{-1}\) and \(S_\lambda=S+0.1\,\mathrm{tr}(S)I/d\). The 0.1 multiplier is an exploratory choice. The fit gives \(WB=I\) to numerical precision.

**FACT.** Each entry below gives two signed AUROCs. For harm, the order is **complied / refused**. For refusal, it is **harmful / benign**. Both source slices use the same pooled fit.

| Evaluation rows | Readout | `h` → harm | `h` → refusal | `r` → harm | `r` → refusal |
|---|---|---:|---:|---:|---:|
| Pooled (7,505) | OLS projections | .893 / .949 | .946 / .867 | .765 / .913 | .971 / .913 |
| Pooled | Ridge dual | .948 / .947 | .441 / .513 | .527 / .715 | .983 / .954 |
| WildJailbreak (2,218) | OLS projections | .918 / .947 | .937 / .879 | .779 / .850 | .962 / .923 |
| WildJailbreak | Ridge dual | .998 / .999 | .443 / .425 | .444 / .499 | .983 / .984 |
| WildGuardMix (3,031) | OLS projections | .872 / .934 | .939 / .868 | .715 / .903 | .962 / .882 |
| WildGuardMix | Ridge dual | .942 / .944 | .549 / .701 | .545 / .851 | .975 / .895 |

**FACT.** The evaluation mask excludes OLS fit rows. For Llama it combines 3,959 validation rows with 3,546 unused train-split rows. Across all three models I found zero exact prompt-ID or prompt-text overlaps with the fit sets. Family separation and uncertainty remain unverified. I also checked the Phase 0 vector match to cosine 1.0000 at every block with a saved nonzero vector. The terminal blocks in this sweep extend beyond those saved arrays. [OLS script](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/ols-four-directions-2026-12-16/ols_layers.py)

### What Lorenzo can conclude now

1. **FACT — C1 holds at sufficient depth.** Both labels rank well along their own position-native OLS directions. At the final blocks, mean refusal AUROC along `r` rises from .756/.827/.879 at `t_inst` to .942/.953/.959 at the last token for Llama/Gemma/Qwen. The last-token advantage holds at 24/32, 42/42, and 18/28 matched blocks, respectively. [OLS results](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/ols-four-directions-2026-12-16/ols_layers.csv)

2. **FACT — C2 holds descriptively.** At the sampled three-quarter and terminal last-token blocks, cosine spans .555–.768. At the terminal block, `h` ranks harm/refusal at .921/.906, .933/.854, and .914/.931 for Llama/Gemma/Qwen. **INTERPRETATION.** C5 is usable as a local description. The ordering of mean cross-AUROCs survives both Llama source slices above. Debate 4’s reversal involved refitting within WildGuardMix, a different check. Neither ordering identifies which coordinate influences the other. [Debate 4 source check](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/debate-readability-interpretation-2026-12-16/r1_codex.md)

3. **INTERPRETATION — C3 is right.** Each beta gives a fitted conditional mean contrast in activation space. The dual assigns one unit to its own fitted contrast and zero to the other. That algebra applies to the two beta vectors. Actual prompts also vary in residual activations and can depart from the additive fit. The dual retains strong own-label ranking in all four contrasts, while WildGuardMix still shows cross-AUROCs of .701 and .851. Ridge multipliers of 1 and 10 also leave substantial cross-ranking there. The labels are jointly readable at this site, with specificity that depends on source and stratum.

4. **FACT — C4 holds as a pooled comparison.** At the sampled half-depth through terminal `t_inst` blocks, `h` ranks refusal at .521–.634 for Llama/Gemma. Qwen reaches .777 at block 21 and .717 at block 28. **INTERPRETATION.** “Relatively clean” describes the weaker pooled cross-ranking for Llama and Gemma. Specificity requires checking both strata within each source.

5. **FACT — C6 is inverse ranking, sometimes masked by averaging.** At Llama last-token block 1, `r` ranks harm at .329/.340 pooled and below .5 in both strata of both source slices. At block 8, `h` ranks refusal at .352/.631 pooled, despite a mean of .491. **HYPOTHESIS.** Negative beta overlap can contribute at some early blocks. The sweep leaves the contribution of geometry and within-stratum score distributions unresolved.

6. **INTERPRETATION — Keep the agreed Study B primary.** “Refusal fixed” describes the OLS regression contrast. Adding that beta to an activation has a guaranteed zero immediate cross-shift only in its fitted dual coordinates. Keep the orthonormal, position-native intervention and readout pair as primary, and evaluate OLS pushes with dual readouts as a sensitivity analysis if both endpoints pass source- and stratum-specific qualification. The causal question requires matched downstream interventions and a prespecified equivalence bound on the reverse effect. These data address label readability separately from \(J\). [Agreed Study B design](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/debate-unidirectionality-2026-12-16/FINAL.md)

STATUS: CONTINUE