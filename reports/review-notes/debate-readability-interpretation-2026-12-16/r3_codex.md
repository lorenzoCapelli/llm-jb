**INTERPRETATION — Study B.** Agree with all three preregistration points. Keep the last prompt token primary and evaluate every block, including odd blocks, with position-native probes on family-disjoint development splits. Use \(|\cos(h,r)|\le .10\) as a guide to where the three constructions may agree. Pair eligibility follows the prespecified probe qualification gates. If a model has no qualifying primary-site pair with \(l<m\), report “untestable at the primary site” and leave coupling at that site unresolved. Report `t_inst` separately as a secondary test of transfer between a harm coordinate and a refusal-predictive coordinate. Claim agreement across constructions only when all three give the same verdict on matched qualifying pairs.

### What Lorenzo can say now

- **FACT.** In this exploratory, unregistered sweep, harm at fixed refusal and refusal at fixed harm were linearly readable at both positions in all three models at some sampled depths. Validation used held-out rows from the same pools.
- **FACT.** Across sampled blocks, the largest absolute change in own-label AUROC after orthogonalization was .072 for `h` and .059 for `r`.
- **FACT.** Raw `h` crossed .80 own-label AUROC before raw `r` in all six model–position profiles. This ordering is specific to the .80 threshold.
- **FACT.** In deep last-token blocks, raw `h` and `r` reached positive cosines of roughly .3–.6. Raw `h` ranked refusal well in both harm strata, and the strength of that ranking varied substantially across constructions.
- **FACT.** Cross-label ranking can reverse across strata. At Llama `t_inst` block 24, raw `r` ranked harm at AUROC .380 among compliant prompts and .580 among refused prompts. Changing the validation source or the fitting set changed the pattern at that block.
- **INTERPRETATION.** Report signed cross-label AUROCs separately by stratum and source. A signed minimum can hide ranking in the opposite direction or mask strong ranking in the other stratum.
- **INTERPRETATION.** Use the sweep to guide block selection and sensitivity comparisons. The direction of influence remains unresolved. Keep these results out of the paper as evidence and consider a registered, family-disjoint replication for a descriptive appendix claim.

STATUS: AGREE