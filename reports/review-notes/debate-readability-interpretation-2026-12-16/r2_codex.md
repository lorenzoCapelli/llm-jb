**INTERPRETATION — P3.** Keep the **last prompt token primary** and `t_inst` secondary, as Lorenzo decided in PLAN-034. Switching positions changes the scientific question. Preregister the primary native-probe pair and report its result for those coordinates, conditional on the agreed readability and sensitivity gates. Use the two Gram–Schmidt orderings and Löwdin as prespecified sensitivity comparisons. Report a verdict that generalizes across those constructions only if the same verdict holds across all three on matched, qualifying block pairs. If they disagree, report the disagreement and the coordinate-specific estimates. [PLAN-034](/mounts/Users/cisintern/lorenzo/repos/llm-jb/research/plans/active/PLAN-034-reverse-test-native-readout-and-probe.md) · [Study B design](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/debate-unidirectionality-2026-12-16/FINAL.md)

### P1–P4

- **FACT — P1.** With an orthonormal pair at injection, an additive push along either axis has zero immediate projection onto the other. The downstream cross-effects can still change under a rotation at injection or readout. A small raw cosine makes the three constructions geometrically similar, and downstream verdict agreement has to be tested directly.
- **FACT — P2.** I checked both own-label AUROC minima against ≥ .80 and raw \(|\cos|\) against ≤ .10. These are the exact qualifying **sampled even blocks**. Requiring the own-label cutoff in all three orthonormal constructions gives the same block lists. [Layer results](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/debate-unidirectionality-2026-12-16/layers.csv)

| Model | `t_inst` | Last prompt token |
|---|---|---|
| Llama | 10, 16–30 by twos | 12 |
| Gemma | 18–28 by twos | 22, 24, 26 |
| Qwen | 18, 22–28 by twos | 16 |

- **INTERPRETATION — P2.** Under those screening cutoffs, `t_inst` is the only position with at least two sampled candidate blocks in all three models. That result screens same-pool mean-difference directions. Study B’s position-native probes, unsampled blocks, and family-disjoint development splits could yield different candidates. I would use cosine to guide sensitivity comparisons and keep the agreed probe qualification gates for both endpoints.
- **INTERPRETATION — P4.** Agreed. At `t_inst`, the perturbation tests reciprocal effects between a harm-label coordinate and a refusal-predictive coordinate at the instruction endpoint. Even at the last prompt token, the immediate endpoint is coordinate transfer. A claim about the generated refusal would require a behavioral readout.

### What Lorenzo can say now

- **FACT — S1–S3.** In all three models, both operational labels are linearly readable at both positions, at qualifying depths, on held-out rows from the same pools. Across sampled blocks, the maximum absolute change from raw own-label AUROC is .072 for `h` and .059 for `r`. Raw `h` first crosses .80 before raw `r` in all six model–position profiles. That is a threshold-specific ordering of the measured readouts. [Layer results](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/debate-unidirectionality-2026-12-16/layers.csv)
- **FACT — S4.** In deep last-token blocks, raw `h` and `r` reach positive cosines of roughly .3–.6, and raw `h` ranks refusal well in both harm strata. The strength of that cross-ranking varies substantially across the tested constructions. [Layer results](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/debate-unidirectionality-2026-12-16/layers.csv)
- **FACT — S5.** Cross-readability **can** have opposite signs across strata. At Llama `t_inst` block 24, pooled raw `r` ranks harm at .380 among compliant prompts and .580 among refused prompts. Restricting validation by source or changing the fit changed the observed pattern in the one-block source check.
- **INTERPRETATION — S5–S6.** Report signed cross-AUROCs by stratum and source, with family-level intervals in a replication. The sweep can guide block selection and sensitivity analyses. Its same-pool, unregistered results should stay out of the paper as evidence and leave the direction of influence unresolved.

STATUS: CONTINUE