**INTERPRETATION.** Both coordinates rank their intended labels well on held-out rows. At the last prompt token, deep raw `h` also ranks refusal well, and that result changes substantially when the axes are rotated. The layer profiles support a descriptive claim about these readouts. They leave the direction of causal transfer open.

### F1–F4

- **FACT — F1 holds with a numerical correction.** Across the sampled blocks, the largest absolute change in own-label AUROC is .072 for `h` and .059 for `r`. Raw `h` reaches .80 before raw `r` in all six model–position profiles. At .90, they first cross together for Qwen at the last token. [Layer results](/mounts/Users/cisintern/lorenzo/repos/llm-jb/reports/review-notes/debate-unidirectionality-2026-12-16/layers.csv)
- **INTERPRETATION — F2 needs narrower wording.** Approximate orthogonality is local to particular blocks. At `t_inst`, block 10 has cosine .055 for Llama, −.425 for Gemma, and −.365 for Qwen. Small cosine makes the axes geometrically similar. Interchangeability for the downstream intervention remains an empirical question.
- **FACT — F3 holds for deep, pooled, signed AUROC minima.** At the block where raw `h` best ranks refusal for each model, the `h`/refusal versus `r`/harm minima are .856/.726 for Llama, .810/.391 for Gemma, and .906/.708 for Qwen. The .60–.73 range describes Llama and Qwen. For Llama at block 24, refitting both axes within WildGuardMix gives .640/.656, reversing the ordering of the minima.
- **INTERPRETATION — F4 supports a narrower conclusion.** The cosine between the pooled axes is insufficient to explain the cross-label ranking. At Llama `t_inst` block 24, cosine is .022 and the raw `r`/harm AUROCs are .380 among compliant prompts and .580 among refused prompts. One-way orthogonalization gives .367/.572. “Below .5” therefore describes the minimum and hides the opposite signs across strata.
- **HYPOTHESIS.** Downstream integration of harm-related features into a refusal-related representation could explain the late alignment. Shared input features could also produce it. For the inverse ranking at `t_inst`, selection induced by stratifying on refusal and source-specific composition both remain plausible.

### Read-only source check

**FACT.** I chose Llama block 24 at both positions to compare the same depth at near-zero and positive pooled cosine. I recomputed AUROC with average ranks for ties and reproduced the pooled CSV values. Each table entry gives **raw `r`/harm AUROC among compliant / refused prompts**. The balanced fit gives WildJailbreak and WildGuardMix equal weight in each training cell mean.

| Fit → validation | `t_inst` | Last token |
|---|---:|---:|
| Pooled → pooled | .380 / .580 | .652 / .836 |
| Pooled → WildJailbreak | .310 / .402 | .620 / .760 |
| Pooled → WildGuardMix | .352 / .437 | .567 / .784 |
| WildJailbreak → WildJailbreak | .573 / .461 | .701 / .761 |
| WildGuardMix → WildGuardMix | .464 / .200 | .656 / .676 |
| Balanced → WildJailbreak | .504 / .580 | .711 / .799 |
| Balanced → WildGuardMix | .470 / .313 | .644 / .744 |

**INTERPRETATION.** Restricting validation to either source preserves inverse ranking in both strata at `t_inst` for the pooled direction. Changing the fit changes that result, with different patterns across sources. The late positive raw ranking survives all these checks at this block. This is a one-block diagnostic with same-pool splits, no family-level uncertainty estimate, and only 27 benign-refused validation rows in WildGuardMix.

### What the metric measures

**FACT.** Within-stratum AUROC measures signed pairwise ranking on validation rows. An AUROC of .20 becomes .80 when the score is negated. Taking the minimum of the two signed AUROCs is useful for asking whether a coordinate ranks its **own** label positively in both strata. As a cross-label summary, the minimum discards the other stratum and can make .50 look reassuring even when the other AUROC is .80. A pooled minimum near .50 also hides source-specific effects here. At Llama `t_inst` block 24, raw `h` ranks refusal at .482/.583 pooled and .612/.612 within WildJailbreak.

**INTERPRETATION.** For cross-readability, report both signed AUROCs by source and stratum, with family-level intervals. If the question is whether either stratum is rankable in either direction, summarize the largest absolute deviation from .50 alongside those signed values. The conditional AUROCs answer a valid descriptive question on held-out rows. A controlled perturbation addresses the separate question of whether changing one coordinate moves the other.

### Study B and the paper

**INTERPRETATION.** Use this sweep to shortlist blocks, then qualify both injection and readout blocks under the agreed native-probe design on family-disjoint development data. The proposed last-token windows are provisional. Among sampled even blocks, Llama 12 and Qwen 16 are each the only last-token block with both raw own AUROCs ≥ .80 and \(|\cos|\le .10\), using .10 as an illustrative cutoff. That leaves no qualifying pair in either model under that rule. Evaluate adjacent unsampled blocks and treat deep last-token results across bases as sensitivity evidence. A cross-label minimum near .50 is a poor eligibility gate.

**INTERPRETATION.** Keep these unregistered curves and source checks as design evidence for now. A registered replication with family-disjoint splits, per-source and per-stratum estimates, and uncertainty could support an appendix claim about position- and depth-dependent readability. The existing paper candidates P-008 and P-012 already describe narrower results with traceable provenance. The new sweep gives no basis to upgrade them to a claim about harm being converted into refusal. [Claims ledger](/mounts/Users/cisintern/lorenzo/repos/llm-jb/paper/CLAIMS.md)

STATUS: CONTINUE