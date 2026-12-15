# Claim ledger

No manuscript claims are approved for publication. This ledger maps candidate statements to curated findings and experiment records. Quantitative draft values for P-008 through P-011 come from the original metrics and were reproduced by replaying the frozen scorer. Publication review remains open.

| Claim | Candidate statement | Finding | Experiments | Status |
|---|---|---|---|---|
| P-001 | Naive harm/refusal cells require source, length and label controls. | F-001 | E-0001, E-0002 | blocked: label validation and provenance |
| P-002 | Shared marginal d_H substantially follows safety refusal in Llama. | F-002 | E-0003, E-0004, E-0005, E-0011 | blocked: nulls, layer/model generality, provenance |
| P-003 | Safety and non-safety refusal have partly separable components. | F-003 | E-0008, E-0010, E-0012, E-0015, E-0016 | blocked: source transfer, uncertainty, provenance |
| P-004 | Existing inversion readout cannot isolate perceived harmfulness. | F-004 | E-0013, E-0014, E-0015 | limitation; no claim that P is independently established |
| P-005 | Conditional harm contrasts are readable in available strata. | F-005 | E-0006, E-0007, E-0009, E-0012 | blocked: source coverage, labels, provenance |
| P-006 | In exploratory Llama-3 validation, the registered h_perp × r-clamp criterion supports a contribution through the manipulated r projection on HR; BC is inconclusive and complete mediation is unsupported. | F-007 | E-0029 | blocked: D4/human judge validation on steered text, reviewer closeout, model/split generality; see report/metrics and full-run artifact hashes |
| P-007 | With source-label-only FE directions, h and r steering affect refusal on Llama and Gemma; holding r at its reference projection attenuates the h effect on the tested validation prompts. | F-018 | E-0085, E-0086, E-0087, E-0088, E-0089, E-0090 | blocked: human label/judge validation, held-out confirmation, multiplicity and review; no exclusive mediation claim |
| P-008 (C2) | The h-perp score ranks source-labeled harmful over benign prompts within each historical refusal stratum on the pooled EST test rows. | F-035 | E-0177 | Draft candidate. Source composition can explain part of the aggregate separation. HELD sources are descriptive. |
| P-009 (C3) | An intervention along h-perp, orthogonal to r at injection, shifts the downstream r projection more than the strongest equal-norm random direction on each tested model. | F-035 | E-0177 | Draft candidate at the frozen intervention settings. |
| P-010 (C4) | Resetting downstream r attenuates the aligned WildGuard refusal effect of the h-perp intervention beyond displacement-matched controls on each tested model. | F-035 | E-0177 | Draft candidate. Blinded human audit pending. The clamp may act on a shared refusal output mechanism. |
| P-011 (C5) | At the tested doses, the reverse share of the WildGuard refusal effect is below one quarter of the forward share on each model, as defined by the displacement-adjusted contrasts. | F-035 | E-0177 | Draft candidate. Blinded audit pending, with dose imbalance and uncertainty in model-level reverse estimates. |
| P-013 (§5.2 fig) | On Llama development prompts, steering r changes refusal in all four cells from block 5 to the last swept block (mean net effect .74–.77 at blocks 9–11, still .41 at block 25), while steering h-perp acts only in a mid-depth window (mean .57 at block 13, ≤ .04 from block 19). | F-034 | E-0145, E-0151 | Draft candidate, exploratory (S1, 100 per cell, alpha 8, 64 new tokens, one model). Figure paper/figures/plan022-llama-layer-sweep.{pdf,png}, script scripts/plot_paper_layer_sweep.py. Not re-tested on the test reserve. |
| P-012 (C2 fig) | Harm (h-perp) is linearly decodable from early blocks and saturates mid-depth, while refusal (r) rises later and overtakes it at block 14 / 18 / 16 (Llama / Gemma / Qwen), on pooled development AUROC. | F-037 | E-0180 | Draft candidate, descriptive. Pooled AUROC includes source composition and cross-stratum separation; correlational. |

Evidence chain: this ledger → research/FINDINGS.md → experiments/REGISTRY.csv → experiment.yaml/report.md → original CSV/JSON/config and artifacts/manifest.jsonl. Missing historical dataset fingerprints, code dirty state, environment locks and raw artifact hashes block the complete publication chain.

Scope note (2026-11-30): P-001..P-007 rest wholly or partly on experiments archived in git tag `archive/pre-three-model-core` (column `archive_tag` of experiments/REGISTRY.csv). Claim status is unchanged.

P-008 through P-011 use the [E-0177 report](../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md#results-2026-12-07-full-run-finished-0102-rules-applied-unchanged) and its [verification index](../experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/verification.json). Manifest entries A-0957–A-0966 point to the verification index, original inputs and model metrics.
