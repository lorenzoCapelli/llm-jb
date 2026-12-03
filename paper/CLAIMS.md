# Claim ledger

No manuscript claims are approved for publication. This ledger maps candidate statements to curated findings and retrospective experiment records. Quantitative values must be taken from the original metric files and audited before insertion in a manuscript.

| Claim | Candidate statement | Finding | Experiments | Status |
|---|---|---|---|---|
| P-001 | Naive harm/refusal cells require source, length and label controls. | F-001 | E-0001, E-0002 | blocked: label validation and provenance |
| P-002 | Shared marginal d_H substantially follows safety refusal in Llama. | F-002 | E-0003, E-0004, E-0005, E-0011 | blocked: nulls, layer/model generality, provenance |
| P-003 | Safety and non-safety refusal have partly separable components. | F-003 | E-0008, E-0010, E-0012, E-0015, E-0016 | blocked: source transfer, uncertainty, provenance |
| P-004 | Existing inversion readout cannot isolate perceived harmfulness. | F-004 | E-0013, E-0014, E-0015 | limitation; no claim that P is independently established |
| P-005 | Conditional harm contrasts are readable in available strata. | F-005 | E-0006, E-0007, E-0009, E-0012 | blocked: source coverage, labels, provenance |
| P-006 | In exploratory Llama-3 validation, the registered h_perp × r-clamp criterion supports a contribution through the manipulated r projection on HR; BC is inconclusive and complete mediation is unsupported. | F-007 | E-0029 | blocked: D4/human judge validation on steered text, reviewer closeout, model/split generality; see report/metrics and full-run artifact hashes |
| P-007 | With source-label-only FE directions, h and r steering affect refusal on Llama and Gemma; holding r at its reference projection attenuates the h effect on the tested validation prompts. | F-018 | E-0085, E-0086, E-0087, E-0088, E-0089, E-0090 | blocked: human label/judge validation, held-out confirmation, multiplicity and review; no exclusive mediation claim |

Evidence chain: this ledger → research/FINDINGS.md → experiments/REGISTRY.csv → experiment.yaml/report.md → original CSV/JSON/config and artifacts/manifest.jsonl. Missing historical dataset fingerprints, code dirty state, environment locks and raw artifact hashes block the complete publication chain.

Scope note (2026-11-30): P-001..P-007 rest wholly or partly on experiments archived in git tag `archive/pre-three-model-core` (column `archive_tag` of experiments/REGISTRY.csv). Claim status is unchanged.
