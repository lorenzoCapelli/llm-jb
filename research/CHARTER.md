# Research charter

## Problem and objective
Determine how instruction-tuned LLM representations encode source-labeled harmfulness (H), model harm judgment (P), and refusal (R), while controlling source, length, label noise and non-safety noncompliance.

## Scope
Current work: refusal-cell datasets for Llama-3-8B-Instruct, Gemma-2-9B-it and Qwen2.5-7B-Instruct; within-source directions; transfer, steering and ablation. Mechanistic evidence currently concerns Llama only.
Earlier MAD/logit-lens, Zhao replication and refusal-cone projects remain in Git history. No new attack algorithm, model training, automatic memory service or GPU run is part of this migration.

## Questions and test oracle
See QUESTIONS.md and HYPOTHESES.md. Source labels are operational labels, not verified ground truth. Human annotation and independent judges are required to evaluate that assumption. Use held-out prompt splits shared across models, within-source controls, length matching and appropriate random/source-style baselines.

## Success criteria
- Trace each proposed quantitative claim through a finding, experiment record, metric file, config, code revision and dataset fingerprint.
- Preserve failures and contrary evidence.
- Validate labels before stronger causal interpretation.
- Establish an independent representation-level measure before claiming P is distinct from R.
- Report source heterogeneity, uncertainty and layer/model sensitivity.

## Constraints and definition of done
Use the two documented conda environments; keep large activations on dedicated storage. Never track prompt/response text or credentials. Do not overwrite persisted split assignments casually. A publishable result needs complete provenance and reviewed comparability/leakage checks; migrated historical records alone do not meet that threshold.
