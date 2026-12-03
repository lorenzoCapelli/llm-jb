# Hypotheses

The historical plan's I1 (P identical to R), I2 (P upstream of R), I3 (category-specific harm converging on R), and I4 (generic non-safety refusal) are retained as exploratory hypotheses, not established conclusions.

- H-001 / Q-001: Shared marginal d_H is substantially explained by refusal; test with held-out, within-source and source-style baselines.
- H-002 / Q-002: A representation-level harm measure survives refusal intervention. Unresolved: the inversion readout is refusal-confounded. Fix a measure, controls and quantitative rejection thresholds before the next experiment.
- H-003 / Q-003: Safety and non-safety refusal components are partly separable. Provisional: pooled mean ablation supports this, within-source safety transfer is incomplete.
- H-004 / Q-004: Operational labels are accurate enough for causal interpretation. Untested by completed human validation in the critical review.

Do not backfill preregistered thresholds for historical experiments.
- H-005 / Q-003: Safety refusal = a generic refusal component (induced on fixed benign content by a system prompt, E-0017) plus a safety-specific residual; ablating the residual is enough to remove HR refusal. Preregistered as T4 in PLAN-003.
- H-006 / Q-001: HARC's harm axis (v_harm, cross-source contrast) is identifiable as harm: it matches the within-source harm direction, ignores induced refusal, and jailbreak shifts on it survive a benign-wrapper control. Preregistered as T2, T3 and T5 in PLAN-003.
