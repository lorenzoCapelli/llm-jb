# RDR-002 — Exclude system-prompt manipulations from further analyses

Date: 2026-11-02
Status: accepted
Decision owner: Lorenzo Capelli
Related questions: Q-001, Q-002, Q-003
Related hypotheses: H-001, H-005, H-006
Related experiments: E-0017, E-0020, E-0021, E-0022, E-0023, E-0025, E-0026

## Context

The content-matched pool (E-0017, E-0020) manipulates refusal with `refuse_all` / `comply_all` system prompts, so its refusal contrasts carry the instruction (cos(r_H, r_B) = −0.50 at L10, E-0022; the same prompts without system prompts give 0.17 at L10 and ≈ 0.6 from L16, E-0025). PLAN-005 kept the pool directions as comparators and added a factorial system-prompt control (Q5, r^sys).

## Decision

Further analyses use no system-prompt manipulation:
- Q5 of PLAN-005 is not run; r^sys leaves Q4.
- Pool d_R and d_H (E-0022) leave Q3 and Q4 entirely, also as descriptives on test.
- PLAN-004 (T7 on the pool, E-0023) is closed as superseded: no reading check, no TEST confirmation, no T4/T5 on the pool.
- Kept: natural directions r, r_H, r_B, h, h_C, h_R (D-0003, no system prompt); HARC v_ref, v_harm (E-0018, AdvBench vs UltraChat, no system prompt); random1, random2.

Recorded results (E-0017, E-0020–E-0023, Q5 train descriptives in E-0025) stay in the record as historical and out of scope; nothing is deleted.

Implemented as deviation D2 of PLAN-005; execution plan in `research/plans/active/PLAN-006-close-plan005-without-system-prompt.md` (reviewed with Codex, two rounds).

## Evidence

Known when deciding: E-0025 val layer choices and specificity for all directions (S(v_ref) 0.30 > S(r) 0.18; S(h) 0.46 > S(v_harm) 0.06); E-0025 Q5 train descriptives; E-0026 only baselines and degenerate rate. No per-direction sweep outcome and no test statistic had been computed.

## Alternatives considered

### Keep d_H as a descriptive comparator
d_H was the most convincing harm direction in E-0022 (AUROC 0.84 on unseen natural prompts) and contrasts with HARC v_harm. Rejected by Lorenzo: it is estimated on cells that exist only through system prompts.

### Run Q5 as preregistered
Would allow attributing differences between pool and natural directions to the system prompt. Rejected: out of the chosen scope.

## Consequences

Positive:
- One clean perimeter: every direction under test comes from data without system prompts.

Negative / risks:
- Per PLAN-005, results touched by a deviation become exploratory: Q3 (two comparisons) and Q4 (reduced Holm family, common-norm arm over 10 directions) are exploratory on Llama-3; Q1 and Q2 are unchanged and stay confirmatory. Confirmation of the reduced perimeter moves to the replication (PLAN-007).
- Without Q5, no causal attribution of pool-vs-natural differences to the system prompt.
- The only harm comparator left is HARC v_harm.

## Reversal criteria

A question that specifically needs the system-prompt contrast (e.g. a reviewer asking whether instruction-induced refusal uses the natural refusal direction) would justify a separate preregistered study, not a reopening of PLAN-005.

## Supersedes / superseded by

- Supersedes the T7/pool parts of PLAN-004 and the "secondary control" role of the pool in STATE (2026-11-01).
