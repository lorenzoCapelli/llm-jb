# RDR-004 — Admit new source-label-trained directions/subspaces for testing H2 and H3 (PLAN-014)

Date: 2026-11-21
Status: accepted
Decision owner: Lorenzo Capelli
Related questions: add/remove h asymmetry (PLAN-014)
Related hypotheses: PLAN-014 H2 (redundancy), H3 (other directions / route)
Related experiments: E-0097, E-0098, E-0099; prior E-0061, E-0062, E-0066, E-0074, E-0081, E-0082

## Context

PLAN-014 tests six explanations of why adding h raises refusal while removing h barely lowers it. Lorenzo's earlier
constraint allowed only the frozen source-label directions of PLAN-011 (`directions_b_srclabel`, as frozen by
PLAN-013b). H2 (several harm carriers) and H3 (a route not through the frozen h) cannot be tested with a single frozen
direction.

## Decision

New directions or subspaces may be used for H2/H3 under two conditions: they are estimated **only with source labels**
(no WildGuard agreement filter) and **only on train rows** of the PLAN-011/PLAN-010 pools. All other PLAN-014 constraints
stay: 512-token greedy generations, no system prompts (RDR-002), held-out test closed, WJB val / transfer evaluation.
The frozen h/r of PLAN-013b remain the reference directions for H1, H4–H6.

## Evidence

Known when deciding: E-0097 and its baseline adjustment (F-019 revised); S1 generation and judge complete, analysis not
run. Per-source source-label harm directions h_s already exist (cos with h_FE .35–.84 at the injection layer).

## Alternatives considered

### Keep only frozen directions
H2/H3 would stay untested. Rejected.

### Allow agreement-filtered directions too
Rejected by Lorenzo: same perimeter as PLAN-013/013b.

## Consequences

Positive:
- H2/H3 become testable while keeping the label perimeter.

Negative / risks:
- New estimators add researcher degrees of freedom: the subspace choice and k must be fixed on pool train/val before
  any WJB-cell generation, and results are exploratory.

## Reversal criteria

Evidence that the new estimators leak WJB val/test cell information or depend on agreement-filtered labels.

## Supersedes / superseded by

- Relaxes the "frozen directions only" constraint of PLAN-014 (2026-11-21) for H2/H3 only.
