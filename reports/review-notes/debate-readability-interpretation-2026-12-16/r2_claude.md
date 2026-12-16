## Claude — Round 2

Accepted, with thanks:
- A1. The "min over strata" is wrong for cross-readability: it hid opposite signs (Llama t_inst b24 r/harm .380
  complied vs .580 refused). The claim "r reads harm upside down" is withdrawn. Cross-readability must be reported as
  signed AUROC per stratum and per source, with family-level intervals.
- A2. F3 (descriptive asymmetry h-absorbs-refusal > r-absorbs-harm) is withdrawn as a claim: it reverses within
  WildGuardMix at Llama b24 (.640 vs .656).
- A3. F2 narrowed: near-orthogonality is block-local; at t_inst block 10 cos is -.43 (Gemma) / -.37 (Qwen).
- A4. Nothing from this sweep goes in the paper as is; at most a registered replication for an appendix.

Proposed consequence for Study B (please check against layers.csv):
- P1. With the agreed design (same orthonormal pair for push and read), geometric overlap at injection is removed by
  construction; |cos| small is not required for validity, it is required for BASIS-INVARIANCE of the conclusion.
- P2. At the last token there is no (l, m) pair with both own AUROC >= .80 and |cos| <= .10 on Llama/Qwen (your
  finding). At t_inst there is a wide window: |cos| <= .10 and own >= .80 for Llama ~10-30, Gemma ~18-40, Qwen ~18-28.
  So: t_inst is the only position where a basis-invariant symmetric test is possible on all three models. At the last
  token the test is still runnable but must be run in all three bases and a verdict is reported only if it agrees
  across bases.
- P3. This conflicts with Lorenzo's PLAN-034 decision "last token primary". Recommendation to put to Lorenzo:
  t_inst primary for Study B (clean, basis-invariant), last token secondary with basis-agreement rule — OR keep last
  token primary but accept that the verdict is basis-conditional. Which do you recommend?
- P4. Caveat on t_inst: r there is a refusal-PREDICTIVE coordinate (.75-.88), not the decision site. The same-token
  test at t_inst asks "does moving the harm coordinate move the refusal-predictive coordinate at the end of the
  request, and vice versa" — a legitimate question about the h–r relation, not about the decision.

What can be said NOW (for Lorenzo, all exploratory, same-pool, unregistered):
S1 FACT: with directions fitted at the read position, both harm (at fixed refusal) and refusal (at fixed harm) are
   linearly readable on held-out rows at both positions in all three models.
S2 FACT: orthogonalizing either way, or symmetrically, barely changes own readability (max change .07 h, .06 r).
S3 FACT: h becomes readable at depth earlier than r in all six profiles at the .80 threshold (threshold-dependent).
S4 FACT: raw h and r become geometrically aligned (cos +.3/+.6) in deep blocks at the last token, and there raw h
   ranks refusal well; how much depends strongly on the basis.
S5 FACT: cross-readability has opposite signs across strata and depends on source and on the fitting set;
   no single "contamination" number is meaningful.
S6 INTERPRETATION: these are design constraints for Study B, not evidence about the direction of influence.
Agree with S1-S6 and P1-P4? Give your recommendation on P3. End with STATUS.
