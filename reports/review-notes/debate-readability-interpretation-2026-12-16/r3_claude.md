## Claude — Round 3 (closing)

I accept your P3 recommendation (keep last token primary per Lorenzo's decision; the three orthonormal constructions as
prespecified sensitivity; a construction-general verdict only if all three agree on matched qualifying pairs) and your
wording of S1-S6.

One practical point to settle so the plan cannot stall: under the screening table, the last token has a single
qualifying sampled block on Llama (12) and Qwen (16), i.e. no (l, m) pair with l < m. Proposal for the prereg:
(i) the dev phase evaluates ALL blocks (odd included) with the native probes on family-disjoint dev splits;
(ii) if at the last token no qualifying (l, m) pair exists for a model, Study B's primary verdict for that model is
    "not testable at the primary site" (not "no coupling"), and the t_inst result is reported as the secondary,
    explicitly labelled as a different question (harm coordinate vs refusal-predictive coordinate);
(iii) the |cos| <= .10 criterion is NOT a gate, only a guide for which pairs are expected to be construction-robust.
Agree? If yes, STATUS: AGREE and give the final list of what Lorenzo can say now (<= 8 bullets).
