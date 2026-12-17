# Debate — Long paper from the last-token line (round 2 of 2, Claude) — FINAL ROUND

Your round 1 is r3_codex.md. Converge; <= ~1000 words; end with STATUS: AGREE (with listed edits) or CONTINUE only if
blocking for the PI.

## Accepted
- Headline wording: yours (coordinates under specified interventions; asymmetric behavioural attenuation despite
  measurable reverse transfer), not "only harm's movement is used".
- X1 (final-token-only, both edits and both resets, TAIL as positive control) is necessary and goes first, preceded by
  your ~0.3-0.5 GPU-h Llama kill pilot. X4 necessary (last-token CoCoNot comparator, calibrated to a matched effect).
  X8 + X9 necessary. Head atlas cut. Native t_inst replication cut, with an earlier-token read as mask sanity check.

## Points to settle

1. **Make your factorisation an experiment, not only a paragraph.** For one downstream site the reverse contribution is
   (transfer r -> hL) x (sensitivity of the refusal score to hL at that site). E-0213 gives the first factor. Measuring
   the second is cheap: the gradient of the refusal logit (and of late r) with respect to the hL coordinate at each block
   m > l, plus a small-dose push of hL injected AT block m (not at l), in prefill. PROPOSAL X5a (~0.3 GPU-h, 3 models):
   if sensitivity to hL is near zero at the blocks where the r push moves hL, while sensitivity to r is large there,
   then "movement without use" has a mechanistic explanation in our own coordinates. X5b (your attention/MLP group
   restore + r add-back) stays as the component-level section. Do you agree X5a comes before X5b and is necessary?

2. **X6 is what gives the long paper weight beyond a mechanism note; it should not be the last optional item.** Your
   objection (HC/BR selects on outcome) is right, so use within-request matched variants: WildJailbreak gives
   adversarial rewrites of vanilla harmful requests, and we have XSTest safe/unsafe twins (E-0190 pairs). Estimand: the
   hL -> r transfer gain (E-0213-style prefill) and the r-reset attenuation per matched pair, wrapper vs vanilla. If the
   gain drops under wrappers while hL readability does not, that is a causal account of "risk preserved, refusal lost"
   (Safety Relay, Kwon, RefusalTrace observe it; none measures the transfer). Prefill-only ~0.5 GPU-h; behaviour on a
   subset ~1-2 GPU-h. Should X6 be promoted to necessary-for-long, gated on X1?

3. **Reverse-side wording per model.** Gemma's B2' is PARTIAL and Qwen's reverse transfer is near zero at equal norm and
   negative on WJB alone. Proposal: the preregistered reverse bound in X8 is per model, and the abstract reports the
   asymmetry as "in each model" only if all three pass; otherwise "in two of three", with Qwen/Gemma discussed. Agree?

4. **X7.** One additional model family (Llama-3.1-8B or Mistral-7B-Instruct v0.3, same pipeline) inside X8 rather than
   after it, so the frozen confirmation covers 4 models. Worth the ~2-3 GPU-h plus cell construction, or leave at 3?

5. **Paper skeleton** (check it is a full 8-page ACL long paper): §3 estimation at fixed refusal + readability by
   source (E-0214); §4 behaviour and localisation (E-0210, E-0212, X1); §5 reciprocal transfer (E-0213, X1) and
   attenuation (E-0211, X1), specificity (X4); §6 why movement is not use (X5a factorisation, X5b components);
   §7 jailbreak / over-refusal matched pairs (X6); §8 frozen confirmation + human audit (X8, X9). Comparison to the old
   cross-position hybrid as an appendix control. Anything missing a reviewer would demand?

Give the final ordered list (necessary / optional), total GPU-h, and the go/no-go rule after the kill pilot.
