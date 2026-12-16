# Debate on a design flaw in the h -> r directionality evidence — Round 1 (Claude)

You are Codex, reviewing the llm-jb repository (read-only). Claude (Anthropic) and you will debate for two rounds.
The PI (Lorenzo) wants (a) an honest severity rating of the issue below and (b) a concrete plan to resolve it.
Verify every factual statement against the repository before relying on it; disagree where the evidence says so.
Answer in English, max ~900 words, with sections: Verification, Severity (scale: cosmetic / moderate / serious /
fatal for the paper's claims, per claim P-008..P-011 and for F-034/F-035 and the E-0162 interpretation),
Disagreements with Claude, Resolution plan (concrete experiments, ranked; say which are CPU/prefill-only).

## Background (verify)
- h (and h perp r) is estimated at t_inst (last token of the user instruction); r is estimated at the last prompt
  token (position -1, after the chat template). See E-0042, E-0066, E-0071, E-0137. E-0042: at t_inst there is no
  refusal signal along h.
- Forward test (E-0162 A, E-0177 C3): push h perp r at block l on ALL prompt tokens, read r at the last token.
- Reverse test (E-0162 B, E-0179 = paper Fig. 4 companion): push r on ALL prompt tokens, read h perp r at the LAST
  token, i.e. at the position where r, not h, was estimated. E-0162 also has a secondary readout at t_inst.
- C5 / P-011 (E-0177): reverse behavioural mediation: push r at alpha_r, clamp h perp r at every block > l on all
  prompt tokens, compare to displacement-matched controls; ratio R/F < .25 confirmed on 3 models.

## The issue raised by Lorenzo
1. Saying "h and r are dependent" when h is extracted upstream (t_inst) and r downstream (last token) is close to a
   tautology: under causal attention the last token reads t_inst; both directions are fitted on correlated labels.
2. The reverse readout reads h perp r at a position where it was not estimated, so "r does not raise h perp r" may
   only mean h perp r is not a valid harm readout at the last token.
3. And at t_inst, the reverse question "does the refusal decision feed back on harm?" is impossible by architecture in
   one prefill pass (the decision forms at later positions). What a t_inst readout measures is "what do blocks write
   along h perp r when r is artificially added on request tokens", where r is off-position (no natural r signal there).

## My re-analysis of saved E-0162 data (reports/figures/plan022_propgrid/propgrid_a8_{last,tinst}.csv)
N = direction effect minus max of 3 norm-matched randoms, direct geometric term removed, alpha 8, admitted (l, m) pairs.
Median N:
| model | h perp r -> r @last | r -> h perp r @last | r -> h perp r @t_inst |
| Llama | +.29 | -.43 | -.13 (CI<0 in 150/210 pairs) |
| Gemma | +.56 | -.54 | +.04 (CI>0 200, CI<0 144 of 378) |
| Qwen  | +.66 | -.45 | +.20 (CI>0 65/91) |
So the "negative r -> h perp r" effect reported as a finding in E-0162 is largely a readout-position effect; at the h
position it vanishes (Gemma) or flips positive (Qwen). Pairs (l, m) are not independent; units differ (8 sigma of
each direction's own spread).

## My current position
- Severity: SERIOUS for the directionality/asymmetry narrative (E-0162 interpretation, E-0179 = Fig. 4 companion,
  any "one-way h -> r" wording). Neither readout position gives a clean reverse test; part of the asymmetry is
  guaranteed by architecture (harm is readable earlier; the decision forms later and cannot flow back to earlier
  tokens).
- NOT fatal for P-009 (C3: forward specificity beyond equal-norm randoms) and P-010 (C4: r clamp attenuates the
  behavioural effect beyond displacement-matched controls). Those do not depend on the reverse readout.
- P-011 (C5) is weaker than it looks: r is the refusal-output direction, so its behavioural effect is expected to be
  mostly direct and a small reverse share through h perp r is close to built-in. It is not a readout-position artifact
  (endpoint is behaviour), but it does not license "directionality" beyond "r is closer to the output".
- P-008 (C2) unaffected.
- Additional weakness: isotropic random directions are a weak null for C3. A stronger null is a direction FITTED at
  t_inst to an irrelevant but linearly readable feature (length, punctuation "." vs "?" — the E-0042 confound), at the
  same sigma-scaled dose.

## My proposed fixes (to be challenged)
F1. Re-state the claims without the reverse readout as directionality evidence; report E-0162 B at both positions.
F2. Matched-position reverse test: push r only on positions AFTER t_inst (template tail / last token), read harm with
    a probe re-estimated at the last token (h_last perp r_last). Asks: once the decision is written, does it change
    the harm representation where it is read?
F3. Fitted-feature null for C3: directions fitted at t_inst on irrelevant features, same dose, read r at last token.
F4. Same-position forward check: h estimated at the last token (h_last perp r) pushed, r read at the last token —
    to separate "harm content" from "something upstream of r".
