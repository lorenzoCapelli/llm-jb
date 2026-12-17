# Debate — From the last-token line to a LONG paper (round 1 of 2, Claude)

Participants: Claude and Codex. Repo llm-jb, read-only for you. Two rounds. English, <= ~1300 words. Verify repo
facts; label FACT / SOURCE CLAIM / HYPOTHESIS / INTERPRETATION / PROPOSAL; flag external claims verified / search-only.
Context: our earlier exchange in this folder (r1/r2 *_claude.md, *_codex.md, FINAL.md). Its proposals A (decode/steer/use)
and B (selection paradigm) were NOT adopted by the PI.

## PI's decision and question (Lorenzo, 2026-12-17)
"We restrict ourselves to the case where we estimated the new r and h directions at the last token. From those
results, what do we need to write a LONG paper? Which experiments do we need?"

## The line (read: PLAN-037, F-042, E-0210, E-0211, E-0213, E-0214; E-0212 in progress)
research/plans/active/PLAN-037-last-token-directionality-paper-line.md. All development rows, 3 models.
- Directions: OLS fixed-effects h and r fitted at the last prompt token; u = hL = h_last perp r_last; r_last = r_FE.
- E-0214: hL harm-readable at fixed refusal within WJB and within WGM (AUROC .82-1.00, CI > .5), near duplicates ok.
- E-0210: push hL on all prompt tokens at E-0168 blocks (11/16/16), 8 sigma: refusal change .43/.45/.35.
- E-0211 (F-042): resetting r downstream removes .71/.56/.78 of the hL effect (random <= .03, B1');
  resetting hL removes -.01/.03/-.01 of the r push effect (B2').
- E-0213: push hL -> r +1.09/+1.07/+1.03 SD; push r -> hL +.53/+.46/+.17 SD (not negligible); T3 asymmetric x3.
  Reading: asymmetric movement, one-way use.
- E-0212 (running; Llama done): push restricted to post-instruction TAIL vs instruction tokens, with r clamp.
- Old hybrid h perp r (h at t_inst) overlaps hL only .25-.51 at the last token, but gives the same qualitative story.

## Prior work, new today: RefusalTrace (ICLR'27 submission 23404), read via the code
See research_notes/sources/refusaltrace-iclr2027.md (PDF blocked by the OpenReview challenge; code and abstract read).
SAE feature sets in three depth regions (risk encoding -> safety integration -> refusal execution), all at the last
token, Llama-3.1-8B + Gemma-2-9B; graded suppression vs activation-matched random features; "bidirectional mediation"
= forward pathway in both behavioural directions (harmful: suppress risk + clamp integration; benign: force
integration to harmful values). No reverse-causal test, no harm-at-fixed-refusal estimation. It nonetheless takes
"forward mediation with matched controls at the last token" off the table as a novelty claim.

## My draft answer (PROPOSAL; attack it)
Claim of the long paper: *At the same token, where the causal mask allows influence in both directions, harm (estimated
at fixed refusal) and refusal are coupled asymmetrically: each moves the other, but only harm's movement of refusal is
used for the decision.* Pillars and the experiments each needs:

1. **Same-token reciprocity is the core (vs Zhao's cross-position story, vs RefusalTrace's forward-only pathway).**
   - X1 single-token push at the last token only (not all tokens; E-0212 covers TAIL vs INST but not the last token alone).
   - X2 position-native replication at t_inst (both directions fitted and pushed at t_inst), to show the asymmetry
     is not specific to one position; plus the cross-position contrast (h at t_inst -> r at last) as the "mask-confounded" design.
2. **Movement != use, both directions, with dose-response.** X3 dose curves (both signs, 3-4 doses) for B1'/B2' and T1/T2,
   so asymmetry is not a single-dose accident; equal-norm and natural-gap doses.
3. **Specificity of the r bottleneck.** X4 a non-harm direction with matched behavioural effect (CoCoNot / benign
   non-compliance, plus a random direction with an effect found by search): if r mediates it equally, B1' is "r is the
   common output path" and the novelty lives in B2'/T2. Lorenzo flagged this as optional; I think a long paper needs it.
4. **Where harm is read into r (mechanism).** X5 component attribution of the hL -> r transfer at the last token
   (attention vs MLP per block between l and the readout; head-level path patching for the top blocks); and why the
   reverse movement is not used (does the r-induced hL shift lie in a subspace that downstream refusal ignores?).
5. **External validity.** X6 jailbreak families and over-refusal: is the hL -> r gain (transfer coefficient) lower on
   successful jailbreaks (HC) and higher on over-refused benign (BR)? This links to Safety Relay / Kwon / RefusalTrace's
   "risk preserved under jailbreak" with a causal quantity they do not have.
   X7 more models: at least one more family (e.g. Mistral or Llama-3.1) and one larger model (14B-27B).
6. **Confirmation and endpoints.** X8 frozen confirmation on the E-0171 reserve of B1', B2', T1-T3 (+X1/X4 if
   adopted); X9 WP-B blinded human audit and a logit-based refusal endpoint alongside WildGuard.

## Questions
1. Is the claim above defensible as a long-paper headline given Wollschläger, Zhao, Safety Relay, Kwon, Chu, Weng,
   RefusalTrace? What exactly would a reviewer still call new?
2. Which of X1-X9 are NECESSARY, which nice-to-have, which to cut? Order them; estimate GPU cost from our past runs.
3. What is missing (e.g. a theory/derivation of when same-token reverse influence should be zero; a toy model;
   a comparison against a fitted linear SCM of h and r across blocks)?
4. Biggest risk that could kill the long paper, and the cheapest experiment that tests it first.

End with STATUS: CONTINUE or STATUS: AGREE.
