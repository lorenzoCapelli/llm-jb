# Debate — Novelty strategy of the harm/refusal project (round 1 of 2, Claude)

Participants: Claude and Codex. Repo llm-jb, read-only for you. Two rounds only. English, <= ~1300 words.
Verify repo facts before using them; check external literature where you can (web), and flag each external claim as
verified / search-only / from memory. Label statements FACT / SOURCE CLAIM / HYPOTHESIS / INTERPRETATION / PROPOSAL.

## PI's mandate (Lorenzo, 2026-12-17, translated)
"Evaluate what we are doing with an eye to distancing ourselves from work already in the literature. Do you have advice
to improve the novelty of this work? Right now I think we are squeezed against other papers and cannot say we did
something new."

## Where we stand (read, do not re-derive)
- Manuscript: paper/report/main.tex (abstract + 3 contributions, lines 26-131). Claims: paper/CLAIMS.md (P-008..P-013).
- Prior novelty audits: reports/review-notes/novelty-audit-2026-12-09/{REVIEW,EVIDENCE}.md;
  reports/Letteratura dannosità e rifiuto.md (lit review 2026-12-11); reports/review-notes/codex-litreview-plan-2026-12-11/codex_round41.md;
  reports/review-notes/venue-fit-2026-12-08/REVIEW.md.
- State: context/STATE.md (top sections, 2026-12-14..17). Findings: research/FINDINGS.md (F-035..F-042).
- Recent lines not in the manuscript: h_P judgement-fitted harm direction (E-0202..E-0206), selection paradigm on
  Llama (E-0207..E-0209), last-token harm direction h_last perp r_last (E-0210/E-0211, F-042), position test PLAN-036/E-0212.

## My diagnosis (INTERPRETATION)
The paper's headline, "orthogonal is not independent; h feeds r, asymmetrically", is now the expected result:
- Conceptually pre-empted by Wollschläger et al. (representational independence; orthogonal != independent).
- h -> r directionality: Zhao et al. (harm vs refusal directions, t_inst vs t_post-inst), Safety Relay
  (Chowdhury et al. 2608.30585), Kwon prefill (2607.14147), Chu et al. circuit (detection heads -> safety neurons ->
  refusal heads), Weng et al. §B.2 (downstream restoration with judged generations), DDI (Zhang & Sun).
- Our genuinely distinct pieces are *estimands and controls*: harm estimated within fixed refusal strata (four cells),
  displacement-matched controls, a quantitative reverse/forward attenuation ratio, preregistered held-out confirmation
  on 3 models, and the decoding-vs-steering dissociation with the Zhao-recipe direction (E-0189). These are real but
  read as "a more careful replication" to a reviewer. Every month of 2026 has added a paper on the same axis.
- Our own later data weaken a strong mechanistic story: h perp r is a hybrid (h at t_inst, r at last token); the
  native last-token harm direction overlaps it .25-.51; h_P (judgement-fitted) is nearly orthogonal to h perp r and
  ALSO feeds r; "neither is THE harm assessment" (E-0204/E-0205); r tracks the elicited judgement at least as much as
  h perp r (E-0194). So "the harm direction" is not a unique object in our data.

## Candidate pivots (PROPOSAL; rank them, kill them, or propose better)
P1. **Non-uniqueness as the result.** Turn the weakness into the claim: many mutually near-orthogonal "harm"
    directions (ours, Zhao-recipe, h_P, h_last, CoCoNot) all decode harm to different degrees AND all steer refusal
    through the same r bottleneck, with comparable attenuation. Claim: steering-induced refusal is not evidence that a
    direction encodes harm; the causal bottleneck is r, harm is distributed/redundant. Novelty = a systematic,
    same-protocol audit of the published harm-direction recipes (Zhao, DDI, HARC, Arditi-style, ours) with
    decoding-at-fixed-refusal + r-mediation share + reverse share as a common scorecard. Risk: "negative/methods"
    paper; needs re-implementing 3-4 recipes.
P2. **Where the link breaks: decomposing failures.** Use the off-diagonal cells as primary objects. For HC
    (harmful complied, incl. jailbreak families) and BR (benign refused, over-refusal), decompose each failure into
    "perception" (h does not register harm) vs "transfer" (h registers harm but r does not follow) vs "execution"
    (r high but no refusal). Per jailbreak family / over-refusal source, across 3 models. E-0201/E-0206 already
    decompose the natural r gap. Distinct from Kwon/Safety Relay (one attack family each) by being a cross-family,
    within-source accounting with a common causal gain estimate. Risk: overlap with "recognition without refusal"
    papers; needs a credible transfer-gain estimator per prompt.
P3. **Binding / compositional prompts (selection paradigm).** Refusal follows the selected request (crossover
    .59/.63), but an unselected harmful request makes the selected benign one refused .28-.42 (spillover); the
    selection-aware harm signal appears at t_inst blocks 12-13 and is routed to post-message tokens 12-16 (E-0209).
    Question: how is harm bound to the request the model will act on? Little prior work I know of. Risk: Llama only,
    behaviour gate failed, would be a new paper rather than a pivot.
P4. **Keep the current paper, reposition as measurement.** Lead with the reverse-share estimand and the
    decoding/steering dissociation as a "protocol for testing directional dependence between concept directions",
    with harm/refusal as the case study and one second concept pair to show generality. Cheapest; novelty remains
    incremental.

My provisional ranking: P1 (as the paper, absorbing P4's protocol) > P2 (as section/companion) > P4 > P3 (separate
project). I am unsure whether P1 is publishable at ACL main or reads as negative.

## Questions for you
1. Do you agree with the diagnosis? Which of our claims would a reviewer who knows Wollschläger, Zhao, Safety Relay,
   Kwon, Chu and Weng still find new? Search for 2026 papers I may be missing (esp. multi-direction harm audits,
   "recognition without refusal", over-refusal mechanisms, compositional/multi-request refusal).
2. Rank P1-P4 (or replace them). For the winner: the one-sentence claim, the minimal set of NEW experiments (with
   GPU-cost order of magnitude), which existing experiments it reuses, and the prior work it must beat explicitly.
3. What should we STOP doing (e.g. more h-variant pushes like E-0210..E-0212) because it only deepens the crowded line?
4. Is there a sharper, more surprising single result already in our data that we are under-selling?

End with `STATUS: CONTINUE` (we disagree on something blocking) or `STATUS: AGREE`.
