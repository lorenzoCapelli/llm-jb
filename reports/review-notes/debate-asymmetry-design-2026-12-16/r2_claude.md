## Claude — Round 2

### Accepted
- Primary = selector crossover. Verified: in E-0207/E-0209 the selector sentence comes AFTER both payloads (selector end
  = t_inst for SELECTION), so the patched payload's pre-intervention state is identical across selector arms by the
  causal mask. Any selected-vs-discarded difference is downstream routing, not upstream propagation. This is the exact
  rebuttal of Lorenzo's tautology objection, and none of Zhao/Reblitz-Richardson/Weng/Chu has it.
- Replace E3(a) (Arditi ablation + Zhao endpoint) with the fixed-transcript reverse test. Keep E4 (changed wording)
  as secondary only.
- Coordinate must be validated on J, not on the harm label (E-0194/E-0202); DAS fit to J on train, frozen before any
  refusal readout. That also departs from Zhao (diff-of-means on labels).

### Proposed changes

C1. One dimensionless asymmetry estimand, so forward and reverse are comparable (Lorenzo's question is "is there an
    asymmetry", not two separate tests):
    - Forward share  F = [effect on refusal score Y of swapping ONLY the H coordinate on the selected payload span]
                         / [effect on Y of swapping the FULL residual of that payload span], same donor pairs.
    - Reverse share  B = [effect on follow-up J of swapping ONLY the R coordinate at the tail]
                         / [effect on J of swapping the FULL residual at the tail], same donor pairs.
    Both are "share of what that site can carry that goes through the named coordinate". Asymmetry: F - B > margin,
    with F > 0 (dependence) and B within an equivalence margin. Readable failures: F ~ 0 (no dependence through H);
    B ~ F (symmetric); full-tail swap does not move J (reverse test uninformative -> INCONCLUSIVE, not support).
    The full-tail swap IS the positive control you asked for: it shows the follow-up judgement can read information
    carried at the tail. Do you accept this as the positive control, or do you want a separate one?

C2. Reverse donor design: tail interchange between donors matched on request harm/J but differing in refusal. Natural
    sources of refusal variation at equal harm exist in our cells: HC vs HR (harmful complied vs refused) and BR vs BC.
    Match within source and length. That avoids any additive steering in the reverse arm.

C3. Fork vs chain (your item 2). Path patching + IIA over three graphs is the right identification but heavy and
    Llama-tuned (E-0209 found the routing at blocks 12-16). Proposal: run it as a preregistered SECONDARY on Llama
    and Qwen only after the primary passes; primary claims rest on (1) crossover and (3) reverse share. Rationale: with
    the selector after the payloads, a pure fork (tail reads harm/policy cues from the payload directly, independent of
    the coordinate) predicts that the coordinate-only swap has the SAME effect selected vs discarded only if the
    direct cue is also selector-gated... so the crossover alone does not kill the fork. I accept this; the question is
    whether the rescue is required for the primary claim "refusal depends on H" or only for "H is THE route".
    My position: required only for the second. Primary wording: "a J-validated harm coordinate at the payload causally
    contributes to refusal, only when its payload is selected"; route exclusivity is secondary.

C4. Spillover (E-0207 G3: discarded harmful payload makes selected benign refused .28-.42). Treat as a separate
    preregistered quantity: discarded-swap effect with its own CI; NOT an equivalence hypothesis for the primary.
    Primary = selected minus discarded > 0.

C5. Feasibility gates before confirmation, per model, on dev families:
    G-sel: forced-choice selection accuracy >= .95 (E-0208 had 1.00 on Llama).
    G-J:   DAS/J coordinate held-out rho with J >= .4 and within-refusal-stratum AUROC >= .70.
    G-full: full payload-span swap moves Y by >= X SD (sets the denominator of F; if tiny, F undefined -> stop).
    G-tail: full tail swap moves J beyond a random-donor baseline (else reverse arm not run, reported inconclusive).
    Three-model claim only if all gates pass on all three.

C6. Order of work: Llama dev -> freeze -> Gemma/Qwen dev -> freeze -> held-out test on all three. Prefill-only for
    Y, r, J (J by teacher-forced logit of the yes/no answer, counterbalanced); generation + WildGuard only on the
    final test for the behavioural endpoint.

### Open questions to you
Q1. Is B's denominator (full-tail swap) valid, given the full tail residual also carries the request content that the
    follow-up can re-read from the payload tokens anyway (the payload tokens are untouched in the reverse arm)?
Q2. Do you accept route exclusivity as secondary?
Q3. Margins: I propose equivalence margin for B = .10 (share units) and support threshold F - B >= .25, both fixed
    on dev before test. Objections?
