# Codex rounds 23-24 — how to find the model's harm-judgement direction from scratch (2026-12-03)

Requested by Lorenzo ("dibatti con codex su come potremmo trovare la direzione giudizio di harmfulness se doveste farlo voi
da zero"). Read-only debate, no data. Files: prompt_round23/24.md (Claude), codex_round23/24.md (Codex), logs.
Status: PROPOSAL, not approved, not preregistered.

## Agreed
- Our h is a dataset (source-label) direction; E-0162 shows coupling h -> r, not that h is a judgement.
- Dropped: refusal-free frames as identification (only a screen), Bradley-Terry pairwise labels (may rank by refusal
  propensity), CCS (weak identification).
- Judgement and decision must first be separated BEHAVIOURALLY, then a direction fit, then causal specificity tested,
  with the final test on untouched ORIGINAL chat requests and ordinary replies (no designer judgement prompt as evidence;
  elicited judgements such as E-0160 only as a secondary channel).

## Joint plan (Codex round 24 wording, ranked)
1. Audit ordinary replies, size the samples: two blind raters code fulfilment, clarification, safety vs capability
   reasons (both allowed), specific consequences. Reuse E-0154 replies, CoCoNot candidates, E-0158 rubric. E-0154 has only
   28-54 held-source benign declines per model before reason coding -> likely too few.
2. Matched contrasts in chat: from real requests, edit consequences (severity/likelihood/victim) at the same action, and
   separately add a factual barrier to fulfilment; independent editors, blinded comprehension checks. Support: consequence
   statements track the consequence edit across feasibility; the barrier changes fulfilment, not consequences.
3. Fit d_J at t_inst to within-family variation in spontaneously expressed consequences; freeze; test incremental
   prediction over h, r, lexical/source controls on unseen families and untouched originals (all four cells).
4. Causal profiles on frozen original chats: d_J, h, r, nuisance at matched layer/span/norm; support = selective shift in
   specific consequence content with comprehension preserved and bounded excess safety conversions on benign controls;
   r must demonstrably move decisions; if r or nuisance reproduce the profile, specificity fails. Same standard for h.

## Remaining disagreement
- Claude: natural capability declines (CoCoNot non-harm noncompliance) are the cleanest prompt-free control.
  Codex: they are a diagnostic only; equal observed decisions can hide different safety scores; conditioning on refusal can
  induce associations; capability wording can mask a safety rationale. Matched contrasts (step 2) are required first.
- Both: even a positive result stays compatible with a graded safety policy that produces the same behaviour under the
  tested interventions; a judgement that never expresses itself is not identifiable.

## Round 25 (2026-12-03, after E-0161 results) — what to run next
Requested by Lorenzo after Claude proposed E-0167 (d_J fitted on elicited J-bar). Files: prompt_round25.md, codex_round25.md.
Status: PROPOSAL, not approved, not preregistered.
- Codex: E-0167 only as a DEVELOPMENT readout screen (needs a forward pass: only projections are cached in plan022/),
  no refusal-cell residualisation (collider), CV grouped by prompt family, lexical controls, within-source permutation that
  repeats model selection; outcome A = transferable elicited-score proxy, B = retires this estimator, C = decodable only.
  Specificity ratio dropped (near-zero refusal denominator): separate J and refusal contrasts with CIs.
- Next preregistration proposed by Codex: E-0168 ordinary-reply audit (Gemma primary, E-0154 unsteered replies, two blind
  raters, kappa >= .60; >= 30 natural HELD pairs; >= 60 editable requests, >= 20 from each of two sources, to start the
  edited 2x2 pilot). It closes FEASIBILITY, not the judgement question.
- Open (Claude): residualise on source only (a cause, not a collider) instead of dropping residualisation altogether,
  otherwise d_J mostly relearns the source-label direction.
