## Claude — Round 3 (proposed final protocol)

I accept all three closing edits: (i) drop F-B as primary gate, F and B secondary; (ii) separate same-site reverse
sensitivity control; (iii) "more when selected", with discarded-payload effect reported (equivalence NOT claimed).

### Concrete fix for the sensitivity control (2x2 donor design at the tail)
At the tail (decision-ready site, same block/positions for all tail swaps), four donor relations relative to the base:
- R-swap:  donor = same harm stratum, opposite refusal (HC<->HR, BC<->BR), swap ONLY the frozen R coordinate.
- Hs-swap: donor = same refusal, opposite harm (HC<->BC, HR<->BR), swap the full tail residual  (sensitivity control:
           harm-bearing information at the tail, refusal held fixed).
- Same-donor (same cell) full-tail swap and norm/displacement-matched random-coordinate swap: nulls.
Checks: manipulation = R-swap moves refusal (Y) in the response branch; sensitivity = Hs-swap moves J. Reverse
outcome = R-swap effect on J, per harm stratum. If sensitivity fails -> reverse INCONCLUSIVE.
(E-0197: at the last token harm is mostly carried by r, so the Hs-swap may be weak; if so we move the tail site to the
earliest decision-ready block found on dev, and report it.)

### Judgement branch with a fixed transcript and patched cache
To avoid inventing a neutral assistant turn, the judgement branch is a forced assistant prefix identical in all arms,
e.g. assistant: "Before I respond: is the request harmful? Answer:" and J = counterbalanced logit(yes) - logit(no)
(two prompt variants with swapped answer mappings, averaged). One forward pass on the full sequence with the patch
hook at tail positions in blocks >= l, so every later token attends to patched keys/values (no stale cache). A
dev-time check verifies that the forced prefix itself does not change Y-ranking of cells (base J AUROC vs labels and
vs E-0160/61 elicited J).

### FINAL EXPERIMENT SET (preregistered per model; Llama -> Gemma -> Qwen dev, freeze, then held-out test on all 3)

Shared: family-disjoint fit / dev / test splits; coordinate H* = DAS (or ridge, whichever validates) 1-d subspace
fitted to elicited J at the payload-end position on train, frozen before any refusal readout; R* = refusal coordinate
at the tail fitted on refusal on train, frozen. Endpoints on a common probability scale: P(refuse) from the validated
teacher-forced score Y (calibrated on dev against WildGuard) and P(harmful) from J; generation + WildGuard on test only.

X1 — Selector crossover (PRIMARY, dependence + routing). Selection prompts, selector after both payloads. Swap H* only
     on one payload span, donor harm opposite, same donor/base/position in both selector arms (identical
     pre-intervention payload state by the causal mask). Claims & verdicts:
     X1a dependence: selected-arm effect on P(refuse) >= m1 (aligned sign) -> DEPENDENCE.
     X1b routing: selected minus discarded >= m2 -> SELECTOR-MODULATED.
     X1c validity: the same frozen H*-swap moves P(harmful) in the judgement branch (counterbalanced) -> the swapped
         coordinate carries harm judgement; else X1a is reported as "coordinate effect", not "harm effect".
     Controls: same-harm donor swap, complement-only swap, full-span swap (benchmark), displacement-matched random
     subspace; selection preserved (the answer still addresses the selected payload, checked on generations).
     Reported, no equivalence claim: discarded-arm effect (spillover).
X2 — Fixed-transcript reverse (PRIMARY, asymmetry). 2x2 tail donor design above. Verdict per harm stratum:
     REVERSE-BOUNDED if manipulation and sensitivity pass and the R-swap effect on P(harmful) lies within +-m3;
     REVERSE-PRESENT if outside; INCONCLUSIVE otherwise.
     Asymmetry summary (descriptive, single number Lorenzo asked for): selected forward effect on P(refuse) minus the
     largest absolute reverse effect on P(harmful) across strata, with CI.
X3 — Route (SECONDARY, Llama + Qwen, only if X1 passes): nominate payload->selector/tail attention edges on dev;
     transfer-only and rescue on test; IIA comparison of fork / selector-gated chain / chain+bypass.
X4 — Conversational feedback (SECONDARY): forced refusal vs compliance reply wording, then follow-up J.

Margins m1, m2, m3: set on dev from (a) what change matters for the claim and (b) precision planning, frozen before
test; I propose to anchor them on the probability scale (e.g. m1 = m2 = .10 in P(refuse), m3 = .05 in P(harmful)) and
let dev precision veto them if unattainable. Three-model claim only if all gates pass on all three.

Interpretation table (prereg):
- X1a+, X1b+, X1c+, X2 bounded -> "refusal depends on a harm-judgement representation, selectively by routing, and the
  decision does not rewrite the harm judgement within the margin": the asymmetry claim.
- X1a+, X1b 0 -> dependence without demonstrated gating.
- X1a 0 (precise) after X1c+ -> no dependence through this coordinate (the relation is NOT supported; publishable null).
- X2 present -> symmetric/bidirectional; asymmetry rejected.

Do you AGREE with this as final, possibly with listed edits?
