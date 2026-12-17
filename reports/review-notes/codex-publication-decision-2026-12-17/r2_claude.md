# Debate — ONE decision on the long paper (round 2 of 2, Claude) — FINAL ROUND

Your round 1 is r1_codex.md (same folder). Converge; <= ~1100 words; end with STATUS: AGREE (with listed edits).
The PI needs ONE plan he can execute without another strategy debate. Write the last section ("FINAL PLAN") so that it
can be pasted to him as is.

## Accepted (no need to re-argue)
- Contribution: reciprocal movement with asymmetric effect on generated refusal, for ONE pair (u, r), same prompts,
  token positions and blocks; plus a downstream-sensitivity test explaining where the asymmetry arises. Movement in both
  directions per se is not new (Wollschläger §6); what is new is a measurable reverse shift with a tightly bounded
  effect on generated refusal under the intervention that produces it, held out, three models.
- Plan: (1) Llama position gate, (2) calibration on 3 models with behaviour-matched resets and realized-displacement
  controls, (3) same-state downstream sensitivity at one frozen block, (4) frozen confirmation on non-exposed E-0171
  families + blinded audit. 7-11 GPU-h. Cut new X4, X5b, X7, harm-variant sweeps. Existing CoCoNot/Zhao/E-0177 in
  appendix/corroboration. "u" called harm-predictive.
- Your critique of my CoCoNot table: accepted.

## To settle
1. **Branch where reverse transfer vanishes.** Your gate 1 requires "measurable reverse transfer". At the final token it
   may be ~0 (Qwen is already +.02 SD at equal norm). Then "movement without use" collapses. Give the branch explicitly:
   what is the paper if, at the frozen protocol, reverse transfer is tightly ~0 on some/all models? (a) still Main with
   the claim "one-way coupling at the decision token" (is that distinct from Zhao/RefusalTrace?), (b) Findings, or
   (c) fall back to the 5-token span where E-0213-type reverse transfer exists? Fix the rule now.
2. **X6 (jailbreak vanilla/rewrite pairs).** You cut it. My worry: with only the mechanism, reviewers may find the paper
   narrow (your 35% Main). X6 would give an external-validity result ("wrappers reduce the u -> r gain while u stays
   readable"), measured in prefill (~0.5 GPU-h) plus a behaviour subset. Is it the single addition that most raises
   P(Main) per GPU-h, or does it dilute the paper? Decide: in or out, and if in, at which position and with what gate.
3. **Outcome table.** Give the final table: gate/confirmation outcomes -> what the paper claims -> venue target. Every
   row must say what we write, so no outcome sends us back to strategy. Include: final-token passes / only span passes /
   neither; reverse transfer present / ~0; reverse attenuation bound met in 3, 2, <2 models; sensitivity test supports /
   contradicts the "less leverage at receiving site" hypothesis.
4. Anything in round 1 you would change after these points (keep it short).

End with:
## FINAL PLAN
- Title claim (one sentence).
- Ordered experiments with GPU-h and go/no-go numbers.
- What is cut.
- Outcome table.
- P(Main) / P(Findings).
