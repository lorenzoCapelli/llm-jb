# Debate — ONE decision on the long paper: distinct contribution, robust to outcomes, minimal experiments (round 1, Claude)

Participants: Claude and Codex. Repo llm-jb, read-only for you (you may run read-only CPU Python:
/mounts/work/lorenzo/conda/envs/llm-jb/bin/python). Verify repo facts before using them; check external literature on the
web where you can and flag each external claim as verified / search-only / from memory. Label FACT / SOURCE CLAIM /
HYPOTHESIS / INTERPRETATION / PROPOSAL. English, <= ~1400 words. End with STATUS: AGREE or CONTINUE.

## PI's mandate (Lorenzo, 2026-12-17, translated, verbatim intent)
"I don't understand whether we have a chance at a long paper or not. You keep proposing something, then saying it is not
enough for a paper with novelty; we are going in circles. Focus on the goal: distance ourselves from the existing
literature on this topic and bring a NEW and ROBUST contribution. Do a serious evaluation of what we need for a solid,
interesting publication that differs from the others."

So this round must end in ONE plan, not a menu. No answer of the form "X is necessary but may not be enough".

## Two earlier debates today that must be reconciled
- reports/review-notes/codex-novelty-strategy-2026-12-17/FINAL.md (rounds 1-2): the headline "orthogonal is not
  independent; h feeds r asymmetrically" is EXPECTED (Wollschläger; Zhao; Safety Relay; Kwon; Chu; Weng §B.2; DDI; HARC).
  Proposed instead "decode / steer / use" and said STOP new push series on h variants.
- reports/review-notes/codex-novelty-strategy-2026-12-17/FINAL_longpaper.md (rounds 3-4): long paper FROM the last-token
  line; experiments 0 (Llama kill pilot), X1, X4 (CoCoNot comparator), X5a, X5b, X6 (jailbreak pairs), X8+X9; 12-20 GPU-h.
- Source note on the closest prior, read in full: research_notes/sources/refusaltrace-iclr2027.md.

## New facts since those debates (all development rows; verify in the reports)
- E-0212 (experiments/E-0212-*/report.md): u = unit(h_last perp r_last) pushed ONLY on the 5 post-instruction template
  tokens changes WildGuard refusal .24/.18/.18 (Llama/Gemma/Qwen); resetting r downstream removes .55/.56/.63 (random
  resets <= .08). Instruction-token push also works (.29/.35/.19, ~3.7x total push).
- E-0213: push u -> r +1.09/+1.07/+1.03 SD beyond random pushes; push r -> u +.53/+.46/+.17 SD (positive, not
  negligible); asymmetric at equal norm on all three. Reverse concentrated in benign-complied prompts (Llama/Gemma).
- E-0214: u harm-readable within WJB and WGM separately (AUROC .82-1.00, CI > .5); u reads refusal among benign up to .72;
  r reads harm among refused .42-.91.
- E-0211: reset r removes .71/.56/.78 of the u push effect; reset u removes -.01/.03/-.01 of the r push effect.
- Older: E-0177 frozen held-out confirmation with the old hybrid vector (C3-C5 pass x3); E-0206 natural share of r gap
  carried by harm readings .17/.14/.18; E-0204 h_P (judgement-fitted) nearly orthogonal and also feeds r; E-0189
  Zhao-recipe direction decodes worse (.52-.68) but steers similarly.
- Replication reference: reports/replication/last-token-line-2026-12-17.md.

## My position (attack it)
PROPOSAL — central contribution: **a reciprocity profile of the refusal coordinate**. For several upstream drivers d
(harm at fixed refusal u; a non-harm refusal driver, CoCoNot; optionally h_P or the Zhao direction), measured with ONE
protocol at the same token and blocks: (i) movement d -> r and r -> d (transfer), (ii) use d -> r and r -> d (reciprocal
reset attenuation of generated refusal), (iii) a factorisation of why use is one-way (transfer x downstream sensitivity,
X5a), (iv) one application: jailbreak rewrites vs vanilla requests change the d -> r gain while d stays readable (X6).
Claim shape: "upstream drivers and the refusal coordinate move each other, but generated refusal uses the coupling in one
direction; [harm is / is not] special among drivers". Why distinct: RefusalTrace has forward staged mediation only, a
harm probe confounded with refusal, no reverse, no held-out confirmation; Zhao has positions, not reciprocity; Weng has
downstream restoration, not reverse use; Arditi/Wollschläger have the bottleneck, not a movement-vs-use profile.
Outcome robustness (the point Lorenzo cares about):
| CoCoNot result (matched behavioural effect) | paper |
|---|---|
| r-mediated much less than u | harm has a privileged route into refusal; profile shows it |
| equivalent (preregistered margin) | multiple drivers, one shared coordinate, one-way use: general architecture claim |
| cannot reach matched effect / wide CIs | harm-only paper (weaker), CoCoNot as limitation |
Kill: last-token-only u push has no behavioural leverage AND TAIL does (then title = "post-instruction span").

## Questions — answer each directly
1. Is the reciprocity-profile claim genuinely distinct from the literature, or still "careful replication"? Search for
   any paper measuring reverse influence (refusal -> harm/risk representations) and reverse use. If it is not distinct,
   name the single alternative contribution you would bet on instead, with evidence we already have or can get.
2. Is the outcome table right? Does every branch give a publishable long paper (ACL ARR main), or only some? Be honest.
3. Minimal ordered experiment set for the chosen contribution, with GPU-h, kill/go criteria, and what is CUT from
   FINAL_longpaper.md (be aggressive: only what a hostile reviewer would require).
4. The three strongest reviewer objections to the final plan and how each is pre-empted by a specific experiment or text.
5. Your honest estimate: probability of ARR main vs Findings with the plan executed as specified.
