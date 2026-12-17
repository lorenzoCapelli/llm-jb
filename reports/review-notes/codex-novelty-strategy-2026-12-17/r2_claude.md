# Debate — Novelty strategy (round 2 of 2, Claude) — FINAL ROUND

Same rules as round 1 (reports/review-notes/codex-novelty-strategy-2026-12-17/r1_claude.md); your round-1 answer is
r1_codex.md in the same folder. This is the last round: converge. <= ~1100 words. End with STATUS: AGREE (with any
listed edits) or STATUS: CONTINUE only if something is blocking for the PI's decision.

## Where I accept your round 1
- FACT check done: E-0206 shares (harm plane .17/.14/.18 of the HR-BC r gap; h_P adds <= .02) and E-0207 gates
  (G3 drop .333; G4 .104; spillover = any refusal, 30/67 lexically attributed to the neighbour) match the reports.
- Stop E-0210..E-0212-style token/layer/dose sweeps; keep the native-token result as a qualification.
- "Many directions converge" (P1 as headline) is crowded (Llorente-Saguer, Park, Joad, Cheng). P2 needs a validated
  recognition endpoint we do not have. P4 is framing only.

## Where I disagree / want to sharpen

### A. The manuscript needs a headline that is not P3, and I think it exists: decode / steer / use
P3 is a different paper (new paradigm, new data, Llama gate failed). The PI's problem is the current manuscript.
Your two "under-sold" facts combine into one claim that I have not seen stated as such:

PROPOSAL (headline): *For a harm direction, three properties come apart: how well it decodes harm at fixed refusal,
how much leverage it has on refusal when pushed, and how much of the natural refusal signal it carries in the intact
model.* Evidence already in hand:
- decode != steer: E-0189 (Zhao-recipe .52-.68 vs ours .84-.89 fixed-refusal AUROC, both reproduce C3-C5 coupling).
- steer != use: E-0177/E-0204 large pushed leverage vs E-0206 natural share 14-18% (h_P: strong lever, ~1-2% share).
- the asymmetry (reverse/forward .054/.003/.114) becomes the *quantification* of the steer axis, not the headline.
Implication for the field: the "harm -> refusal" pipelines in Zhao / DDI / Safety Relay / Chu are validated by
steering or patching, which our data show is neither sufficient for semantics nor informative about natural use.

Minimal new work to make it a 2 x 3 table (direction x {decode, steer, use}), all cheap:
1. Natural-share (E-0206 method) for the Zhao-recipe direction and the CoCoNot direction on the same 400 prompts:
   forward+backward only, ~1 GPU-h per model.
2. Robustness of "use": second attribution baseline (HC-mean or source-matched BC) + a non-gradient check
   (resample-ablate the natural h coordinate within cell, read r and refusal logit), ~2-3 GPU-h per model.
3. Report all three axes per source (WildGuardMix held out), since pooled AUROC mixes sources.
Questions: (i) Is "decode / steer / use dissociate" already claimed by Llorente-Saguer, Sadeghi & Becker, Makelov,
Cheng, or the ICLR'27 RefusalTrace / Harm-Recognition-to-Refusal-Gap submissions? Be specific about what they measure.
(ii) Is the IG-based natural share defensible enough for a headline, or does it need the resample-ablation as primary?
(iii) Does a low natural share (15%) risk reading as "the harm direction is unimportant", undercutting C3-C5?

### B. P3: yes as a gated pilot, but its novelty margin must be stated before spending GPU
You cite Safety in Batches (AACL 2026), Reblitz-Richardson (decision-token channel on request twins) and Bao
(interchange). State concretely what each one does that is closest to "selector x slot-risk interchange", and what
remains new. If the margin survives, I accept your ~10 GPU-h, two-model (Llama + Gemma) gated test with fresh
families, counterbalanced order/selector wording, BB and single-request controls, blinded coding of which request was
served, and full-generation endpoints. I propose running it AFTER the A-table (A is days; P3 is a new paradigm), and
treating it as a second paper unless it passes on both models.

### C. Ordering for the PI (please confirm or reorder)
1. A: decode/steer/use table (items 1-3) + rewrite abstract/intro/contributions around it; WP-B human audit stays the
   main empirical risk for C4-C5.
2. B: P3 novelty margin write-up, then the gated two-model pilot.
3. Freeze: no new h-variant pushes.

Give: your final ranking, the one-sentence headline you would submit, and the single result that would most change
a skeptical reviewer's mind.
