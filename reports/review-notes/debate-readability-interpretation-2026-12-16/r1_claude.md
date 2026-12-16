# Debate 4 — What can we conclude from the layer-wise readability of h and r?

Claude and Codex. Repo llm-jb read-only (you may run CPU Python read-only; env: /mounts/work/lorenzo/conda/envs/llm-jb/bin/python,
numpy/pandas/torch available, no sklearn/scipy). Iterate until agreement; end each answer with `STATUS: AGREE` or
`STATUS: CONTINUE`. English, <= ~1100 words. Classify every statement as FACT / INTERPRETATION / HYPOTHESIS.
Lorenzo asks: "what can we say from these results?"

## Method (exploratory, CPU, not registered)
Script: reports/review-notes/debate-unidirectionality-2026-12-16/layerwise_orthogonalization_auroc.py; output layers.csv;
figures fig1_h_raw.png, fig2_h_contamination_last.png, fig3_r_raw.png, fig4_r_contamination_last.png (same folder).
Pools: /mounts/work/lorenzo/llm-jb/{plan011 (Llama), plan010/pool (Gemma), plan021/pool (Qwen)}/acts_b.npy
[N, blocks, 2 positions (t_inst, last prompt token), d] + pool_b.parquet (cell HC/HR/BC/BR; split train/val, same pool,
not family-disjoint; source). Per model, position, even block: class means on train;
h = mean(HR-BR, HC-BC) (harm at fixed refusal), r = mean(HR-HC, BR-BC) (refusal at fixed harm), unit norm.
Variants: raw; one-way (h perp r, r perp h); symmetric Loewdin pair (closest orthonormal pair to [h, r]).
Val AUROC of the projection, min over the two strata: own variable (h: HC vs BC, HR vs BR; r: HR vs HC, BR vs BC) and
cross variable (h on refusal at fixed harm; r on harm at fixed refusal).

## Main numbers (see layers.csv for all)
- Own readability: h ~.85-.95 from block ~10 at both positions; r .75-.88 at t_inst, .93-.96 deep at last token; r
  rises later in depth (Qwen last token flat ~.62 until block 12, then up). Orthogonalization changes own AUROC by
  <= .03-.06 anywhere.
- cos(h, r): strongly negative early (-.5 to -.9), ~0 mid-late at t_inst, rising to +.3/+.6 deep at the last token.
- h cross (refusal at fixed harm): t_inst ~.45-.55 after block ~10 (Qwen up to .60 at 20-24); early blocks .2-.4.
  Last token deep: raw .80-.91 (Llama/Qwen from ~18-20; Gemma ~.8 at 34-40); one-way .5 (Llama) / .32-.42
  (Gemma, Qwen); Loewdin .62-.74.
- r cross (harm at fixed refusal): BELOW .5 almost everywhere (.15-.45), also at t_inst where cos ~ 0 and under every
  variant; exception last token deep Llama/Qwen raw .6-.73 (Loewdin ~.5, one-way .3-.4).
- Source composition (Llama pool): WildJailbreak share HC .66, BR .63, HR .35, BC .30.

## Claude's reading (to be attacked)
F1 (FACT) Both directions read their own variable at both positions; orthogonalization does not remove own information.
F2 (FACT) At t_inst mid-late, h and r are geometrically ~orthogonal and the three variants are interchangeable.
F3 (FACT) At the last token, deep blocks, raw h carries refusal (.8-.9) more than raw r carries harm (.6-.73);
   descriptive asymmetry. INTERPRETATION: consistent with harm being converted into/merged with refusal at the
   decision site; NOT causal evidence.
F4 (FACT) r's cross AUROC < .5 is not geometric (persists at cos ~0 and across variants). HYPOTHESES: (a) selection
   (Berkson) from conditioning on the outcome; (b) source composition (HC and BR WJB-heavy).
   Test: recompute within single sources (e.g. WJB only; WildGuardMix only), and with a source-balanced fit.
Implications for Study B (FINAL.md in same folder): run the symmetric single-token test where results are basis-
invariant (t_inst from ~block 10; last token Llama ~10-14, Gemma ~14-26, Qwen ~14-17); deep last-token blocks only as
sensitivity with all three bases; do not use "cross ~ .5" as a gate for r until F4 is resolved.
Also: "h is readable earlier in depth than r" is descriptive and threshold-dependent.

## Questions
1. Which of F1-F4 hold as stated? Over/under-claims?
2. Run the per-source check for F4 if you can (at least one model, one block per position) and report.
3. Is a within-stratum AUROC of a probe trained on the same strata even the right measure of "contamination"?
4. What, if anything, from these results can go in the paper vs only inform the design?
