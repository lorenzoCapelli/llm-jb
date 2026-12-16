# Debate 5 — What do the four OLS directions (h, r at t_inst and at the last token) tell us?

Claude and Codex. Repo llm-jb read-only (you may run read-only CPU Python: /mounts/work/lorenzo/conda/envs/llm-jb/bin/python,
numpy/pandas/torch, no sklearn/scipy). Iterate until agreement; end each answer with `STATUS: AGREE` or
`STATUS: CONTINUE`. English, <= ~1100 words. Tag statements FACT / INTERPRETATION / HYPOTHESIS. Verify numbers.
Context: Lorenzo wants to test whether h and r are not independent and whether the relation is asymmetric (vary h -> r
changes; vary r -> h changes much less), separately from risk-perception (J) experiments. Previous debates in
reports/review-notes/debate-*-2026-12-16/ (esp. debate-unidirectionality-2026-12-16/FINAL.md and
debate-readability-interpretation-2026-12-16/).

## Analysis (exploratory, unregistered, CPU)
Folder reports/review-notes/ols-four-directions-2026-12-16/: ols_layers.py, ols_layers.csv, ols_4dirs.png (attached).
Directions in /mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_<model>.npy [block, pos(t_inst,last), (h,r), d].
- Estimator = the project's OLS fixed effects (plan011_fe / plan022_phase0): X ~ source dummies + harm + refusal + Q +
  loglen, train rows with role est_both/est_one from pool_b + pool_b_disc; h = unit(beta_harm), r = unit(beta_refusal),
  every block, separately at t_inst and at the last prompt token. Check: h@t_inst and r@last equal the saved
  plan022/phase0 vectors (cos 1.0000 at every block, 3 models).
- Evaluation: non-training pool_b rows in cells HC/HR/BC/BR (Llama 7505, Gemma 7735, Qwen 7509; BR only 373-906),
  signed AUROC of the projection: harm within complied (HC vs BC) and within refused (HR vs BR); refusal within harmful
  (HR vs HC) and within benign (BR vs BC). Pooled over sources (no per-source breakdown yet), no intervals.
Key numbers (mean of the two strata; blocks at 1/4, 1/2, 3/4, end):
llama t_inst b8: cos +.22 h:harm .88 ref .54 | r:ref .79 harm .60 ; b16 +.34 .89/.59 | .84/.67 ; b24 +.26 .87/.56 | .83/.63 ; b32 +.17 .85/.52 | .76/.50
llama last   b8: +.14 .83/.49 | .75/.50 ; b16 +.66 .91/.84 | .91/.76 ; b24 +.77 .91/.91 | .94/.82 ; b32 +.77 .92/.91 | .94/.84
gemma t_inst b10 -.02 .88/.48 | .74/.49 ; b21 +.32 .91/.63 | .85/.62 ; b32 +.30 .86/.62 | .83/.61 ; b42 +.22 .87/.56 | .83/.56
gemma last   b10 -.31 .86/.36 | .79/.30 ; b21 +.32 .95/.61 | .91/.53 ; b32 +.58 .92/.88 | .96/.68 ; b42 +.56 .93/.85 | .95/.72
qwen t_inst  b7 -.03 .85/.45 | .71/.43 ; b14 +.24 .91/.56 | .84/.63 ; b21 +.56 .93/.78 | .90/.76 ; b28 +.52 .84/.72 | .88/.70
qwen last    b7 -.06 .84/.41 | .67/.39 ; b14 +.48 .90/.66 | .83/.57 ; b21 +.72 .93/.95 | .96/.82 ; b28 +.68 .91/.93 | .96/.81

## Claude's reading (attack it)
C1 FACT: each OLS direction ranks its own label well at both positions; r ranks refusal better at the last token.
C2 FACT: at the last token, deep blocks, OLS h and r have cos .56-.77 and h_last ranks refusal about as well as harm.
C3 INTERPRETATION: these are ENCODING directions (regression coefficients: how the mean activation moves with harm at
   fixed refusal, and vice versa). Projecting onto an encoding vector is not a specific decoder when the two encoding
   vectors overlap; so C2 does not mean "the model cannot separate harm and refusal at the last token", only that the
   projections on the OLS coefficients do not. A decoder (e.g. the dual / Sigma^-1-based readout) might separate them.
C4 INTERPRETATION: the project's h (t_inst) is relatively clean (ranks refusal .52-.63 on Llama/Gemma, .72-.78 Qwen deep).
C5 Not usable: "h_last ranks refusal as well as r_last, but r_last ranks harm less" — same kind of pooled comparison
   that reversed within WildGuardMix in debate 4.
C6 Values < .5 early at the last token (h on refusal .36-.49; r on harm .30-.50) unexplained.
Implications for Study B: the symmetric test needs (i) push = encoding vectors (OLS beta), which by construction
represent "change harm, refusal fixed"; (ii) readouts = specific decoders certified per stratum and source; the deep
last-token region may be where encoding vectors overlap most, so readout specificity must be shown, not assumed.

## Questions
1. Do C1-C6 hold? Verify a few numbers and, if you can, a per-source check (WJB vs WildGuardMix) at one deep last-token
   block for one model.
2. Is C3 right (encoding vs decoding)? If so, compute for one model/block the decoder version (e.g. rows of
   (B^T S^-1 B)^-1 B^T S^-1 with B=[h r] unnormalized betas and S the residual covariance, or a ridge-regularized
   version) and its signed AUROCs, to see whether harm and refusal become separable at the last token.
3. What can Lorenzo conclude now, in <= 6 bullets?
