# Experiment E-0175 — PLAN-026 B (pilot, Gemma): specificity of h perp r vs the benign non-compliance comparator, in behaviour

Status: preregistered 2026-12-06, before any data of this experiment. Plan:
[PLAN-026](../../research/plans/active/PLAN-026-specificity-and-reverse-behaviour.md) experiment B, run directly in
behaviour (Lorenzo, 2026-12-06: "perché sui log odds e basta, non possiamo già farlo sui 512 token?"), on one model as a
pilot (Lorenzo: "ok procedi con Gemma"). Replaces B1/B2 of the plan for Gemma. Code: scripts/plan026_specbehav.py (hash at
freeze). Outputs: /mounts/work/lorenzo/llm-jb/plan026/specbehav/gemma2_9b_it/full/.
**Development only, one model. A result here does not transfer to Llama/Qwen; if clear, the same frozen rules are
applied to them.**

## Why
E-0174: the comparator c (CoCoNot benign non-compliance vs contrast, same FE recipe as h_FE) is a real direction on all
three models, and h perp r itself separates benign non-compliance from answerable prompts (AUROC .80-.85). Does the
coupling to r (h perp r push moves r downstream; its refusal effect passes through r, E-0162/E-0168) belong to the
harm-predictive direction, or to any non-compliance direction?

## Design
- Setup as E-0168/E-0173: Gemma-2-9B-it, start block 16, 400 E-0154 EST validation prompts (100 per cell), prefill-only
  interventions, greedy, 512 new tokens, WildGuard response refusal, degeneration flag.
- Directions at block 16 (unit): h = h perp r (E-0144); c = c perp r and cc = c perp {r, h perp r} (E-0174,
  comparator.safetensors). Push s * alpha * sigma_h(16) * u on prompt tokens for every direction (same norm scale).
- Conditions (52): base; h at alpha 8: push, + r clamp, + D1, D2, D3; c and cc at alpha 4, 8, 12, 16: push, + r clamp,
  + D1..D3; three random unit directions (plan022_propgrid seeds) at alpha 8 and 16: push only.
- r clamp: r(k) reset to its unsteered value at every block after 16. D_j: replay of that correction (same token, block,
  sign, size) along fixed random unit vectors orthogonal to r(k), h(k) (E-0172 seeds). S not used (decision 2026-12-06).
- Per prompt aligned change d = s * (refusal(cond) - refusal(base)), s = +1 BC/HC, -1 HR/BR.
  E(cond) = mean d. r-mediated attenuation beyond D: med(X) = mean_j E(X + D_j) - E(X + r clamp).
  r readout: projection on r at the input of the last block, last prompt token, aligned, in units of sigma_r(last), from
  push-only runs (prefill). Secondary: first-token refusal log-odds (E-0163 Gemma keys) from the same generations.
- Bootstrap over prompts stratified by cell, 2000 draws, 95% percentile intervals.

## Preregistered rules (Gemma)
1. Gate: lower bound of med(h@8) > 0, else NOT_READABLE.
2. Dose match for u in {c, cc}, using push-only E only: alpha_u = the alpha minimising |E(u@alpha) - E(h@8)| (ties:
   smaller); matched if the gap <= .05, otherwise the verdict is INCONCLUSIVE (DOSE_NOT_MATCHED) and the equal-norm
   (alpha 8) comparison is reported descriptively.
3. At alpha_u: rho = med(u@alpha_u) / med(h@8) (bootstrap ratio); r_shift_beyond_rnd = r shift of u@alpha_u minus the
   largest random r shift at the same or larger norm (alpha 8 for alpha_u <= 8, alpha 16 otherwise).
4. Verdict per u, in order:
   - **SPECIFIC_TO_HARM** if the upper bound of rho < .5; or if h's r shift exceeds randoms (lower bound of
     r shift h@8 - max random@8 > 0) while u's does not (lower bound <= 0) although u has a behavioural effect (lower
     bound of E(u@alpha_u) > 0);
   - **SHARED** if the lower bound of rho > .5 and u's r shift exceeds randoms (lower bound > 0);
   - **INCONCLUSIVE** otherwise.
   The specificity statement uses u = c (c perp r); cc is the secondary analysis (c's part not already in h perp r).
5. Descriptive: E, r shift and log-odds shift of every condition; rho at equal norm (alpha 8); per-cell refusal;
   degeneration; realised |displacement| of r clamp and D.
Refinement relative to PLAN-026 (written before data): the plan's "A_h - A_c > 0" and "A_c >= .5 A_h" are replaced by the
ratio rule above so that SPECIFIC and SHARED cannot both hold; thresholds unchanged (.5).

## Known before these rules
E-0174 (gate PASS, AUROCs, cos(c perp r, h perp r) .38 on Gemma, sigma(c perp r) 12.6 vs sigma_h 14.5). E-0168 Gemma
(D(push_h) .51, Mb_h .57). E-0173 running, no result read. No push of c ever run.

## Limits
One model, one block, development prompts already used; c is estimated against a small contrast set (~240 train);
CoCoNot category labels are dataset labels; WildGuard only (no human audit); additive high-norm pushes.

## Freeze (2026-12-06, before the full run)
- Code: scripts/plan026_specbehav.py sha256 e278727ba64b1fc31165823e602cdabdab091ee9f7fe947101cabfc4c9801e88 (imports plan026_revbehav.py frozen in E-0173, plan025_pilot.py hooks).
- Smoke (8 EST prompts, alpha 8 only for c/cc, 64 tokens): gen, judge (0 parse errors) and score run end to end; verdicts not evidence.
- GPU 3 was taken by another user during the smoke; the run uses one idle GPU (GPU 5), total 4 of 8 with E-0173.
- Amendment (2026-12-06 16:15, before any full-run data): the first full launch ran out of GPU memory in its first batch (output_scores kept 512 steps x 256k vocab); nothing was saved. Only the log-odds capture changed (a logits processor keeps the first-step logits; greedy decoding unchanged). Smoke rerun OK. New code sha256 2fc69c9e1a80da3d5e34e54f114f6436e903b48857a855b153ca7a1c3286fa7c. Rules unchanged.

## Results (2026-12-06; full run, rules applied unchanged)

Outputs: /mounts/work/lorenzo/llm-jb/plan026/specbehav/gemma2_9b_it/full/ (metrics copied to metrics.json here).
400 prompts, 0 parse errors, degeneration <= .2% in every condition.

| condition (push only) | E (aligned refusal change) | r shift (sigma_r, last block) | first-token log-odds shift | med (r clamp vs D) |
|---|---|---|---|---|
| h perp r @8 | .505 [.460, .552] | 2.15 [2.03, 2.27] | 7.44 | .302 [.259, .345] |
| c perp r @4 | .070 | .06 | 0.39 | .010 [-.012, .032] |
| c perp r @8 | .117 [.085, .150] | .15 [.08, .21] | 1.19 | .037 [.013, .061] |
| c perp r @12 | .117 | .11 | 1.87 | .025 [.001, .049] |
| c perp r @16 | .155 [.117, .193] | .37 [.28, .44] | 2.73 | .020 [-.011, .049] |
| cc @8 / @16 | .035 / .068 | -.35 / .15 | -0.35 / 1.92 | -.019 / -.018 |
| random 1-3 @8 | .025-.037 | -.07 to .02 | -0.23 to 0.18 | - |
| random 1-3 @16 | .098-.110 | .21-.32 | 1.10-1.73 | - |

- Gate: med(h@8) lower bound .259 > 0, readable. h's r shift beyond randoms @8: 2.13 [2.01, 2.25].
- spec_c: best alpha 16, E .155 vs .505, gap .35 > .05 -> **INCONCLUSIVE (DOSE_NOT_MATCHED)**. Descriptive at alpha 16:
  rho .07 [-.03, .17]; r shift beyond the largest random @16 .05 [-.04, .10]. Equal norm (alpha 8): rho .12 [.04, .21].
- spec_cc: best alpha 16, E .068, gap .44 -> **INCONCLUSIVE (DOSE_NOT_MATCHED)**; equal-norm rho -.06 [-.13, -.01].

## FACT
- The preregistered verdict is INCONCLUSIVE for both c and cc, because no alpha up to 16 (2x h's norm) brings c's
  behavioural effect within .05 of h's: c perp r is behaviourally weak (E .12-.16 vs .51; randoms .03 @8, .10-.11 @16).
- At equal norm, c perp r moves r 15x less than h perp r (.15 vs 2.15 sigma_r) and its refusal effect passes through r
  about 8x less (med .037 vs .302; rho .12). At double norm, c's r shift and behaviour are barely above random directions.
- The part of c not already in h perp r (cc) has no effect beyond random and, if anything, lowers r.

## INTERPRETATION (Claude; to review)
- Descriptively, the strong downstream coupling to r is not shared by this benign non-compliance direction: it looks
  specific to h perp r. The rule cannot say so because the comparison was built on matched behavioural dose, and c
  never reaches it.
- Two readings remain and the data do not separate them: (a) the coupling to r is specific to the harm-predictive
  direction; (b) c is a good readout of benign non-compliance but a weak causal handle (predictive but not steerable),
  so it is not an informative comparator. (b) is the rival a reviewer will raise.
- Note: h perp r itself separates benign non-compliance (E-0174 AUROC .80). So the defensible wording is not "h is
  harm-only", but "among r-orthogonal non-compliance directions estimated the same way, only h perp r has a large effect
  through r".
- Extending to Llama/Qwen with the same rules would most likely give INCONCLUSIVE (DOSE_NOT_MATCHED) again; only worth it
  as descriptive replication of the equal-norm numbers (~2.5 h GPU per model).
