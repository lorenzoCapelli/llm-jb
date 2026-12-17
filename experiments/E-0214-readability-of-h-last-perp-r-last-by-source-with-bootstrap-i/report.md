# Experiment E-0214 — Readability of h_last perp r_last by source, with bootstrap intervals and a near-duplicate check, three models

Status: complete (2026-12-17, CPU). Rules written before the full run; a smoke on a subsample tested the pipeline (not
used). Rules applied unchanged.
Date: 2026-12-17
Requested by: Lorenzo ("ok va bene", on the minimal readability check of the new direction). Plan: PLAN-037.
Parent: exploratory OLS analysis (reports/review-notes/ols-four-directions-2026-12-16/), E-0210/E-0211 (same vectors).
Code: scripts/e0214_hlast_readability.py (CPU, refusal-cells env). Outputs: /mounts/work/lorenzo/llm-jb/e0214/{smoke,full}/.

## Why this experiment exists

The paper sentence "u = unit(h_last perp r_last) is a harm direction at fixed refusal" rests today on pooled AUROCs
without intervals (exploratory note of 2026-12-16). A reviewer can ask whether u reads harm or source composition, and
whether evaluation prompts are near copies of the fit prompts.

## Design

- Vectors: the saved U_<model>.npy (sha256 prefix Llama 4c1d66a51852, Gemma 60878a66713a, Qwen 2017cb1248c4), last
  prompt token; u_k = unit(h_k perp r_k) (the pushed vector at k = l), r_k.
- Rows: non-fit pool_b rows (fit = split train, role est_both/est_one), cells HC/HR/BC/BR, last-token activations
  (Llama 7505, Gemma 7735, Qwen 7509). Groups: pooled, WildJailbreak, WildGuardMix; each also without near duplicates.
  Smallest stratum per source: WGM BR 149 / 221 / 116, WJB BR 218 / 448 / 222.
- Signed AUROCs (as the exploratory script): harm_C (HC vs BC), harm_R (HR vs BR), ref_H (HR vs HC), ref_B (BR vs BC),
  every block (point), 95% percentile bootstrap (1000 draws, seed 2214, resampling within each class) at blocks l,
  (l + last)/2 and last (l = 11 / 16 / 16).
- Near duplicate: max char-4gram TF-IDF cosine against the fit prompts >= .80 (plan025_reserve recipe); exact prompt-ID
  overlap also counted. (The fit set has no family labels; near-duplicate clusters stand in for families.)

## Rules (fixed before the full run; per model)

- G1 (harm readable by source, at the push block l): PASS if the lower bound of the signed AUROC of u is > .5 for
  harm_C and harm_R within each of WJB and WGM; else FAIL.
- G2 (near duplicates): PASS if removing near duplicates changes every AUROC of u at block l (pooled, WJB, WGM) by < .02.
- Descriptive: refusal AUROCs of u within each source at l (flagged if outside [.35, .65]); the same table for r; the
  whole layer profile.

## Limits (known now)

Exploratory vectors fitted on the pool_b + pool_b_disc fit rows (no re-fit here); last token only; two sources carry
the per-source test (other sources pooled only); AUROC is a reading, not use (use is E-0211/E-0212/E-0213).

## Results

FACT (artifacts A-1081, A-1082; signed AUROC of u at the push block l, 95% bootstrap interval).

| Model (l) | group | harm_C | harm_R | ref_B | ref_H |
|---|---|---|---|---|---|
| Llama (11) | WJB | .98 [.97, .99] | .93 [.91, .95] | .62 [.57, .66] | .44 [.40, .48] |
| | WGM | .92 [.91, .93] | .82 [.79, .84] | .72 [.67, .76] | .43 [.40, .45] |
| Gemma (16) | WJB | .98 [.97, .98] | .95 [.94, .96] | .63 [.59, .66] | .40 [.37, .44] |
| | WGM | .94 [.93, .95] | .94 [.92, .95] | .57 [.52, .61] | .43 [.41, .46] |
| Qwen (16) | WJB | .97 [.97, .98] | 1.00 [.99, 1.00] | .26 [.22, .30] | .49 [.45, .53] |
| | WGM | .92 [.90, .93] | .96 [.94, .97] | .49 [.44, .55] | .52 [.49, .54] |

- G1 PASS on all three models; G2 PASS (near duplicates .5% of evaluation rows; largest AUROC change .001 / .004 / .001;
  exact prompt-ID overlap 0).
- u stays harm-readable at mid and last blocks (.80-.98 within each source).
- Cross-reading of u: outside [.35, .65] in Llama WGM ref_B (.72) and Qwen WJB ref_B (.26); ref_H is below .5 everywhere
  (harmful complied read slightly higher than harmful refused).
- For comparison, r at l ranks harm within refused at .42-.76 by source and, at deep blocks, .68-.91: r is less specific
  to refusal than u is to harm.

## Checks

- [x] no obvious data leakage (exact ID overlap 0; near-duplicate share .5%, removal changes AUROC <= .004)
- [x] artifacts exist
- [ ] metrics reproduced from saved outputs (single CPU run)
- [x] seed/variance policy respected (bootstrap seed 2214)

## Interpretation

INTERPRETATION. u is a harm direction at fixed refusal within each of the two large sources, not a source-composition
artefact, and evaluation rows are not near copies of the fit rows. It carries a small, stratum-dependent amount of
refusal information (benign stratum), so as a readout it is not perfectly specific; r is less specific than u.

## Conclusion

G1 PASS x3, G2 PASS x3. The sentence "u is a harm direction at fixed refusal" is supported by source on development rows.
