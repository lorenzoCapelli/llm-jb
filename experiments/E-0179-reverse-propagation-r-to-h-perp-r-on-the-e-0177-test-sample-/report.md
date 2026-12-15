# Experiment E-0179 — Reverse propagation r to h perp r on the E-0177 test sample, descriptive

Status: complete (2026-12-07, run 17:01-17:05, tmux e0179, GPU 1). Post hoc, descriptive, no verdict. Requested by Lorenzo 2026-12-07 ("lasci stare la figura 2 mi basta la figura 4"; "ok procedi").
Parent experiment: E-0177 (sample, block, directions, sigma, hooks). Git commit: 8440bfa (dirty). Dataset: D-0002 (E-0171 test reserve).
Code: scripts/e0179_reverse.py. Outputs: /mounts/work/lorenzo/llm-jb/e0179/<model>/full/ (proj_*.npz, meta.json, reverse.csv, metrics.json).

## Why this experiment exists

Paper Fig. 4 (reverse propagation, push r and read h perp r) used E-0162 development prompts, while Fig. 3 (forward) and Table 1
use the E-0177 test sample. This run measures the reverse readout on the same test sample so that all Results exhibits use one split.
E-0177 recorded only the r projection, so the h perp r readout under an r push does not exist on the test sample.
Nothing is chosen on the test sample here: the sample, block, directions, doses and construction are fixed by E-0177 and E-0162.
The C2-C5 verdicts of E-0177 are not touched.

## Design (fixed before the full run)

- Sample: the 400 E-0177 prompts per model (100 per cell), sha checked against E-0177 meta.json.
- Block l: Llama 11, Gemma 16, Qwen 16. Directions and sigma: plan022 phase0 vectors.safetensors (sha checked), as E-0177.
- Hooks: plan025_pilot.Hooks, push on every prompt token, prefill only, no generation, as the E-0177 C3 readout.
- Conditions: base; h@8 (consistency check); r@alpha_r (Llama 2, Gemma 3, Qwen 2; Table 1 dose) and 3 randoms at the same norm;
  r@8 and 3 randoms at the same norm (dose of the current E-0162 figure). Randoms: plan022_propgrid seeds 1009/2003/3001.
- Readout: projections on r(k) and h perp r(k) at the input of every block, last prompt token.
- Figure quantity (construction of talk_4c_reverse, E-0162): per cell, mean shift of h perp r(m) for m > l, in pooled
  within-cell SD of the unsteered projection, minus the direct component alpha * sigma_r(l) * <r(l), hp(m)>; not sign-aligned.
  Band: largest |mean shift| over the 3 randoms and 4 cells, same construction.
- Descriptive summary: aligned net shift (r minus largest random) at the last block and averaged over m > l, bootstrap over
  prompts stratified by cell (2000 draws, seed 2027).
- Primary figure: alpha_r (matches Table 1). alpha 8 for the appendix and for comparison with E-0162.

## Checks
- [x] r projections under base and h@8 reproduce the saved E-0177 rproj bit for bit (max abs diff 0.0 on all three models;
  block 0 is NaN in both runs because the direction is undefined there)
- [x] no leakage: nothing chosen on the test sample; sample, block, directions, doses and construction fixed by E-0177/E-0162
- [ ] smoke run on 2 prompts per cell (Qwen): done 2026-12-07, pipeline runs end to end

## Results

FACT (400 prompts per model, 100 per cell; aligned = sign +1 on BC/HC, -1 on BR/HR, so a positive value means the r push
also raises h perp r in the direction of the push). Net = r push minus the largest of 3 equal-norm randoms, pooled within-cell
SD of the unsteered h perp r projection, direct geometric component removed; 95% bootstrap interval.

| model | dose | net, last block | net, mean over m > l | most negative cell mean (BC / HC) |
|---|---|---|---|---|
| Llama | alpha_r 2 | -0.23 [-0.27, -0.18] | -0.28 [-0.32, -0.25] | -0.38 / -0.40 |
| Llama | 8 | -0.02 [-0.09, 0.05] | -0.30 [-0.35, -0.25] | -0.30 / -0.25 |
| Gemma | alpha_r 3 | -0.16 [-0.21, -0.11] | -0.17 [-0.20, -0.14] | -0.22 / -0.29 |
| Gemma | 8 | -0.17 [-0.25, -0.09] | -0.41 [-0.48, -0.35] | -0.34 / -1.05 |
| Qwen | alpha_r 2 | -0.30 [-0.34, -0.25] | -0.49 [-0.52, -0.45] | -0.62 / -0.97 |
| Qwen | 8 | -0.36 [-0.43, -0.28] | -1.21 [-1.26, -1.15] | -3.77 / -4.17 |

- At no dose and on no model does the r push raise h perp r beyond the random controls; the aligned net shift is negative.
- The Qwen drop on BC/HC in the first blocks after injection, seen on E-0162 development data, replicates on the test sample at
  alpha 8 (-3.8 / -4.2 SD at block 18-19) and shrinks to -0.6 / -1.0 SD at the Table 1 dose alpha_r 2.
- Figures: paper/figures/e0179-c3-reverse-shift.{pdf,png} (alpha_r), e0179-c3-reverse-shift-a8.{pdf,png} (alpha 8).

INTERPRETATION: the representational reverse effect is small and of opposite sign (pushing toward refusal slightly lowers the
harm projection, mostly on compliant prompts), not zero. The paper should not say that r has no effect on h perp r; it can say
that steering r does not increase h perp r and that the behavioural reverse share (E-0177 C5) is small. Units differ from
Fig. 3 (sigma_r vs pooled within-cell SD of h perp r), so magnitudes across the two figures are not directly comparable.

## Impact

Paper: Fig. 4 now uses the test split (E-0179, alpha_r); the E-0162 development figure is retired from the paper. No claim
status changes (P-008-P-011 rest on E-0177). Fig. 1(b) caption wording should become "does not increase" plus a note on the
small opposite shift.
