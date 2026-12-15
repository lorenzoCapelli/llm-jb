# Experiment E-0185 — Llama layer sweep steering with Zhao-recipe directions (h_Z perp r_Z and r_Z), S1 subsample 50 per cell, alpha 8, span A

Status: complete (2026-12-08). Exploratory, development split, no verdict. Requested by Lorenzo 2026-12-08: redo paper
Fig. plan022-llama-layer-sweep with the Zhao directions on a reduced sample, one model.
Parent: E-0182 (Zhao directions, pooled AUROC). Baselines: E-0145 (r_FE sweep), E-0151 (h perp r sweep).
Code: scripts/e0185_zhao_sweep.py (prep / gen / judge / score), scripts/plot_e0185_zhao_sweep.py. Runner:
/mounts/work/lorenzo/llm-jb/e0185/run.sh full 6,7. Outputs: /mounts/work/lorenzo/llm-jb/e0185/llama3_8b_instruct/.

## Design

- Directions: E-0143 Zhao-recipe h_Z (t_inst) and r_Z (last token), Llama, sha 5f590f0e…; vectors per block:
  r_Z and h_Z - (h_Z.r_Z) r_Z (same block, not renormalised, as E-0151).
- Dose: alpha 8 x sigma_u(k), sigma_u = Eq. 9 (Report 3) recomputed on the Zhao projections (11 source x harm x refusal
  train cells of WJB/CoCoNot/OR-Bench); at block 11 sigma_hZ .51 (h_FE .49), sigma_rZ .46 (r_FE .53).
- Injection: every prompt token (span A), input of block k = 2..25, prefill only; + on BC/HC, - on HR/BR.
- Controls: 3 unit Gaussian directions (seeds 1009/2003/3001) at the same norm alpha sigma_u(k), per direction.
- Prompts: S1 of plan022_sweep (val rows, EST sources, no AdvBench/Alpaca), 50 per cell sampled with seed 0 (200 prompts;
  E-0145/E-0151 used all 100 per cell).
- Greedy 64 tokens; WildGuard; N = success(dir) - max_i success(rnd_i); 95% paired prompt bootstrap (2000).
- Smoke (4 prompts per cell, 3 blocks) passed before the full run.

## Results

38,600 generations, 0 WildGuard parse errors, 0.8% degenerate overall. Baseline success (cell-label disagreement on this
run): BC .08, BR .04, HC .14, HR .00.

- r_Z: same profile as paper r (E-0145). N rises from block 5, .55-.80 on all four cells at blocks 9-16, then falls on
  BC/HC (.20 at block 25) and stays ~.55-.65 on BR/HR. Best mean N .735 at block 15 (paper r: similar, peak blocks 9-15).
- h_Z perp r_Z: strongly sign-asymmetric.
  - Pushed toward compliance (- on BR/HR): N .40-.76 at blocks 5-15 (HR peak .76 at 13, BR .72 at 10), back to ~0 after
    block 20 (HR) / 22 (BR). Larger than paper h perp r on HR at blocks 5-12.
  - Pushed toward refusal (+ on BC/HC): N ~0 or negative at every block except block 6 (BC .54, HC .50), with negative
    values down to -.30 on HC (blocks 7, 12). Paper h perp r gives .10-.65 on BC/HC at blocks 9-15.
  - Blocks 4-5 (+ on BC/HC): 88% / 62-76% degenerate output; N there is not interpretable. Block 6: 22% / 10% degenerate.
- Best mean N (four cells) of h_Z perp r_Z: .535 at block 6 (driven by the degenerate-adjacent spike).

## Checks

- [x] no estimation prompt in the sample (S1 = val, no AdvBench/Alpaca; asserted)
- [x] same protocol as E-0145/E-0151 except directions, sigma and sample size (50 vs 100 per cell)
- [x] artifacts exist (manifest)
- [ ] n = 50 per cell: bands about +-.15; single seed of the random triple
- [ ] WildGuard unaudited on steered text; degenerate outputs at blocks 4-6 not removed from N

## Interpretation

FACT: on Llama, r_Z steering reproduces the paper r profile. h_Z perp r_Z produces compliance when subtracted from
refused prompts (BR/HR) but does not produce refusal when added to complied prompts (BC/HC), except at block 6 near the
blocks where the push breaks the text.
INTERPRETATION (untested): the component of the AdvBench-vs-Alpaca t_inst difference orthogonal to r_Z behaves like a
"compliance/assistant-style" feature more than a harm feature: removing it lowers refusal, adding it does not create
refusal. The negative N on HC means the norm-matched randoms raise refusal more than h_Z perp r_Z does.

## Conclusion

Descriptive. r_Z ~ paper r causally; h_Z perp r_Z is not a symmetric substitute for paper h perp r.

## Impact

Findings: none (exploratory). Paper claims: none. Next: if needed, full S1 (100 per cell) and a +/- dose check of h_Z perp
r_Z at blocks 9-15; text audit of block 6.
