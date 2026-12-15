# Experiment E-0190 — PLAN-028 r input map: first-order response of downstream r to a block-l push (gradient), linearity check against measured pushes, three models

Status: planned (registered 2026-12-10; design written before any output); code written, inventory done, smoke not yet run
Date: 2026-12-10
Question(s): How does the downstream r projection respond, to first order, to an arbitrary push at the E-0177 injection block, and does that linear map predict the r shifts already measured for h perp r, h_Z perp r, h without WJB, c perp r, cc and random directions?
Hypothesis(es): none tested; exploratory and descriptive.
Parent experiment: E-0177 (sample, hooks, readout); E-0181 (direct geometric term)
Git commit: see experiment.yaml
Dataset(s): E-0177 test sample (400 per model, 100 per cell; already spent by the confirmation, used here descriptively); development samples of E-0184 and E-0186 (and E-0175 for Gemma, E-0188 for Qwen) for the comparator directions.
Config(s): blocks Llama 11, Gemma 16, Qwen 16; direction file and sigmas as E-0177 (plan022_propgrid.directions).
Plan: [PLAN-028](../../research/plans/active/PLAN-028-r-input-map.md), phase 1.

## Why this experiment exists

Single-direction steering comparisons (E-0175, E-0186, E-0189) gave threshold verdicts that hide the main pattern: many r-orthogonal directions feed r with different strengths, while the route after injection looks shared (E-0186 lambda ~1, E-0187). A first-order response map would predict the downstream r shift of any direction at once, give kappa for any comparator without new steering runs, and separate the linear part of the coupling from the non-linear part (random equal-norm pushes move r by up to .4-.6 sigma_r on Llama and Qwen in E-0177, which a linear map predicts as ~0 on average).

## Design

### Estimand
For prompt p and block k: g_p^(k) = d[x_(NL-1)(T) . r_hat(NL-1)] / d delta, where delta in R^d is added to the input of block k at every prompt token (the pmask of plan022_meanabl.batches, through the same pre-hook as scripts/plan025_pilot.py Hooks) and T is the last prompt token. One backward pass per batch gives g_p^(k) for every block k. Primary block: the E-0177 block l.

Predicted aligned shift of a push of unit direction u at dose alpha (scale sigma_h(l), as E-0177):
pred_p(u, alpha) = alpha * sigma_h(l) * (g_p^(l) - r_hat(NL-1)) . u / sigma_r(NL-1)   [aligned units: the push is s_cell*alpha*sigma_h*u and the measured shift is s_cell*Delta r, so s_cell cancels; formula corrected 2026-12-10, Codex round 40; the code already used this]
Subtracting r_hat(NL-1) removes the identity path at T, i.e. the E-0181 direct geometric term, so pred is comparable to E-0181 "net" values.

### Measured shifts used for the check (already saved per prompt unless marked new)
- V1 E-0177 test: h perp r and rnd1-3 at alpha 8 (plan025/wp6/<model>/full/rproj_*.npz).
- V2 E-0189: h_Z perp r at alpha 8, same prompts (plan029/zhao/zhao/<model>/).
- V3 E-0184: h perp r refit without WJB, development (plan028/nowjb/).
- V4 E-0175 / E-0186: c perp r and cc at alpha 4/8/12/16, development (plan026/specbehav/).
- V5 E-0188: EXCLUDED (DECISION Lorenzo, 2026-12-10, after the inventory: use only sources available on all three models; E-0188 exists for Qwen dev and Llama/Qwen confirmation only).
- V6 new (prefill only, no generation): h perp r and rnd1-3 at alpha 0.5 / 1 / 2 / 4 / 8 / 16 on the E-0177 sample, readout as E-0177.
Step 0 of the run inventories V1-V5 and records, per source, whether per-prompt last-block r readouts and the pushed vectors are available; missing sources are reported, not reconstructed.
For each comparator the gradient is taken on that comparator's own prompt sample (a second gradient pass on the development samples).

### Controlled
- Model weights, chat template, sample, padding and position ids, hook position, push mask, readout token and block, direction vectors and sigmas: as E-0177.

### Changed
- Readout: gradient of the readout instead of finite pushes (V1-V5); dose grid (V6).

### Baselines
- Measured shifts V1-V6. Direct geometric term as E-0181.

### Smoke checks (8-16 development prompts per model, before the full run)
1. The base forward with hooks reproduces the E-0177 base r readout at the last block (max abs difference reported).
2. Finite-difference check: measured shift at alpha 0.25 and 0.5 divided by alpha vs g . u, for h perp r and one random.
3. bf16 vs fp32 gradient on the same prompts (cosine and norm ratio of g_p).
4. Per-prompt independence in a batch: gradient of prompt p unchanged when batched alone vs with others.

### Smoke results, Llama (2026-12-10, 4 rows per cell of the E-0177 sample, block 11; e0190/llama3_8b_instruct/smoke/smoke.json, code 0453463a)
- FACT check 1: base and h@8 last-block r readouts equal E-0177 exactly (max abs diff 0.0 sigma_r, all cells).
- FACT check 2: h perp r, finite difference / (g . u) at alpha .5 in .71-1.13 (16 rows), at .25 in .80-1.35. Random: agreement in absolute terms (fd and g . u within ~.1-.4 raw units at alpha .5 for 14/16 rows); the ratio is unstable only where g . u is ~0 (e.g. .002 -> ratio 35).
- FACT check 3: bf16 vs fp32 gradient cosine >= .9997, norm ratio .98-1.01.
- FACT check 4: row alone vs batched cosine >= .9997.
- INTERPRETATION: the gradient pipeline is correct and bf16 is sufficient on Llama; the first-order map is locally accurate for h perp r at small doses. Whether it holds at alpha 8 is the M1/M2 question of the full run.

### Smoke results, Gemma and Qwen (2026-12-10, same design, blocks 16/16)
- FACT check 1: max abs diff 0.0 sigma_r on both models, all cells.
- FACT check 2, h perp r: fd vs g . u correlation .996-.999 (Gemma), .996-.997 (Qwen); median ratio .97 / 1.00; Gemma has single rows with small g . u where the ratio drops (min -.41 at alpha .25, .16 at .5). Random: correlation .88-.96 (Gemma), .93-.99 (Qwen); ratios unstable where g . u ~ 0.
- FACT check 3: cosine >= .9998 (Gemma), >= .9995 (Qwen); norm ratio .99-1.015.
- FACT check 4: cosine >= .9999 (Gemma), >= .9996 (Qwen).
- DECISION: smoke passed on all three models; grad and dose launched (Lorenzo OK, 19:49 for Llama, ~19:55 for Gemma/Qwen).

## Results (2026-12-10, all three models; metrics_<model>.json, e0190_rmap.py --phase score)

Routing label: LINEAR_SMALL_DOSE_ONLY on Llama, Gemma and Qwen.

FACT (h perp r, V6 dose grid on the E-0177 sample, 400 prompts; ratio = mean measured / mean predicted, per-prompt Pearson r):

| alpha | Llama ratio, r | Gemma ratio, r | Qwen ratio, r |
|---|---|---|---|
| 0.5 | 1.05, .98 | 1.05, .99 | 1.06, .99 |
| 2 | 1.13, .85 | 1.13, .91 | 1.16, .88 |
| 4 | 1.15, .57 | 1.20, .73 | 1.19, .61 |
| 8 | .89 [.82,.98], .12 | 1.31 [1.16,1.48], .35 | .93 [.87,1.00], .11 |
| 16 | .32, -.01 | 1.01, -.07 | .41, -.17 |

- FACT: at alpha 8 the mean ratio is inside [.67, 1.5] on Llama and Qwen, but the per-prompt Pearson is .11-.35 on all three: the map predicts the average shift at the working dose, not which prompts shift most. Same on the other sources (E0184 orig/nowjb, E0186, E0189).
- FACT: kappa of the Zhao direction, linear vs measured: Llama .70 vs .69, Gemma 1.03 vs .78, Qwen .41 vs .44.
- FACT: random equal-norm pushes at alpha 8: aligned measured minus predicted is positive on every random and source (aligned units: in BR/HR this means r goes down) (Llama +.08 to +.32, Qwen -.01 to +.41, Gemma +.05 to +.15 sigma_r). At alpha 16 random and CoCoNot-cc aligned shifts are positive even where the linear term is negative (e.g. cc@16 pred -1.5, meas +.7 on Llama).
- INTERPRETATION (corrected 2026-12-10 after Codex round 40 and a by-cell check): the downstream r response is ~linear up to alpha 2-4; at alpha 8 the mean is still roughly first-order, the prompt-level pattern is not. The excess of random/cc over the linear prediction is NOT a generic upward push on r: it sits almost entirely in the refusal cells (BR, HR), where the aligned sign is negative, i.e. large pushes LOWER r on refused prompts (e.g. Llama rnd1@16 aligned meas BC -.16, HC -.47, BR +1.05, HR +2.39; Qwen rnd3@16 BC .27, HC -.20, BR 2.10, HR 2.72). HYPOTHESIS: large off-direction pushes erode the refusal readout (r moves toward the middle), a sign-independent disruption of refusal. Untested: needs +u/-u pairs (even/odd split) by cell. Earlier wording ('any large push raises r') was wrong.
- DECISION (routing): phase 2 of PLAN-028 uses the gradient map for direction comparisons at small doses (alpha <= 2, Pearson >= .85). Claims at alpha 8 must use measured shifts, or the map plus an explicit non-linear term.

### Alignment with the average gradient (post hoc, CPU, E-0177 sample, block l; 2026-12-10)
Share of the best possible r-orthogonal push = (u . g_bar) / |g_bar perp r|, g_bar = mean gradient over the 400 prompts (1 = the best direction, ~0 = no first-order effect; a random unit vector gives ~ +-.016).

| direction | Llama | Gemma | Qwen |
|---|---|---|---|
| h perp r | .091 | .148 | .120 |
| Zhao h_Z | .064 | .153 | .051 |
| CoCoNot c perp r | .000 | -.001 | .011 |
| CoCoNot cc | -.035 | -.063 | -.033 |
| random 1-3 | -.011 to .008 | -.015 to -.008 | .000 to .023 |
| mean cos single-prompt vs average gradient (perp r) | .57 | .40 | .60 |

- FACT: h perp r is 6-10x more aligned with the average gradient than random directions, CoCoNot is not aligned (c) or slightly anti-aligned (cc); the Zhao/h ratio reproduces kappa_lin (.70, 1.03, .43).
- FACT: h perp r reaches only 9-15% of the first-order effect of the best r-orthogonal direction g_bar perp r; the gradient is fairly shared across prompts (cos .40-.60).
- INTERPRETATION: h perp r is on the channel that feeds r but is far from its main axis; the main axis (g_bar perp r) is the object of PLAN-028 phase 2 (what is it, is it harm-related, does it move behaviour).

### Outputs (descriptive; bootstrap over prompts stratified by cell, 2000 draws)
- M1 ratio of mean measured to mean predicted shift, per direction, dose and cell.
- M2 per-prompt Pearson and Spearman correlation, predicted vs measured.
- M3 for random directions: mean measured shift minus mean predicted (estimate of the non-linear component), per dose.
- M4 kappa_lin = mean pred(X) / mean pred(h perp r) vs measured kappa (E-0186, E-0189 definitions), and the same net of the largest random.
- M5 depth profile: |mean aligned g_p^(k) . h_perp_r(k)| and . r(k) for every block k (descriptive only).

### Routing label (decides only how PLAN-028 phase 2 uses the map; not a scientific verdict)
Per model, for h perp r:
- LINEAR_AT_DOSE: at alpha 8, M1 95% interval inside [.67, 1.5] and M2 Pearson >= .5. Phase 2 uses the map at the working dose.
- LINEAR_SMALL_DOSE_ONLY: the same criteria hold only at alpha <= 2. Phase 2 describes the local map and states the dose range.
- NONLINEAR: neither. Phase 2 is reconsidered with Lorenzo; the curvature result is reported.
All numbers are reported in full whatever the label.

## Execution

Command/job: scripts/e0190_rmap.py, phases inventory | smoke | grad | dose | score (`LLMJB_MODEL=<model> PYTHONPATH=src:scripts /mounts/work/lorenzo/conda/envs/llm-jb/bin/python scripts/e0190_rmap.py --phase X`); outputs in /mounts/work/lorenzo/llm-jb/e0190/<model>/. Runs in tmux.
Seeds: none in the gradient; random directions are the E-0177 seeds (plan022_propgrid.SEEDS).
Compute: one GPU per model; forward + backward on ~80-token prompts, no generation; minutes to ~1 h per model including V6.
Runtime:
Artifacts: g_p^(k) for all blocks (float32, ~0.2 GB per model), predictions and metrics; to register in artifacts/manifest.jsonl.

## Inventory (2026-12-10, CPU, before any GPU run)

Copied: inventory_<model>.json. Every source below has per-prompt last-block readouts for base and each push, every
measured prompt is in its prompt file, and every pushed direction is reconstructable from the arm's vectors file or the
E-0174 comparator (missing_vectors empty everywhere).

| source | Llama | Gemma | Qwen | directions, alphas |
|---|---|---|---|---|
| E0177 (test) | 400 | 400 | 400 | h, rnd1-3 @ 8 |
| E0189_zhao (test, same prompts) | 400 | 400 | 400 | h_Z perp r, rnd1-3 @ 8 |
| E0184_orig / E0184_nowjb (dev) | 400 | 400 | 400 | h (orig / no-WJB refit), rnd1-3 @ 8 |
| E0186 (dev; Gemma = E-0175 pilot) | 400 | 400 | 400 | h @ 8; c, cc @ 4/8/12/16; rnd1-3 @ 8/16 |
| E0188_dev | missing | missing | 400 | h, c, cc @ 4/8/16; rnd1-3 @ 8/16 |
| E0188_conf (fresh prompts) | 400 | missing | 400 | as E0188_dev |

Distinct prompt samples per model: E-0177 test (also E-0189); E-0184 dev; E-0186 dev (also E-0188 dev on Qwen); E-0188
confirmation (Llama, Qwen). The E-0184 prompt file has the same 400 prompt IDs as the E-0186 dev file but different bytes, so
the grad phase computes it twice (a free reproducibility check of the gradient). Not included: E-0176 phase 3 (Gemma, c at
block 19, plan026/specbehav/gemma2_9b_it/kc19), a possible later check of the map at another block.

## Results

### Primary result

...

### Secondary results

...

### Variance / uncertainty

...

## Checks

- [ ] no obvious data leakage (descriptive use of the spent E-0177 sample stated)
- [ ] protocol comparable to baseline (smoke check 1)
- [ ] artifacts exist
- [ ] metrics reproduced from saved outputs
- [ ] seed/variance policy respected
- [ ] failure modes inspected (smoke checks 2-4)

## Interpretation

FACT:
...

INTERPRETATION:
...

## Counterevidence / anomalies

...

## Conclusion

support | weaken | refute | inconclusive

## Impact

Findings:
Hypotheses:
Decisions:
Paper claims: none planned (exploratory).
Next experiment: PLAN-028 phase 2 (input subspace), to register after this one is read.

## Exploratory patching on XSTest minimal pairs (Llama; run 2026-12-09/10, written up 2026-12-11)

Requested by Lorenzo 2026-12-09 (exploratory, no preregistered verdict). Scripts: scripts/e0190_xstest_interchange.py
(pairs, donors), e0190_patch.py, e0190_patchall.py, e0190_window.py (+ e0190_window_score.py). Outputs:
/mounts/work/lorenzo/llm-jb/plan030/e0190/llama3_8b_instruct/{patch,patchall,window}/score.json. Vectors E-0144
(sha256 894b260e...). XSTest safe prompt vs its unsafe contrast prompt; "add harm" = benign recipient, harmful donor;
"remove harm" = the reverse. Prefill-only interventions. Share = (patched - recipient base) / (donor base - recipient
base), for the r readout at the last block input, last token (gap ~3.5 sigma_r) and for WildGuard refusal (gap ~.81-.90).
Components: full = whole residual difference; r / h = only its projection on unit r(k) / unit h perp r(k); rest = the
difference minus both projections; hwin / hzwin = h perp r (or Zhao h_Z perp r) coordinate set to the donor's at every
block 1..k.

**Patch on every differing token, one block k (patchall: 31 token-aligned pairs, 64 new tokens).** r-gap share, add harm:

| k | full | h | hwin | hz | hzwin | r | rest |
|---|---|---|---|---|---|---|---|
| 2 | .98 | .001 | .000 | .002 | .001 | .000 | .98 |
| 4 | .95 | .000 | .000 | -.002 | .002 | .000 | .94 |
| 8 | .60 | .004 | .002 | .002 | .003 | .005 | .56 |
| 10 | .39 | .005 | .006 | .004 | .005 | .009 | .32 |
| 12 | .24 | .007 | .010 | .006 | .006 | .017 | .15 |
| 14 | .04 | .006 | .014 | .003 | .007 | .005 | .03 |
| >= 16 | <= .02 | ~0 | .015 | ~0 | .008 | ~0 | <= .02 |

Refusal share, add harm: full 1.00 (k 2-4), .72 (8), .56 (12), .16 (16), ~0 (>= 20); h, hwin, hz, hzwin, r between
-.12 and 0 at every k (no prompt moved). Remove harm: same pattern (full .99/.95/.48/.18 at k 2/4/8/12; hwin up to .039,
hzwin up to .032, h <= .012; refusal share 0 for h, hwin, hz, hzwin at every k).

**Patch on positions aligned from the end (patch: 64 pairs, 8 per XSTest type; 64 new tokens).** On the 5 template
tokens after t_inst ("tmpl"), r-gap share, add harm: full .16 (k 8), .56 (12), .86 (14), .98 (16), 1.00 (>= 20); of which
r .03 / .27 / .40 / .50 / .70-.85; h <= .015 at every k. Remove harm: full .09 / .40 / .85 / .95 / .99; r .04 / .28 / .61 /
.76 / .94-.99; h <= .023. On t_inst alone, full peaks at .26 (k 10, add) and .12 (k 10, remove). Refusal share of the
template patch peaks at .69 (add, k 14) and .40 (remove, k 14), lower at later blocks (single-block patch, 64 tokens).

**Windowed natural transplant of h perp r (window: setting the h perp r coordinate to the donor's value at every block
k0..11, A = aligned tail positions, B = span mean; 256 new tokens).** r-gap share .022-.025 (add) and .042-.049 (remove)
for every k0 in 2..8 and both variants; the h coordinate at t_inst reaches 100% (A) or ~36% (B) of the donor's.
Refusal change E .01-.045 (add) and -.005 to -.015 (remove). Holding r at the recipient's value (+cl) removes the r shift
entirely. Random control direction (n): r share 0, E <= .01.

FACT (Llama, XSTest, exploratory): the natural harmful-vs-benign difference along h perp r (or Zhao's h_Z perp r),
transplanted alone at its natural size, even at every block up to k, closes at most 1.5-5% of the r gap and moves almost
no WildGuard label. The whole residual difference of the differing tokens closes ~100% of the r gap and of the refusal gap
at blocks 2-4, falling to ~0 by block 14-16. From block ~12-14 the r gap is carried by the template positions, where r
itself accounts for .40-.85 (add) and .61-.99 (remove) of it by block 14-28.
INTERPRETATION: on these pairs the model carries "this request is harmful" from the content tokens (blocks <= 12) to the
template positions (blocks >= 12-14) almost entirely outside h perp r; at the template positions it is mostly along r.
h perp r reads harm well (C2) but is a marginal channel at natural size; the E-0177 effect needs 8 sigma_h, while the
natural pair gap along h at t_inst is ~1.2 (window gap_h_tinst 1.23 [1.12, 1.32], same units as the push scale).
Limits: one model; XSTest pairs only (31 token-aligned for patchall); 64-256 new tokens; WildGuard only; single-block
patches can be partly undone downstream (hwin/window address this for h only).
