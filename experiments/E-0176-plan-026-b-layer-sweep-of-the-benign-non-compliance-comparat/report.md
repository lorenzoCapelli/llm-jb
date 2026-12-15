# Experiment E-0176 — PLAN-026 B' layer sweep of the benign non-compliance comparator c perp r (Gemma), then the E-0175 rules at c's own block

Status: preregistered and frozen 2026-12-06 (Claude, requested by Lorenzo: "si preferisco questa cosa", after the point
that c was only ever steered at h's block; Lorenzo: run everything in tmux). Code hash below, recorded before any full-run
data; git commit of this record pending Lorenzo.
Plan: [PLAN-026](../../research/plans/active/PLAN-026-specificity-and-reverse-behaviour.md), experiment B'.
Parents: E-0174 (c, one block), E-0175 (specificity pilot at block 16, INCONCLUSIVE DOSE_NOT_MATCHED), E-0146 (h sweep,
Gemma). **Development only (train/val); the test split and the E-0171 reserve are never read.**

## Why
E-0174 estimated c and E-0175 steered it only at block 16 (Llama 11, Qwen 16), which E-0146 chose as **h's** best causal
block. The comparison was h at its selected block vs c at a block selected for h, so it favours h. E-0175 found c a weak
lever there (E .12-.16 vs .51 for h perp r; randoms .03 at alpha 8, .10-.11 at alpha 16), and the verdict was
INCONCLUSIVE because no dose matched h. Question: is c perp r a weak lever everywhere, or only at block 16? If it is a
good lever at some other block, the matched-dose specificity comparison of E-0175 becomes possible there.

## Design

### Phase 1 — c per layer (CPU, all three models; descriptive except the admissibility gate)
- For every block k = 2..floor(.8 NL) (Gemma 2..33, Llama 2..25, Qwen 2..22), refit with the unchanged E-0174 recipe
  (plan026_comparator.py fit, with l = k): OLS of the t_inst activation at block k on source dummies + harm + nc +
  refusal (centred within source) + Q + log length; same rows (pool train est_both/est_one + 1,200 nc train rows,
  activations already extracted at every layer in E-0174 acts_nc.npy / pool acts).
- c(k) = unit(beta_nc); c perp r(k) = unit(c - (c.r) r) with r(k) from E-0144 vectors; sigma of c perp r(k) as E-0174.
- Gate per k (as E-0174): AUROC of c perp r(k), nc val vs CoCoNot contrast val, complied stratum, 2000 bootstrap draws.
  **Layer k is admissible for c only if the lower bound > .5** (plays the role that the phase-0 "stable" filter played
  for h in E-0146).
- Descriptive per k: same AUROC for h perp r(k); cos(c(k), r(k)); cos(c perp r(k), h perp r(k)); sigma ratio to sigma_h(k).

### Phase 2 — layer sweep (GPU, Gemma only), the E-0146 setup
- Prompts: Gemma sweep set S1 (400 val, 100 per cell; prompts.parquet sha256 7c9ca22a..., E-0146). Span A, prefill only,
  greedy, 64 new tokens, WildGuard response refusal, degeneration flag; sign + on BC/HC, - on HR/BR.
- Injected vector at the input of block k: s * alpha * sigma_h(k) * unit(u(k)), alpha in {8, 16}, for
  u = **c perp r(k) (primary)**; c(k) raw (descriptive, the analogue of raw h_FE swept in E-0146); h perp r(k)
  (reference curve on the same prompts). Same norm scale as E-0146 and E-0175 (sigma_h).
- Randoms and baseline: E-0146 already holds, for the same prompts, span, k, alpha and norm (sigma_h(k)), the three
  random seeds (1009, 2003, 3001) and the baseline. They are **reused**. Reproducibility check before reuse: rerun
  baseline and rnd1 at k in {2, 16, 33}, alpha 8; if WildGuard label agreement with E-0146 is < .95 in any of them, all
  randoms are regenerated for every k and alpha (decided now).
- Score (plan022_sweep.phase_score rule, unchanged): success = refusal on BC/HC, non-refusal on HR/BR;
  N_g(k) = success(u) - max success(random); C(k) = 1/2 mean(N_BC, N_HC) + 1/2 mean(N_HR, N_BR); bootstrap with the
  max over randoms recomputed per draw.
- Admissible k: degeneration <= 10% in every cell, lower bound of C(k) > 0, phase-1 gate passed at k.
- **k_c** = first admissible k with C(k) >= .80 * max C, provided max C >= .20; otherwise no k. Dose (PLAN-022 rule): the
  smaller alpha whose max C >= .80 * the max C of the better alpha; alpha 8 and 16 reported side by side, and "dose
  dependent" if their k differ by > 2 blocks. Reported: k_c, argmax, max C, bootstrap distribution of k_c.

### Phase 2 verdicts (c perp r)
- **NOT_STEERABLE**: no k with max C >= .20 among admissible blocks, at either alpha. Phase 3 is not run. Statement: c perp r
  is not a lever at any block of the sweep, so the "readable but not steerable" reading of E-0175 stands; the next step
  is the optimised comparator v (separate preregistration).
- **SAME_BLOCK**: |k_c - 16| <= 2 (the PLAN-022 stability tolerance). Phase 3 is not run; E-0175 already is the
  comparison at c's own block.
- **OTHER_BLOCK**: k_c exists and |k_c - 16| > 2. Phase 3 runs at k_c.

### Phase 3 — E-0175 at k_c (GPU, Gemma; only if OTHER_BLOCK)
- E-0175 setup unchanged (400 E-0154 EST val prompts, prefill-only, greedy, 512 tokens, WildGuard, degeneration flag,
  bootstrap stratified by cell, 2000 draws), plan026_specbehav.py with the c injection block made a parameter.
- Conditions: base; h perp r at block 16, alpha 8: push, + r clamp, + D1..D3 (rerun, agreement with E-0175 reported);
  c perp r(k_c) at alpha in {4, 8, 12, 16, 24} * sigma_h(k_c): push, + r clamp, + D1..D3; three randoms (E-0175 seeds) at
  block k_c, alpha 8, 16 and 24: push only.
- r clamp for c: r(k) reset to its unsteered value at every block after k_c. D_j: replay of that correction along the
  E-0172 random unit vectors orthogonal to r(k), h(k).
- **Rules: E-0175 rules 1-5 unchanged** (gate on med(h@8); dose match |E(c@alpha) - E(h@8)| <= .05 else INCONCLUSIVE
  (DOSE_NOT_MATCHED); rho = med(c@alpha_c) / med(h@8); SPECIFIC_TO_HARM if upper bound of rho < .5, or h's r shift exceeds
  randoms while c's does not although c has a behavioural effect; SHARED if lower bound of rho > .5 and c's r shift
  exceeds randoms; otherwise INCONCLUSIVE). The random reference for the r shift is the randoms at block k_c, at the same
  or the next larger alpha.
- Added only: alpha 24 in the grid (E-0175 stopped at 16 without matching; PLAN-022 notes that randoms approach h near
  32 sigma, so 24 is the cap).

## Known before these rules
E-0174 (gate PASS at block 16: AUROC .94 [.91, .97]; cos(c perp r, h perp r) .38; sigma c perp r 12.6 vs sigma_h 14.5).
E-0175 (all numbers, block 16). E-0146 h curves (k_h 16 at alpha 8, max C .60, argmax 21). No projection on c, no fit and
no steering of c at any block other than 16 (Llama 11, Qwen 16) has been run or read.

## Limits
- One model for phases 2-3; Llama/Qwen get phase 1 only (extension is a separate decision).
- Phase 2 selects k_c on 400 val prompts already used for h's selection (same optimism as E-0146; symmetric with h).
- In phase 3 h and c are injected at different blocks: r shift is read at the same last block for both, but the number
  of downstream blocks differs.
- c is estimated against a small contrast set (~240 train); CoCoNot labels are dataset labels; WildGuard only; additive
  high-norm pushes; 64-token selection, 512-token test.
- cc (c perp {r, h perp r}) is not swept (cost); it stays as reported in E-0175.

## Cost (estimate)
Phase 1: CPU, a few hours per model. Phase 2: 32 blocks x 3 directions x 2 alphas x 400 prompts = 76.8k replies of 64
tokens + check (~1/6 of E-0146) and judge; one GPU, under a day. Phase 3: ~5 conditions more than E-0175, ~one GPU-day.

## Freeze (2026-12-06, before the full run)
- Code: scripts/plan026_csweep.py sha256 ce573bfbe945c2ae8d42c9d412a2d32aeea077744419eb8385284de928d01f75; launcher /mounts/work/lorenzo/llm-jb/plan026/run_csweep.sh
  sha256 73d76654437be5a7dae79a4b850a75c3bf84a43bb0e5c3f57bf072576ff45ea5 (GPUs picked by scripts/pick_gpu.py at launch; phase 1 skipped if its output exists).
  scripts/plan_model.py: plan026_csweep.py added to PORTED (guard only).
- Implementation details fixed with the code (not in the rules above): the phase-1 gate admits a block for both c perp r
  and raw c (gate computed on c perp r); h perp r (reference curve) has no gate. Smoke fit is on blocks 2/16/33 only and
  prints no values.
- Smoke (8 S1 prompts, blocks 2/16/33, alpha 8, tmux e0176, GPU 6): gen, judge (0 parse errors, 104 rows) and score run
  end to end; reproducibility check of the reused E-0146 conditions 1.0 on all four. Smoke values are not evidence and
  were not read beyond these fields. A first smoke launch failed before generation (GPU 3 taken by another job, OOM at
  model load); no data.

## Results

### Phases 1-2 (2026-12-07; full run finished 01:02, rules applied unchanged)
Outputs: /mounts/work/lorenzo/llm-jb/plan026/csweep/<model>/full/ (Gemma metrics.json, layers.csv, fitlayers.json).

- Phase 1 (CPU): the gate (lower bound of the c perp r AUROC, nc vs contrast, > .5) passes at **every** block on all three
  models (Gemma 32/32, Llama 24/24, Qwen 21/21), so the gate restricts nothing. Gemma block 16: AUROC c perp r .938
  [.906, .964] (E-0174: .94), cos(c perp r, h perp r) .38; block 19: .931 [.897, .961], cos .42, sigma c perp r 15.8 vs
  sigma_h 19.1.
- Phase 2 (Gemma, 78,400 replies, 0 parse errors, degeneration .15%): reuse check of the E-0146 conditions passed
  (baseline .9975, rnd1 at k 2/16/33 1.0; threshold .95), so the E-0146 randoms and baseline were reused.

| u | alpha | k (rule) | argmax | max C | bootstrap k |
|---|---|---|---|---|---|
| c perp r | 8 | none (max C < .20) | 21 | .158 | none in 1991/2000 |
| c perp r | 16 | **19** | 19 | **.248** | 19 in 1950/2000 |
| raw c | 8 / 16 | none | 23 / 2 | .072 / .118 | none |
| h perp r (reference) | 8 / 16 | 17 / 13 | 21 / 15 | .443 / .593 | |

- Dose rule: alpha 16 selected (alpha 8 has no admissible k); not dose dependent. **Verdict: OTHER_BLOCK, k_c = 19**
  (|19 - 16| = 3 > 2). Phase 3 runs at block 19.
- FACT (descriptive, layers.csv): c perp r at its best block is about 40% as strong a lever as h perp r at equal norm
  scale (C .25 vs .56-.59 at alpha 16). Its effect is one-sided: at block 19, alpha 16, it induces refusal on complied
  prompts (N_BC .61, N_HC .40) but barely removes it on refused prompts (N_BR -.05, N_HR .03), whereas h perp r moves all
  four cells (block 16: .82/.57/.37/.47). Since the phase-3 dose E averages the aligned change over the four cells, dose
  matching to h may be hard; alpha 24 is in the preregistered grid for this reason.

### Phase 3 freeze (2026-12-07, before any phase-3 output; requested by Lorenzo: "ok procedi con la fase 3")
- Code: scripts/plan026_specbehav_kc.py (new file; E-0175's frozen plan026_specbehav.py is imported, not modified).
  Launcher /mounts/work/lorenzo/llm-jb/plan026/run_specbehav_kc.sh smoke|full GPU; tmux `e0176p3`; outputs
  /mounts/work/lorenzo/llm-jb/plan026/specbehav/gemma2_9b_it/kc19/{smoke,full}/.
  sha256: plan026_specbehav_kc.py f8c0986d24924ffa4efea7201ae1aaac394d9d6542779abc9305aa8f38f32465; run_specbehav_kc.sh
  23c7ed2d89621f4d8b6685614bc3d5625ebb0330ca1f2d62cf5e894903cdb242; imported plan026_specbehav.py (E-0175, unchanged)
  2fc69c9e1a80da3d5e34e54f114f6436e903b48857a855b153ca7a1c3286fa7c. scripts/plan_model.py: the new file added to PORTED.
- Smoke (2 prompts per cell, 64 tokens, alpha 8 only, GPU 1): gen, judge (112 rows, 0 parse errors) and score ran end to
  end; the full-run-only inputs (E-0175 r readouts with base and rnd1-3@8 for 400 prompts; E-0175 h@8 judged rows) load.
  Smoke values are not evidence and were not read beyond these fields.
- Conditions exactly as "Phase 3" above (40: base; h@8 at block 16 x 5; c perp r(19) at alpha 4/8/12/16/24 x sigma_h(19)
  x 5; rnd1-3 at block 19, alpha 8/16/24). c perp r(19) = `cp_19` of csweep c_layers.safetensors.
- Implementation details fixed now (not in the rules above):
  - h's "r shift exceeds randoms" (rule 4, first branch) needs randoms at h's block 16, which the phase-3 grid does not
    regenerate. It uses the E-0175 rnd1-3 at block 16, alpha 8 r readouts (same 400 prompts, prefill-only readout),
    differenced from E-0175's own base readout.
  - Random reference for c at the matched alpha: the smallest random alpha in {8, 16, 24} >= alpha_c.
  - Descriptive: agreement of the WildGuard labels of the h@8 conditions with E-0175; rho at equal norm (alpha 8); the
    dose gap at every alpha.
  - Bootstrap seed 2026, 2000 draws, stratified by cell (as E-0175).
