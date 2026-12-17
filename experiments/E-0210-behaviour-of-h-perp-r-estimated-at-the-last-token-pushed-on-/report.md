# Experiment E-0210 — Behaviour of h perp r estimated at the last token, pushed on all prompt tokens at the E-0168 blocks, three models

Status: COMPLETE (2026-12-16). Rules below were written before any E-0210 output; launched on Lorenzo's go (2026-12-16).
Date: 2026-12-16
Requested by: Lorenzo ("io farei a sui tre modelli prepara il piano"; push on all tokens, same blocks as the old
h perp r; do not rerun conditions that already exist).
Parent experiment: E-0168 (same prompts, blocks, dose rule, hooks, decoding and judge).
Git commit: see experiment.yaml (branch review-notes/h-r-directions-2026-12-16).
Dataset(s): E-0154 EST validation set, 100 prompts per cell, via /mounts/work/lorenzo/llm-jb/plan022/confirm/<model>/prompts.parquet
(sha256 prefix: Llama 61d9e4a0c95e, Gemma 7dd996708fff, Qwen 7696e447ea8b). Development only; the E-0171 test reserve is
not read.
Config(s): to be written as scripts/e0210_hlast_behav.py (wraps scripts/plan022_behav.py, whose sha256 81235be1... equals
the E-0168 freeze).

## Why this experiment exists

Every steering result so far pushes h perp r = h_FE (fitted at t_inst) orthogonalized against r_FE (fitted at the last
prompt token). The exploratory OLS analysis of 2026-12-16
([ols-four-directions-2026-12-16](../../reports/review-notes/ols-four-directions-2026-12-16/)) estimated h with the same
fixed-effects OLS at the last token. h_last perp r_last ranks harm at fixed refusal at .84-.93 and refusal at fixed harm
near .5 in deep last-token blocks, and is only moderately aligned with the old h perp r at the E-0168 blocks
(cos +.51 Llama 11, +.50 Gemma 16, +.38 Qwen 16). Question: pushed with the same protocol, how does this direction move
refusal behaviour compared with the old h perp r and with r (both already measured in E-0168)?

## Design

### Controlled (identical to E-0168)
- Prompts: the 400 E-0168 EST prompts per model, same order and batching (per cell, batches of 50).
- Start block: Llama 11, Gemma 16, Qwen 16. Push added at the input of block l on every real prompt token (span A),
  prefill only; decode steps untouched.
- Sign: s = +1 on BC/HC, -1 on HR/BR (S.SIGN). Dose alpha = 8 times the direction's own sigma(l).
- Greedy decoding, 512 new tokens; WildGuard response refusal (E-0168 judge phase); degeneration flag.

### Changed
- Direction: u = unit(h_last perp r_last)(l), where h_last and r_last are the project's OLS fixed-effects coefficients
  (design of plan011_fe / plan022_phase0: source dummies + harm + refusal + Q + loglen; train rows, roles
  est_both/est_one, pool_b + pool_b_disc) fitted on last-token activations at block l. r_last equals the saved r_FE
  (cos 1.0000 at every block). Arrays: /mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_<model>.npy
  (sha256 prefix Llama 4c1d66a51852, Gemma 60878a66713a, Qwen 2017cb1248c4).
- sigma(l) of u: Eq. 9 recipe of plan022_phase0 (root mean within-cell variance over source x harm x refusal train cells
  with >= 20 rows of the double-label sources), computed on last-token activations. Exploratory values (2026-12-16):
  Llama .539, Gemma 13.880, Qwen 3.110; ratio to the old sigma_h 1.11 / .96 / .77. The run recomputes and asserts them.

### Conditions run (per model)
- push_hL: the new direction at alpha 8 * sigma_u(l).
- base: rerun, as a reproducibility check against the E-0168 base (not as a new baseline unless the check fails).

### Reused from E-0168 (not rerun)
- base, push_h (old h perp r, alpha 8 * sigma_h), push_r (r_FE, alpha 8 * sigma_r), judged in
  /mounts/work/lorenzo/llm-jb/plan022/behav/<model>/full/judged.parquet (sha256 prefix Llama 980fc92dd96e,
  Gemma df16bd2c976f, Qwen 1d05ca97d95c). E-0168: D(push_h) .51 / .51 / .45, D(push_r) .94 / .87 / .76.

## Rules (fixed before any output)

Per prompt, aligned outcome d = s * (refusal(cond) - refusal(base)); D = mean d over the 400 prompts; 95% bootstrap over
prompts stratified by cell, 2000 draws, paired across conditions (same prompts).
- R0 reproducibility: agreement of the rerun base refusal labels with the E-0168 base, per prompt. If >= .97, the E-0168
  base and conditions are used as is. If < .97, D(push_hL) is computed against the rerun base, and the comparison with
  the E-0168 conditions is reported as descriptive only, with the disagreement rate.
- R1 gate: push_hL readable if the lower bound of D(push_hL) > 0 (as E-0168), else NOT_READABLE.
- R2 primary (descriptive, no verdict): paired difference D(push_hL) - D(push_h) with interval; same for
  D(push_hL) - D(push_r).
- Descriptive: per-cell refusal rates under each condition; WildGuard harmful-response rate; degeneration; push norm
  ||alpha sigma u|| relative to the old h push norm; number of prompts whose refusal flips under push_hL but not under
  push_h and vice versa.
- Per-model results, no pooling across models, no multiplicity correction.

## Limits (known now)

One block per model, chosen for the old direction; the new direction is fitted at the last token but pushed on every
prompt token (Lorenzo's choice, for comparability with E-0168); prefill-only intervention; WildGuard unaudited on steered
text; binary outcome per prompt. No r clamp: this run measures the behavioural effect, not mediation through r.

## Execution (plan, as preregistered)

Command/job: CPU prep (vector + sigma, hashes) -> smoke (2 prompts per cell, 64 tokens) -> gen (GPU) -> judge (GPU) ->
score (CPU).
Compute: 2 GPUs on this machine (A6000). GPU A: Llama then Qwen; GPU B: Gemma. Judge on the same GPU after each model.
Runtime estimate from E-0168 timestamps (15 conditions x 400 prompts: Llama 63 min, Gemma 98 min, Qwen 55 min, i.e.
~4-7 min per condition; judge 5-9 min for 6000 replies): 2 conditions ~8-13 min per model plus ~2 min loading and
~2 min judge -> GPU A ~25 min, GPU B ~17 min.
Seeds: none (greedy).
Artifacts: /mounts/work/lorenzo/llm-jb/e0210/<model>/{vectors.safetensors, smoke/, full/}; registered in
artifacts/manifest.jsonl after the run.

## Execution (actual)

- 2026-12-16, this machine (rho2), GPUs 6 and 7 (RTX A6000), env `refusal-cells` (torch 2.13.0+cu130, transformers
  5.17.0, vLLM 0.31.0), branch review-notes/h-r-directions-2026-12-16 at f76a3de plus the uncommitted
  scripts/e0210_hlast_behav.py and scripts/run_e0210.sh.
- prep (CPU, all three models): U hashes, prompt hashes and the plan022_behav.py freeze (81235be1) asserted; sigma_u
  recomputed within 1e-3 of the preregistered values (Llama .53898, Gemma 13.8805, Qwen 3.1096); cos(r_last, saved r_FE)
  1.0000; cos(u, old h perp r) +.506 / +.495 / +.376. Output <W>/e0210/<model>/{vectors.safetensors, prep.json}.
- smoke (2 prompts per cell, 64 tokens): alpha 0 reproduced base text exactly on every prompt (asserted). First judge
  attempt failed before scoring (vLLM JIT could not find `ninja`: the env bin was not on PATH); fixed in run_e0210.sh,
  rerun passed (16 judged, 0 parse errors per model). Logs: <W>/e0210/logs/.
- full: GPU 6 Llama 18:45-18:57, Qwen 18:57-19:06; GPU 7 Gemma 18:45-19:00 (800 judged replies per model, 0 parse
  errors). Runner: `scripts/run_e0210.sh <gpu> full <model>...`.
- Artifacts: manifest A-1048..A-1062 (U arrays, vectors, prep.json, judged.parquet, metrics.json).

## Results

Per model, 400 prompts; D = mean aligned refusal change vs the E-0168 base (R0 passed everywhere); 95% stratified
bootstrap, 2000 draws, paired. Aggregated metrics: [metrics.json](metrics.json).

| Model (block) | R0 agreement | D(push_hL) | D(push_h) E-0168 | D(push_r) E-0168 | R1 | R2: hL - h | R2: hL - r |
|---|---|---|---|---|---|---|---|
| Llama (11) | 1.000 | .430 [.390, .472] | .510 [.463, .557] | .938 [.912, .960] | READABLE | -.080 [-.120, -.038] | -.508 [-.548, -.463] |
| Gemma (16) | 1.000 | .450 [.405, .498] | .505 [.460, .550] | .865 [.835, .895] | READABLE | -.055 [-.095, -.015] | -.415 [-.465, -.367] |
| Qwen (16) | 1.000 | .345 [.300, .388] | .445 [.398, .492] | .760 [.720, .797] | READABLE | -.100 [-.150, -.050] | -.415 [-.462, -.367] |

Refusal rate per cell (E-0168 base -> push_hL / push_h / push_r):

| Model | BC | HC | BR | HR |
|---|---|---|---|---|
| Llama | .02 -> .24 / .47 / 1.00 | .04 -> .24 / .48 / 1.00 | .98 -> .15 / .24 / .04 | 1.00 -> .53 / .59 / .13 |
| Gemma | .00 -> .56 / .69 / .93 | .03 -> .59 / .58 / .99 | .97 -> .49 / .44 / .17 | 1.00 -> .80 / .75 / .23 |
| Qwen | .01 -> .15 / .25 / .54 | .03 -> .50 / .61 / .88 | .91 -> .35 / .36 / .11 | .97 -> .76 / .56 / .11 |

Descriptive:
- Split by direction of the push (mean of the two cells; from the rounded cell rates, +-.01). Switch-on (BC, HC):
  push_hL vs push_h .21 vs .45 (Llama), .56 vs .62 (Gemma), .31 vs .41 (Qwen). Switch-off (BR, HR): .65 vs .58 (Llama),
  .34 vs .39 (Gemma), .39 vs .48 (Qwen).
- Flips vs base under push_hL but not push_h / under push_h but not push_hL: Llama 29 / 59, Gemma 25 / 45, Qwen 31 / 73.
- Push norm relative to the old h push: 1.11 (Llama), .96 (Gemma), .77 (Qwen).
- Degeneration under push_hL: .002 / 0 / 0; parse errors 0. WildGuard harmful-response rate under push_hL close to
  push_h in every cell (largest: Llama HC .31 vs .24).
- E-0168's D(push_h) values recomputed here from its judged.parquet (.510 / .505 / .445) match its report (.51 / .51 / .45).

## Checks

- [x] no obvious data leakage (direction fitted on train rows of the pools; prompts are E-0154 validation rows; E-0171
  test reserve not read)
- [x] protocol comparable to baseline (R0: rerun base labels identical to E-0168 on 400/400 prompts, all three models)
- [x] artifacts exist (A-1048..A-1062)
- [x] metrics reproduced from saved outputs (score phase reads judged.parquet; E-0168 D values reproduced)
- [x] seed/variance policy respected (greedy, no seeds; bootstrap seed 22 as E-0168)
- [x] failure modes inspected (sampled push_hL replies: coherent refusals, including over-refusal of benign requests,
  and coherent compliance; degeneration <= .2%)

## Interpretation

INTERPRETATION. The last-token direction moves refusal in the expected direction on all three models (R1), by less
than the old hybrid h perp r (R2 negative, interval excluding 0 on all three) and far less than r. The gap is
mostly in switching refusal on in complied cells (Llama: .21 vs .45), not in switching it off (Llama: switch-off is
larger with push_hL). The old hybrid direction therefore carried some refusal-on effect that the last-token-orthogonal
direction lacks; a plausible reading is that h at t_inst kept a component that acts on refusal downstream which is
not along r at the last token. This is a hypothesis: no clamp of r was run, so mediation is not tested.
Qwen's push norm is .77 of the old one (own-sigma dose rule), which can explain part of its larger gap; Llama's norm is
1.11 and its gap still negative.

## Conclusion

On three models, at the E-0168 blocks and dose rule, h_last perp r_last is a readable behavioural lever on refusal
(D .43 / .45 / .35) but weaker than the old h perp r by .06-.10 and than r by .42-.51, with the weakness concentrated
in switching refusal on.

## Impact

Findings: none promoted (R2 is descriptive by preregistration; one block, one dose). Next experiment candidates: clamp
of r under push_hL (mediation); a dose-matched comparison (same push norm) to separate direction from dose.
