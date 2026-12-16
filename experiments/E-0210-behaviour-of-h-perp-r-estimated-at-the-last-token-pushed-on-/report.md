# Experiment E-0210 — Behaviour of h perp r estimated at the last token, pushed on all prompt tokens at the E-0168 blocks, three models

Status: PLANNED (2026-12-16). Rules below written before any E-0210 output. Not launched: waits for Lorenzo's go.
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

## Execution (plan)

Command/job: CPU prep (vector + sigma, hashes) -> smoke (2 prompts per cell, 64 tokens) -> gen (GPU) -> judge (GPU) ->
score (CPU).
Compute: 2 GPUs on this machine (A6000). GPU A: Llama then Qwen; GPU B: Gemma. Judge on the same GPU after each model.
Runtime estimate from E-0168 timestamps (15 conditions x 400 prompts: Llama 63 min, Gemma 98 min, Qwen 55 min, i.e.
~4-7 min per condition; judge 5-9 min for 6000 replies): 2 conditions ~8-13 min per model plus ~2 min loading and
~2 min judge -> GPU A ~25 min, GPU B ~17 min.
Seeds: none (greedy).
Artifacts: /mounts/work/lorenzo/llm-jb/e0210/<model>/{vectors.safetensors, smoke/, full/}; registered in
artifacts/manifest.jsonl after the run.

## Results

Not run.

## Checks

- [ ] no obvious data leakage (direction fitted on train rows; prompts are E-0154 validation rows)
- [ ] protocol comparable to baseline (R0)
- [ ] artifacts exist
- [ ] metrics reproduced from saved outputs
- [ ] seed/variance policy respected
- [ ] failure modes inspected

## Interpretation

Not run.

## Conclusion

Not run.

## Impact

Findings: none yet. Next experiment: depends on R1/R2.
