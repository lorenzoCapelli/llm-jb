# Experiment E-0211 — Mediation with the last-token directions: push h_last perp r_last with r clamp, push r with h_last perp r_last clamp, three models

Status: COMPLETE (2026-12-16). Rules below were written before any E-0211 output; launched on Lorenzo's request (GPUs free).
Date: 2026-12-16
Requested by: Lorenzo ("Io farei il push di h con il clamp di r e viceversa ma con le nuove direzioni"; run if GPUs are free).
Parent experiments: E-0168 (mediation design B1/B2, rules, prompts, hooks, judge), E-0210 (the new direction, dose, push).
Git commit: see experiment.yaml (branch review-notes/h-r-directions-2026-12-16).
Dataset(s): E-0154 EST validation set, the same 400 prompts per model as E-0168 / E-0210
(/mounts/work/lorenzo/llm-jb/plan022/confirm/<model>/prompts.parquet; sha256 prefix Llama 61d9e4a0c95e,
Gemma 7dd996708fff, Qwen 7696e447ea8b). Development only; the E-0171 test reserve is not read.
Config(s): scripts/e0211_hlast_mediation.py (E-0168 hooks and decoding via plan022_* modules, unchanged).

## Why this experiment exists

E-0168 confirmed on all three models that the old hybrid h perp r (h at t_inst, orthogonalized against r at the last
token) acts on refusal through r (B1: Mb_h .56 / .57 / .66) and that r does not act through h (B2: Mb_r ~0). E-0210
showed that h_last perp r_last (both fitted at the last token) still moves refusal (D .43 / .45 / .35), less than the old
direction, mostly in switching refusal on. Question: with the new directions, does the push of h_last perp r_last still
pass through r, and does the push of r still not pass through h_last perp r_last?

## Design

### Controlled (identical to E-0168 / E-0210)
- Prompts, order, batching (per cell, batches of 50); greedy decoding, 512 new tokens; WildGuard response refusal;
  degeneration flag; sign s = +1 on BC/HC, -1 on HR/BR; alpha = 8.
- Push at the input of block l (Llama 11, Gemma 16, Qwen 16), every real prompt token (span A), prefill only.
- Clamp as E-0168: at the input of every block k > l, on every real prompt token, prefill only, the projection on the
  clamped unit direction u_k is reset to its value in the base pass of the same prompt. Random-direction clamps N1, N2
  (seeds 7001, 7003, one vector shared by all blocks) as E-0168.

### Directions
- hL_k = unit(h_last perp r_last) at block k, from /mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_<model>.npy
  (sha256 prefix Llama 4c1d66a51852, Gemma 60878a66713a, Qwen 2017cb1248c4); push at block l with alpha * sigma_u(l)
  as E-0210 (sigma .539 / 13.880 / 3.110, vectors from <W>/e0210/<model>/vectors.safetensors).
- r_k = r_FE at block k (saved, plan022/phase0), equal to r_last (cos 1.0000, checked at every clamped block, >.9999);
  push with alpha * sigma_r(l) as E-0168.

### Conditions (all run, per model)
base; push_hL; push_hL+clampR; push_hL+clampN1; push_hL+clampN2; push_r; push_r+clampHL; push_r+clampN1;
push_r+clampN2.

## Rules (fixed before any output; B1/B2 of E-0168 with the new directions)

Per prompt d = s * (refusal(cond) - refusal(base)); D = mean over the 400 prompts; 95% bootstrap over prompts stratified
by cell, 2000 draws (seed 22), paired across conditions. Mb_src = 1 - D(push_src+clampX) / D(push_src);
gap_src = Mb_src(clampX) - max(Mb_src(clampN1), Mb_src(clampN2)).
- R0 reproducibility (descriptive gate for comparisons): per-prompt agreement of base and push_hL with E-0210, and of
  base, push_r, push_r+clampN1, push_r+clampN2 with E-0168. If all >= .97 the run is declared reproducible; otherwise the
  comparisons with E-0168 / E-0210 are descriptive only, with the disagreement rates. Verdicts use this run's own base.
- B1' (hL through r): NOT_READABLE if the lower bound of D(push_hL) <= 0; CONFIRMED if Mb_hL >= .5 and the lower bound
  of gap_hL > 0; NOT_CONFIRMED if Mb_hL < .25; else PARTIAL.
- B2' (r not through hL): NOT_READABLE if the lower bound of D(push_r) <= 0; CONFIRMED if Mb_r < .25 and the lower bound
  of gap_r <= 0; CONTRADICTED if Mb_r >= .5 and the lower bound of gap_r > 0; else PARTIAL.
- Descriptive: Mb and gap compared with E-0168's Mb_h / Mb_r; per-cell refusal per condition; switch-on (BC, HC) vs
  switch-off (BR, HR) split of D and Mb; harmful-response rate; degeneration.
- Per model, no pooling, no multiplicity correction.

## Limits (known now)

One block and one dose per model (E-0168 / E-0210 choices); prefill-only push and clamp; WildGuard unaudited on steered
text; binary outcome. The clamp fixes a one-dimensional projection: mediation through other directions correlated with
r is not excluded (same limit as E-0168). hL and r are orthogonal only at the push block within each pair
(hL_k perp r_k at every k by construction).

## Execution (plan, as preregistered)

prep check (CPU: hashes, per-block cos(r_last, r_FE), hL unit and perp r) -> smoke (2 prompts per cell, 64 tokens) ->
gen -> judge -> score. One GPU per model (free A6000s 5, 6, 7). Estimate from E-0168 (~4-7 min per condition):
9 conditions ~40-65 min per model plus judge ~5 min.
Artifacts: /mounts/work/lorenzo/llm-jb/e0211/<model>/{smoke,full}/; registered in artifacts/manifest.jsonl after the run.

## Execution (actual)

- 2026-12-16, rho2, GPUs 5 / 6 / 7 (RTX A6000, one model each), env `refusal-cells` (torch 2.13.0+cu130, transformers
  5.17.0, vLLM 0.31.0); branch review-notes/h-r-directions-2026-12-16, scripts/e0211_hlast_mediation.py and
  scripts/run_e0211.sh (uncommitted at run time).
- prep (CPU): min cos(r_last, r_FE) over clamped blocks .9999999 on all models; hL perp r at the push block (|cos| < 1e-7);
  push norms hL 4.312 / 111.04 / 24.88 (= E-0210), r 4.219 / 115.46 / 40.64 (= E-0168).
- smoke (2 prompts per cell, 64 tokens): 72 judged per model, 0 parse errors. Smoke R0 below .97 on steered conditions
  only (64-token replies compared with 512-token labels); bases 1.0.
- full: Llama 19:59-20:37, Qwen 19:59-20:36, Gemma 19:59-21:02; 3600 judged replies per model, 0 parse errors.
- Artifacts: manifest A-1063..A-1071 (prep.json, judged.parquet, metrics.json per model).

## Results

Per model, 400 prompts; D against this run's base; 95% stratified bootstrap, 2000 draws, paired.
Aggregated metrics: [metrics.json](metrics.json).

R0: base, push_r, push_r+clampN1, push_r+clampN2 agree with E-0168 on 400/400 prompts and base with E-0210 on 400/400
(all models); push_hL agrees with E-0210 on 399/400 (Llama, Gemma) and 400/400 (Qwen). R0 PASS.

| Model (block) | D(push_hL) | D(push_hL+clampR) | Mb_hL | Mb_hL N1 / N2 | gap_hL | B1' | E-0168 Mb_h |
|---|---|---|---|---|---|---|---|
| Llama (11) | .43 [.39, .47] | .12 [.09, .16] | .71 [.63, .78] | .03 / .01 | .68 [.60, .76] | CONFIRMED | .56 [.49, .64] |
| Gemma (16) | .45 [.40, .49] | .20 [.16, .23] | .56 [.49, .64] | .00 / -.01 | .56 [.49, .64] | CONFIRMED | .57 [.50, .64] |
| Qwen (16) | .34 [.30, .39] | .07 [.04, .10] | .78 [.70, .87] | -.01 / .03 | .75 [.66, .85] | CONFIRMED | .66 [.58, .74] |

| Model | D(push_r) | D(push_r+clampHL) | Mb_r | Mb_r N1 / N2 | gap_r | B2' | E-0168 Mb_r |
|---|---|---|---|---|---|---|---|
| Llama | .94 [.91, .96] | .95 [.93, .97] | -.01 [-.03, .00] | .00 / .00 | -.01 [-.03, .01] | CONFIRMED | -.01 |
| Gemma | .86 [.83, .90] | .84 [.81, .88] | .03 [.01, .05] | -.01 / -.01 | .03 [.01, .05] | PARTIAL | .01 |
| Qwen | .76 [.72, .80] | .77 [.73, .81] | -.01 [-.04, .02] | -.03 / .00 | -.01 [-.04, .02] | CONFIRMED | .00 |

Descriptive, switch-on (BC, HC) vs switch-off (BR, HR):

| Model | D(push_hL) on / off | Mb_hL on | Mb_hL off | Mb_r on / off |
|---|---|---|---|---|
| Llama | .21 / .65 | .45 [.24, .64] | .79 [.72, .86] | .00 / -.02 |
| Gemma | .56 / .34 | .56 [.47, .65] | .57 [.43, .70] | .02 / .03 |
| Qwen | .30 / .39 | .72 [.59, .85] | .83 [.72, .95] | -.01 / -.01 |

Degeneration <= .005 in every condition; parse errors 0.

## Checks

- [x] no obvious data leakage (directions fitted on pool train rows; E-0154 validation prompts; E-0171 reserve not read)
- [x] protocol comparable to baseline (R0 PASS; push norms equal to E-0168 / E-0210)
- [x] artifacts exist (A-1063..A-1071)
- [x] metrics reproduced from saved outputs (score phase reads judged.parquet)
- [x] seed/variance policy respected (greedy; random clamp seeds 7001 / 7003; bootstrap seed 22)
- [x] failure modes inspected (degeneration <= .5%; R0 shows the one-prompt push_hL disagreement on Llama and Gemma,
  consistent with a near-tie in decoding)

## Interpretation

FACT: on all three models, resetting the r projection at the blocks after the push removes .56-.78 of the refusal
effect of the last-token direction hL, against <= .03 for random-direction resets (B1' CONFIRMED); resetting hL removes
none of the effect of the r push on Llama and Qwen and .03 on Gemma (B2' CONFIRMED / PARTIAL / CONFIRMED).
INTERPRETATION: the asymmetric coupling found in E-0168 with the hybrid h perp r (h at t_inst) holds for a harm
direction fitted at the same position as r and orthogonal to it by construction; the share through r is equal (Gemma)
or larger (Llama, Qwen). On Llama the small switch-on effect of hL passes less through r (.45, wide interval) than the
switch-off effect (.79). The push covers every prompt token, so this does not show where along the prompt the
last-token harm signal is used. Gemma's B2' PARTIAL is a small effect (.03) whose interval sits just above zero.

## Counterevidence / anomalies

Gemma B2' PARTIAL (rule: gap lower bound must be <= 0; observed .01). Llama push_hL vs E-0210 differs on 1/400 prompts.

## Conclusion

support (B1', B2' on Llama and Qwen); partial on Gemma B2'.

## Impact

Findings: F-042 (CANDIDATE FACT), with E-0210. Next experiment: position-restricted push of hL (post-instruction tokens
only vs instruction tokens only, with r clamp) before any frozen confirmation on the E-0171 reserve.
