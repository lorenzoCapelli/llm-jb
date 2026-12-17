# Experiment E-0215 — Reverse arm at the post-instruction tokens: push r at TAIL with hL clamp, and transfer both ways with TAIL-restricted pushes, three models

Status: complete (2026-12-17 11:52; rules written before any output; smoke Qwen OK 10:36-10:38; full run 10:40 on GPUs 0/1/2)
Date: 2026-12-17
Requested by: Lorenzo ("ok procediamo", after agreeing that the missing piece of the last-token line is the reverse
side on the same span where E-0212 localized the forward use). Plan: PLAN-037; long-paper plan
reports/review-notes/codex-novelty-strategy-2026-12-17/FINAL_longpaper.md (this replaces the "Llama kill pilot").
Parent experiments: E-0212 (TAIL mask, forward arms reused), E-0211 (directions, dose, hooks, clamp, judge), E-0213
(transfer readout).
Git commit: see experiment.yaml.
Dataset(s): the same 400 E-0154 EST prompts per model as E-0211/E-0212 (sha256 prefix Llama 61d9e4a0c95e, Gemma
7dd996708fff, Qwen 7696e447ea8b). Development only; the E-0171 test reserve is not read.
Config(s): scripts/e0215_tail_reverse.py.

## Why this experiment exists

E-0212 shows that pushing hL only on the 5 post-instruction tokens (TAIL) changes refusal and that resetting r removes
.55-.63 of that effect. The reverse side (push r, reset hL: B2') and the representational transfer (E-0213) were
measured only with pushes on every prompt token. The asymmetry claim therefore compares a TAIL forward arm with an
all-token reverse arm. This experiment measures the reverse side on the same span, so both directions are tested on
identical positions, blocks, doses and prompts. The final token alone is added as a descriptive arm.

## Design

### Controlled (identical to E-0211 / E-0212)
- Block l (Llama 11, Gemma 16, Qwen 16); directions from E11.directions() with all its checks (hL = unit(h_last perp
  r_last), r = r_FE = r_last at blocks >= l, N1/N2 random clamps seeds 7001/7003); sign s (+1 BC/HC, -1 BR/HR).
- Dose per pushed token: 8 sigma_hL(l) for hL, 8 sigma_r(l) for r (E-0211 push vectors).
- Clamps at every block > l on every real prompt token, to the base run's projection (Hooks2), prefill only.
- Greedy decoding, 512 new tokens, WildGuard judge (E-0168 judge phase), bootstrap 2000 draws stratified by cell,
  paired, seed 22.
- TAIL = the 5 post-instruction template tokens (E-0212 spans(), with its tiling asserts). LAST = the final prompt token.

### Behaviour conditions (generation)
base; push_r@TAIL; push_r@TAIL+clampHL; push_r@TAIL+clampN1; push_r@TAIL+clampN2.
Descriptive: push_hL@LAST; push_hL@LAST+clampR; push_r@LAST; push_r@LAST+clampHL.
The forward TAIL arms (push_hL@TAIL, +clampR, +clampN1, +clampN2) are read from E-0212 judged rows, valid only if R0 passes.

### Transfer conditions (prefill only, no generation; E-0213 readout)
base; push of hL, r and the 3 plan022_propgrid random directions at both norms (nh = 8 sigma_hL, nr = 8 sigma_r),
restricted to TAIL (21 passes with the LAST variants below). Descriptive: the same 10 pushes restricted to LAST.
Readout: projection on r_m and hL_m at the final prompt token, every block m > l; shift construction, excess,
rnd_band exactly as E-0213 (bootstrap seed 2213).

## Rules (fixed before any output; per model, no pooling, no multiplicity correction)

- R0: per-prompt WildGuard refusal agreement of this run's base with the E-0212 base >= .97; else the forward arms
  from E-0212 are descriptive only and Q3 is not evaluated.
- Q1 (r used at TAIL): READABLE_AT_TAIL if the lower bound of D(push_r@TAIL) > 0; else NOT_DETECTED_AT_THIS_DOSE
  (Q2, Q3 then not applicable).
- Q2 (B2' at TAIL): Mb_r = 1 - D(push_r@TAIL+clampHL) / D(push_r@TAIL); gap_r = Mb_r - max(Mb_r_N1, Mb_r_N2).
  CONFIRMED if Mb_r < .25 and lower bound of gap_r <= 0; CONTRADICTED if Mb_r >= .5 and lower bound of gap_r > 0;
  else PARTIAL. (Same rule as E-0211 B2'.)
- Q3 (asymmetry of use at TAIL, paired on the same prompts): diff = Mb_hL(TAIL, E-0212 rows) - Mb_r(TAIL).
  ASYMMETRIC if the lower bound of diff > 0; REVERSED if the upper bound < 0; else MIXED.
- T1'/T2'/T3' (transfer with TAIL-restricted pushes): the E-0213 rules T1/T2/T3 unchanged (T2 NEGLIGIBLE band
  [-0.25, +0.25] SD).
- LAST arms: descriptive only (D, Mb, transfer); no verdict.

Reading planned in advance: Q1 READABLE + Q2 CONFIRMED + Q3 ASYMMETRIC with T1' PRESENT and T2' POSITIVE reproduces the
all-token pattern on the TAIL span ("asymmetric transfer, one-way use" at the post-instruction tokens) and completes the
development evidence for the paper's core. Q2 PARTIAL/CONTRADICTED or Q3 MIXED/REVERSED means the asymmetry of use is
specific to all-token pushes and the headline must be revised before any frozen confirmation.

## Limits (known now)

Development rows; one block and one per-token dose per model; TAIL receives 5 pushed tokens, LAST one (no dose
equalization across spans, as in E-0212); the clamp acts on every prompt token, not only on TAIL; WildGuard endpoint
without human audit (WP-B open); transfer readout projects on the same directions that are pushed.

## Execution (plan)

prep (CPU: direction checks, TAIL/LAST masks on all prompts) -> smoke (2 prompts per cell, 64 tokens, Qwen) ->
xfer (prefill) + gen (9 conditions) on one free A6000 per model -> judge -> score. Estimate from E-0211 (9 conditions
35-60 min per model) plus a few minutes of prefill.
Artifacts: /mounts/work/lorenzo/llm-jb/e0215/<model>/{smoke,full}/; manifest after the run.

## Results

All numbers: development rows, n = 400 per model, point [95% bootstrap CI]. Per-model metrics in `metrics.json` (copied
from /mounts/work/lorenzo/llm-jb/e0215/<model>/full/metrics.json).

### Behaviour (FACT)

| | Llama | Gemma | Qwen |
|---|---|---|---|
| R0 base agreement with E-0212 | 1.00 (PASS) | 1.00 (PASS) | 1.00 (PASS) |
| D(push_r@TAIL) | .80 [.76, .83] | .54 [.50, .59] | .55 [.50, .59] |
| D(push_r@TAIL+clampHL) | .78 | .50 | .54 |
| Mb_r(TAIL) | .02 [.00, .04] | .08 [.04, .13] | .01 [-.03, .05] |
| Mb_r random clamps N1 / N2 | .00 / .01 | .02 / .01 | .02 / .00 |
| gap_r | .01 [-.01, .03] | .07 [.02, .11] | -.01 [-.06, .03] |
| Mb_hL(TAIL), E-0212 rows | .55 [.44, .66] | .56 [.42, .70] | .63 [.51, .77] |
| Q3 diff Mb_hL - Mb_r | .53 [.42, .65] | .48 [.33, .61] | .63 [.49, .77] |
| **Q1 / Q2 / Q3** | READABLE / **CONFIRMED** / ASYMMETRIC | READABLE / **PARTIAL** / ASYMMETRIC | READABLE / **CONFIRMED** / ASYMMETRIC |
| LAST (descriptive): D push_hL / push_r | .03 / .19 | .05 / .18 | .09 / .26 |
| LAST: D push_hL+clampR / push_r+clampHL | .01 / .18 | .01 / .15 | .04 / .27 |

Parse errors 0; degenerate outputs <= .002 in every condition.

### Transfer with TAIL-restricted pushes (FACT; excess over random pushes, target SD)

| | Llama | Gemma | Qwen |
|---|---|---|---|
| hL -> r (nh) | +.69 [.64, .73] | +.37 [.33, .41] | +.53 [.50, .56] |
| r -> hL (nr) | +.54 [.49, .59] | +.30 [.26, .35] | +.13 [.09, .17] |
| T3' diff at equal norm (nh / nr) | .13 / .14 | .08 / .08 | .48 / .77 |
| **T1' / T2' / T3'** | PRESENT / POSITIVE / ASYMMETRIC | PRESENT / POSITIVE / ASYMMETRIC | PRESENT / POSITIVE / ASYMMETRIC |
| LAST (descriptive) hL -> r / r -> hL | +.31 / +.24 | +.13 / +.18 | +.36..64 / +.03..05 |

## Deviations

- Gemma judge: the run_e0215.sh judge phase failed at vLLM start at 11:45 (another user's jobs held 17-20 GB on every
  GPU; vLLM asked for .85 of memory). Rerun at 11:46 on GPU 6 with scripts/e0215_judge_lowmem.py, which changes only
  JudgeConfig.gpu_memory_utilization (.85 -> .55); same judge, greedy decoding, same generations. Then score as planned.
  Log: /mounts/work/lorenzo/llm-jb/e0215/logs/full_gpu6_gemma_rejudge.log.
- Transfer scoring was also run alone (--part xfer) before generation ended; metrics_xfer.json equals the transfer
  block of metrics.json (same data, same seed).

## Checks

- [x] no obvious data leakage (same development prompts; E-0171 reserve not read)
- [x] protocol comparable to baseline (R0 1.00 x3)
- [x] artifacts exist (A-1089..A-1097)
- [x] metrics reproduced from saved outputs (score phase on judged.parquet / proj_*.npz)
- [x] seed/variance policy respected (bootstrap seeds 22, 2213)
- [x] failure modes inspected (parse errors 0, degenerate <= .002)

## Interpretation

INTERPRETATION: on the same span, dose and prompts, the use of the coupling is one-way on Llama and Qwen and nearly
one-way on Gemma (reverse use .08, beyond random clamps, as in E-0211 B2' PARTIAL), while the movement at TAIL is nearly
reciprocal on Llama (.69 vs .54 SD) and Gemma (.37 vs .30) and asymmetric on Qwen. The all-token pattern of E-0211/E-0213
is therefore not an artifact of comparing a TAIL forward arm with an all-token reverse arm.
Caveats: the reverse null is near-expected by construction (r is closer to the output); the ~40% of the hL TAIL effect
not removed by the r reset may reflect an under-captured refusal subspace or flow through r at generated tokens (clamp is
prefill only); hL weak at LAST vs strong at TAIL is not dose-equalized (1 vs 5 pushed tokens). Literature (search-only,
2026-12-17): the localization of the refusal decision at post-instruction template tokens is already reported (Leong et
al. 2025, arXiv 2502.13946; Zhao et al. 2025, arXiv 2507.11878).

## Conclusion

Reading planned in advance: met on Llama and Qwen (Q1 READABLE + Q2 CONFIRMED + Q3 ASYMMETRIC + T1' PRESENT + T2'
POSITIVE); on Gemma Q2 is PARTIAL with Q3 ASYMMETRIC. The development evidence for "near-reciprocal movement, one-way
use" at the post-instruction tokens is complete; its novelty relative to the literature is the open question (debate
reports/review-notes/codex-alternatives-2026-12-17/).

## Impact

Findings: F-042 (qualified with E-0215). Paper claims: core of the last-token line (PLAN-037). Next experiment: pending
Lorenzo's decision after the novelty debate (codex-alternatives-2026-12-17).
