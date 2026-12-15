# Experiment E-0181 — E-0177 C3 net of the direct geometric component, reviewer check

Status: complete (post hoc reanalysis of frozen E-0177 outputs; CPU; no new inference)
Date: 2026-12-08
Parent experiment: E-0177
Git commit: 8440bfa (dirty)
Dataset(s): E-0177 saved outputs (`/mounts/work/lorenzo/llm-jb/plan025/wp6/<model>/full/`: rproj_*.npz, judged.parquet, c2_proj.parquet)

## Why this experiment exists

Reviewer 2, weakness 1: h perp r is orthogonal to r only at the injection block l. The pushed vector stays in the residual
stream and r(k) changes with k, so the r readout at k > l contains the direct term v . r(k) even if the model does not
react. E-0177 C3 did not subtract it (E-0179, the reverse direction, did). Request: cos(h perp r(l), r(k)) for k > l and
C3 net of the direct term.

## Design

- Net aligned shift = measured aligned shift (sigma_r(k) units) − A_H · sigma_h(l) · <u, r(k)> / sigma_r(k), for u = h perp r(l)
  and each of the three equal-norm random directions; the push is cast to bf16 as applied (fp32 differs by < 1e-4 sigma_r).
- The term is exact: the residual stream is additive, so the injected vector is carried unchanged to every later block input.
- C3_net = net h shift − max net random shift at the last block input, last prompt token. Same 2000 bootstrap draws as
  E-0177 (rng 2027, C2 draws consumed first); the raw C3 reproduces E-0177 exactly (asserted). Holm recomputed with the
  E-0177 p of C2, C4, C5.
- Not preregistered; descriptive robustness check of a confirmed contrast.

## Execution

Command: `LLMJB_MODEL=<model> PYTHONPATH=src:scripts /mounts/work/lorenzo/conda/envs/llm-jb/bin/python scripts/e0181_c3_net.py`
Compute: CPU, seconds per model.

## Results

| model | l | cos(h perp r(l), r(k)), k > l | direct term at last block (sigma_r) | C3 raw (E-0177) | C3 net | net − raw | verdict (Holm) |
|---|---|---|---|---|---|---|---|
| llama3_8b_instruct | 11 | -0.042 to +0.017 | -0.020 | 1.41 [1.33, 1.49] | 1.42 [1.34, 1.50] | +0.013 | CONFIRMED |
| gemma2_9b_it | 16 | -0.026 to +0.012 | +0.008 | 1.80 [1.68, 1.91] | 1.81 [1.68, 1.92] | +0.012 | CONFIRMED |
| qwen25_7b_instruct_nosys | 16 | +0.008 to +0.041 | +0.024 | 2.03 [1.92, 2.14] | 1.99 [1.88, 2.10] | -0.038 | CONFIRMED |

FACT: the direct geometric term is at most 0.024 sigma_r at the last block (|cos| <= .042 at any k > l), the same order as for
the random directions. C3 net of it changes by −0.04 to +0.01 sigma_r and stays CONFIRMED on all three models (p_holm .002).
Per-block values: `metrics_<model>.json` → per_block_aligned_mean.

INTERPRETATION: the downstream r shift after pushing h perp r is not a geometric carry-over of the injected vector; it
is produced by the later blocks. The paper should state the subtraction for C3 as it does for the reverse figure and report
the cosines (appendix).
