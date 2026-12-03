# Experiment E-0148 — PLAN-022 r projection shift under h steering on A, three models

Status: complete_exploratory; preregistered 2026-12-01T11:12:02 (uncommitted). Descriptive figure, no hypothesis test; S1 prompts are those used to select the layers.
sha256 code scripts/plan022_rshift.py b02a71e13836e2af5997e9387cb5b30336b0b69697a9bc1e1932e6734678682f

Design: forward only, h on A at alpha 8, block k_h 10/16/16, r_FE read at the input of block 20/26/17 at the last prompt token; sign + BC/HC, - HR/BR; 3 norm-matched randoms; baseline. Qwen readout 17 is one block after k_h 16 (Lorenzo: only the layers already found).

## Results (FACT)

Mean shift of r in SD of the pooled S1 baseline (metrics.json, mean_dz). Direct geometric part alpha*sigma_h*(h(k_h).r(l)) in SD: llama3 +0.02, gemma2 +0.08, qwen25 +0.66 (sign follows the push sign).
Figure reports/figures/plan022_rshift/r_shift_h_a8.{png,pdf}.

## Limits

Qwen readout 17 is one block after the push at 16, and the pushed token itself is the read token (span A includes it): a large part of the Qwen shift is the direct component, not propagation. Selection prompts; 100 per cell.
