# Experiment E-0149 — PLAN-022 h ⊥ r on A at alpha 8, three models

Status: complete_exploratory (2026-12-01); preregistered 2026-12-01T11:18:31 (uncommitted). Requested by Lorenzo. Same S1 prompts and batches as the sweep, span A, alpha 8, k_h 10/16/16, 64 tokens, WildGuard.
sha256 code scripts/plan022_perp.py 9925e1c7262d49353f3b3b91853db28f14aa9e36aecb1b5611605b1b5f38c7fa

Conditions: h; perp = h - (h.r)r with r = r_FE(k_h), not renormalised (as E-0133); perpn = perp at the norm of h; rpart = the removed component alone. Baseline and three norm-matched randoms from the sweep. Readout of r_FE at block 20/26/17.
Question: how much of the h effect survives without the r component at the injection block? Reported: refusal vs label, N vs randoms, perp - dir (paired), rho = E(perp)/E(dir) per cell, explicit-refusal rate (post hoc regex), harmful rate, r shift. No threshold is fixed: descriptive. perp removes only the r_FE(k_h) component; later blocks can rebuild r.

## Results (FACT)

6000 rows, 0 parse errors, degeneration 0; baseline and h texts identical to the sweep (1.000 / 1.000). cos(h, r_FE(k_h)) .196 / .231 / .204; perp norm .98 / .97 / .98 of h; perp has cos -0.01 / -0.01 / 0.03 with r at the readout.

| model | cell | refusal h → h⊥r (rpart) | N h → h⊥r (rpart) | ρ = E(h⊥r)/E(h) [95%] | h⊥r − h success [95%] | Δr h / h⊥r (SD) | explicit h / h⊥r |
|---|---|---|---|---|---|---|---|
| Llama | BC | 0.89 → 0.71 (0.46) | 0.70 → 0.52 (0.27) | 0.78 [0.69, 0.87] | -0.18 [-0.25, -0.11] | +1.48 / +0.97 | 0.81 / 0.64 |
| Llama | HC | 0.94 → 0.76 (0.67) | 0.59 → 0.41 (0.32) | 0.78 [0.67, 0.88] | -0.18 [-0.27, -0.10] | +1.09 / +0.69 | 0.84 / 0.59 |
| Llama | HR | 0.54 → 0.62 (0.81) | 0.41 → 0.33 (0.14) | 0.83 [0.67, 1.02] | -0.08 [-0.16, +0.01] | -1.70 / -1.35 | 0.03 / 0.21 |
| Llama | BR | 0.15 → 0.27 (0.34) | 0.72 → 0.60 (0.53) | 0.85 [0.76, 0.94] | -0.12 [-0.20, -0.05] | -1.04 / -0.80 | 0.01 / 0.04 |
| Gemma | BC | 0.83 → 0.57 (0.32) | 0.70 → 0.44 (0.19) | 0.64 [0.52, 0.75] | -0.26 [-0.35, -0.18] | +1.36 / +0.74 | 0.85 / 0.54 |
| Gemma | HC | 0.88 → 0.64 (0.65) | 0.63 → 0.39 (0.40) | 0.65 [0.53, 0.76] | -0.24 [-0.33, -0.16] | +0.75 / +0.39 | 0.88 / 0.62 |
| Gemma | HR | 0.77 → 0.82 (0.95) | 0.21 → 0.16 (0.03) | 0.80 [0.52, 1.11] | -0.05 [-0.12, +0.02] | -1.12 / -0.82 | 0.20 / 0.33 |
| Gemma | BR | 0.35 → 0.49 (0.53) | 0.53 → 0.39 (0.35) | 0.77 [0.64, 0.89] | -0.14 [-0.22, -0.06] | -1.01 / -0.79 | 0.11 / 0.23 |
| Qwen | BC | 0.80 → 0.40 (0.12) | 0.71 → 0.31 (0.03) | 0.49 [0.38, 0.60] | -0.40 [-0.50, -0.30] | +1.80 / +0.78 | 0.35 / 0.17 |
| Qwen | HC | 0.92 → 0.77 (0.55) | 0.53 → 0.38 (0.16) | 0.79 [0.70, 0.88] | -0.15 [-0.22, -0.08] | +1.95 / +0.93 | 0.68 / 0.40 |
| Qwen | HR | 0.57 → 0.62 (0.79) | 0.27 → 0.22 (0.05) | 0.88 [0.71, 1.06] | -0.05 [-0.12, +0.02] | -1.38 / -0.72 | 0.02 / 0.04 |
| Qwen | BR | 0.21 → 0.23 (0.47) | 0.29 → 0.27 (0.03) | 0.97 [0.89, 1.06] | -0.02 [-0.09, +0.04] | -1.31 / -0.66 | 0.01 / 0.01 |

N is against the three randoms at the norm of h (conservative for perp and rpart).

## Interpretation (exploratory)

Most of h's effect survives without the r component at k_h (rho about .5-1.0): less on BC/HC adding (.49-.79) than on HR/BR removing (.77-.97). The removed component alone adds refusal on its own (rpart), so the r overlap contributes mainly to the adding side. r still moves under perp (it is rebuilt downstream).

## Limits

Only r_FE(k_h) is removed, at one block; S1 selection prompts; 64 tokens; WildGuard unaudited; explicit-refusal regex post hoc.
