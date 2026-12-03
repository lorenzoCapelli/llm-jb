# Experiment E-0118 — random-direction control of the all-val α 16 h steering

Status: complete_exploratory (2026-11-25)
Question: how much of the r shift and refusal change of `opposite_grid_a16_allval` is non-specific to h
Parent: E-0098, E-0099 (same random unit vectors); reference run `.local/plan014/<model>/pool_steer` (h)
Design: all assigned-cell val rows of the source-label pool (Llama 4,575; Gemma 4,805). Each of the 3 norm-matched random
unit vectors (`rnd` in `.local/plan013_512/<model>/h/vectors.safetensors`) replaces h: sign +1 on BC/HC, −1 on BR/HR,
16 σ_h, U*, injection block (Llama 10, Gemma 16), prefill only; r at readout (20 / 26), last template position; greedy
512 tokens; WildGuard. Descriptive control, no preregistered hypothesis (requested by Lorenzo). GPUs 2 and 5 only.

## Checks
Baseline r identical across the four runs and equal to stored pool activations (corr ≥ .99999, max rel err .032, as
the h run). Judge: 0 parse errors; degenerate rows 8/2/0 (Llama), 1/3/2 (Gemma), excluded from rates. h refusal
reproduces opposite_grid_a16_allval (97/99/36/69; 93/97/32/65).

## Results (FACT)
Mean shift of standardised r (z over the pool's val rows) and WildGuard refusal at α 16; randoms rnd1/rnd2/rnd3.

| cell | n | Δz h | Δz random | refusal h | refusal random |
|---|---|---|---|---|---|
| Llama BC + | 1736 | +1.97 | −.04 / +.23 / +.18 | .97 | .06 / .12 / .08 |
| Llama HC + | 769 | +1.45 | −.17 / +.24 / +.19 | .99 | .18 / .45 / .34 |
| Llama BR − | 709 | −.82 | −.10 / −.21 / −.13 | .36 | .75 / .82 / .87 |
| Llama HR − | 1361 | −1.29 | −.33 / −.34 / −.27 | .69 | .91 / .94 / .96 |
| Gemma BC + | 1557 | +1.83 | +.17 / +.03 / .00 | .93 | .09 / .05 / .03 |
| Gemma HC + | 738 | +.94 | +.12 / −.05 / .00 | .97 | .18 / .08 / .11 |
| Gemma BR − | 1113 | −.80 | +.08 / +.09 / +.05 | .32 | .88 / .87 / .89 |
| Gemma HR − | 1397 | −1.03 | −.02 / +.04 / −.01 | .65 | .98 / .99 / .98 |

Baseline refusal is the cell label (BC/HC 0, BR/HR 1); the unsteered baseline was not regenerated on all val.

## Interpretation (exploratory)
- The h effect on r and behaviour is far larger than any norm-matched random in every cell and both models; the all-val
  sample reproduces the 100-prompt S1 pattern (opposite_grid_a16_random).
- Non-specific part at α 16: Llama randoms move r by up to ~¼ of h on HR and induce .18–.45 refusal on HC (.06–.12 on
  BC); Llama BR/HR randoms unlock .04–.25. Gemma randoms are close to null on r and on BR/HR, .08–.18 refusal on HC.
- On the S1 sample Llama BR/HR randoms lowered r with both signs (toward the centre); here only the − sign was run, so
  the sign-independence is not tested on all val.

## Limits
3 random directions; one dose; WildGuard unaudited on steered text; no regenerated unsteered baseline on all val;
BR/BC cells failed human validation (E-0024).

Figure: reports/figures/asym014_r_shift/opposite_grid_a16_allval_random.{png,pdf}
(`ASYM_ALLVAL=1 scripts/plot_asym014_r_grid16_random.py`). Raw: `.local/plan014/<model>/pool_steer_rnd{1,2,3}/`.
