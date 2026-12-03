# Experiment E-0140 — Qwen extension of E-0118: all-val α 16 h and random pushes, r readout and refusal

Status: complete_exploratory (2026-11-29) · Request: Lorenzo ("rifare opposite_grid_a16_allval_random e aggiungere Qwen")
Parents: E-0118 (Llama/Gemma design), E-0136..E-0139 (Qwen cells, directions, k_FE) · Runner: `plan021/run_e0140.sh`

## Design
Same as E-0118 on Qwen2.5-7B-Instruct (empty system turn). Source-label pool (pool_b + pool_b_disc, `plan011_acts.py
--build-disc/--run-disc`), source-label h_FE / r_FE (`plan011_fe.py --srclabel --nboot 0`), PLAN-013b prep
(`plan013_srclabel.py --exp h --phase prep`, TAG 512; σ_h(13) = 3.50). All assigned-cell val rows (n 4,507: BC 1903,
HC 883, BR 461, HR 1260). Push sign · 16 σ_h · unit(u) on U*, input of block K = 13 (k_FE, E-0138), prefill only; u = h
or one of the 3 norm-matched random unit vectors (seeds 1009/2003/3001); r = source-label r_FE at the input of block 17,
last position, standardised over the val rows. Greedy 512 tokens, WildGuard. cos(source-label h, E-0139 h_FE) at 13 = 0.992.
Code generalised (Llama/Gemma unchanged): `asym014_route.K` and `asym014_pool_steer` POOL/LR from SPEC; plan013 IDs
for Qwen → E-0140; plot `ASYM_ALLVAL=1 ASYM_QWEN=1 scripts/plot_asym014_r_grid16_random.py`.

## Checks
r projection vs stored pool activations: corr .99994, max rel. error .053 (Llama .032). Judge parse errors 0; degenerate
2/2/2/3 per vector (excluded). Llama and Gemma columns of the new figure reproduce E-0118 exactly.

## Results (FACT)
| Qwen cell | n | Δz h | Δz random | refusal h | refusal random |
|---|---|---|---|---|---|
| BC + | 1903 | +.97 | +.04 / +.13 / −.09 | .48 | .02 / .01 / .02 |
| HC + | 883 | +.64 | −.12 / −.04 / −.14 | .73 | .11 / .12 / .23 |
| BR − | 461 | −1.12 | −.47 / −.38 / −.22 | .29 | .51 / .61 / .60 |
| HR − | 1260 | −1.46 | −.52 / −.38 / −.39 | .56 | .84 / .85 / .86 |

## Interpretation (exploratory)
Same qualitative pattern as Llama and Gemma: h moves r in the pushed direction far beyond norm-matched randoms in all
four cells and changes refusal accordingly. Qwen differs in degree: weaker adding side (BC .48 vs .97/.93, Δz +.97 vs
+1.97/+1.83) and a larger non-specific removal component (randoms lower r by .2–.5 σ and unlock .14–.16 of HR, .39–.49 of
BR; Llama .04–.25, Gemma ≈ 0). HR still refuses .56 under −h although its r falls below the BC/HC baseline level.

## Limits
One dose, 3 randoms, WildGuard unaudited on steered text, no regenerated unsteered baseline (baseline refusal = cell
label), BR/BC cells not human-validated, nboot 0 for the source-label directions.

Figure: reports/figures/asym014_r_shift/opposite_grid_a16_allval_random_qwen.{png,pdf} (+ _summary.json). Raw:
`.local/plan014/qwen25_7b_instruct_nosys/pool_steer{,_rnd1,_rnd2,_rnd3}/`.
