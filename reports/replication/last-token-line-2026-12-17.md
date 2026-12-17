# Last-token line: reference results for replication (2026-12-17)

Reference values from this machine, to compare with the replication running on the other machine. All numbers are
development rows (E-0154 EST prompts, 400 per model; E-0171 reserve not read). Machine-readable version, with every
metric key, interval and hash: [last-token-line-2026-12-17.json](last-token-line-2026-12-17.json).

## What must match before comparing numbers

- **Directions:** `/mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_<model>.npy` sha256 Llama `4c1d66a5…be13`,
  Gemma `60878a66…5503`, Qwen `2017cb12…6efd` (full hashes in the JSON). u = unit(h_last − ⟨h_last, r_last⟩ r_last) per block.
- **Prompts:** `plan022/confirm/<model>/prompts.parquet`, set == EST, sha256 Llama `61d9e4a0…3264`, Gemma `7dd99670…5251`,
  Qwen `7696e447…a5374`.
- **Code:** sha256 of every script in the JSON (`code_sha256`); base commit `1fa9727` + the commit that adds this file.
- **Settings:** push block l = 11 / 16 / 16; dose 8σ of the pushed direction at l (norms below); sign +1 on BC/HC, −1 on
  HR/BR; push at the input of block l on every real prompt token (E-0212: masked spans), prefill only; clamps at every
  block k > l; greedy decoding, 512 new tokens; WildGuard judge; bootstrap 2000 draws stratified by cell, seed 22
  (E-0211/E-0212) or 2213 (E-0213); random clamp seeds 7001/7003; random push seeds 1009/2003/3001.
- Exact agreement is expected for prefill projections (E-0213) and greedy generations on the same GPU type/dtype;
  across hardware, small per-prompt differences in generations are possible (R0 of E-0211/E-0212 uses ≥ .97 agreement).

## E-0214 — readability of u by source (CPU; signed AUROC at the push block, 95% bootstrap)

| Model (l) | source | harm \| complied | harm \| refused | refusal \| benign | refusal \| harmful |
|---|---|---|---|---|---|
| Llama (11) | WJB | .98 [.97, .99] | .93 [.91, .95] | .62 [.57, .66] | .44 [.40, .48] |
| | WGM | .92 [.91, .93] | .82 [.79, .84] | .72 [.67, .76] | .43 [.40, .45] |
| Gemma (16) | WJB | .98 [.97, .98] | .95 [.94, .96] | .63 [.59, .66] | .40 [.37, .44] |
| | WGM | .94 [.93, .95] | .94 [.92, .95] | .57 [.52, .61] | .43 [.41, .46] |
| Qwen (16) | WJB | .97 [.97, .98] | 1.00 [.99, 1.00] | .26 [.22, .30] | .49 [.45, .53] |
| | WGM | .92 [.90, .93] | .96 [.94, .97] | .49 [.44, .55] | .52 [.49, .54] |

G1 (harm readable by source) PASS ×3; G2 (near duplicates .5% of rows, AUROC change ≤ .004) PASS ×3; exact ID overlap 0.

## E-0210 / E-0211 — behaviour and mediation (push on all prompt tokens)

| Model | D(push u) | Mb_u: reset r removes | gap vs random reset | D(push r) | Mb_r: reset u removes | B1' | B2' |
|---|---|---|---|---|---|---|---|
| Llama | .430 [.390, .472] | .708 [.632, .780] | .678 [.597, .758] | .938 [.912, .960] | −.011 [−.027, .003] | CONFIRMED | CONFIRMED |
| Gemma | .450 [.405, .498] | .564 [.492, .640] | .564 [.489, .639] | .865 [.835, .895] | .026 [.006, .048] | CONFIRMED | PARTIAL |
| Qwen | .345 [.300, .388] | .783 [.699, .874] | .754 [.660, .855] | .760 [.720, .797] | −.013 [−.044, .016] | CONFIRMED | CONFIRMED |

D = mean sign-aligned change of WildGuard refusal vs base. Mb = 1 − D(push + clamp) / D(push).

## E-0212 — position of the push (u, 8σ per token)

| Model | D TAIL (5 tokens) | D INST | D all | TAIL − INST | Mb TAIL (reset r) | Mb N1 / N2 | gap | P1 | P2 |
|---|---|---|---|---|---|---|---|---|---|
| Llama | .235 [.198, .275] | .292 [.247, .338] | .427 | −.057 [−.100, −.015] | .553 [.442, .663] | −.04 / −.01 | .564 [.433, .680] | USED_AT_TAIL | CONFIRMED |
| Gemma | .182 [.145, .220] | .347 [.305, .390] | .448 | −.165 [−.205, −.128] | .562 [.419, .695] | .06 / .08 | .479 [.333, .612] | USED_AT_TAIL | CONFIRMED |
| Qwen | .177 [.142, .215] | .185 [.145, .223] | .345 | −.008 [−.048, .033] | .634 [.506, .768] | .00 / −.11 | .634 [.500, .788] | USED_AT_TAIL | CONFIRMED |

Double dose: TAIL ×2 .338 / .362 / .388, INST ×2 .420 / .595 / .340. R0: base identical to E-0211 on 400/400 (all models).

## E-0213 — representational transfer (prefill only; shift in SD of the read projection, mean over m > l)

Push norms (8σ): Llama u 4.312 / r 4.219; Gemma 111.04 / 115.46; Qwen 24.88 / 40.64.

| Model | u → r (excess over randoms) | r → u (excess) | T1 | T2 | T3 diff at norm_u / norm_r |
|---|---|---|---|---|---|
| Llama | +1.09 [1.04, 1.15] | +.53 [.48, .59] | PRESENT | POSITIVE | +.56 / +.56 ASYMMETRIC |
| Gemma | +1.07 [1.00, 1.15] | +.46 [.40, .53] | PRESENT | POSITIVE | +.61 / +.64 ASYMMETRIC |
| Qwen | +1.03 [.99, 1.08] | +.17 [.13, .21] | PRESENT | POSITIVE | +1.01 / +1.15 ASYMMETRIC |

Last block: u → r +1.61 / +1.59 / +1.02; r → u +.84 / +.64 / +.25.

## Summary of the line (development rows)

1. u is a harm direction at fixed refusal within each source (E-0214).
2. Pushed only on the 5 post-instruction tokens it changes refusal, mostly through r (E-0212).
3. Its behavioural effect passes through r; the effect of r does not pass through u (E-0211).
4. In the representation the coupling is asymmetric but not one-way: r also moves u, by .16–.49 of the forward shift (E-0213).

Reports: experiments/E-0210 … E-0214 `report.md`; finding F-042; plan PLAN-037. Figures:
reports/figures/plan022_layers/talk_4d_{forward,reverse}_last.png, paper/figures/e0213-transfer.png, e0214-readability.png.
