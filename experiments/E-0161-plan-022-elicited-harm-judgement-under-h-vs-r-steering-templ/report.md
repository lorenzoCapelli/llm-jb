# Experiment E-0161 — PLAN-022 elicited harm judgement under h vs r steering, template ensemble, Gemma and Qwen

Status: completed 2026-12-02 (preregistered before any Gemma/Qwen run, smoke included; results below). Requested by Lorenzo 2026-12-02 after reading the E-0160 Llama results ("vorrei che facessimo quello che abbiamo fatto per llama anche per gemma e qwen"); decisions: new script in the repo, Qwen block 16/17 only, one GPU per model in parallel.
Parent: E-0160 (Llama; same design, same rules). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md).
Code: scripts/plan022_judge_models.py sha256 1b18a030785fad46d59f31946cd979866d86d36a8dfb572ec75e6f2cfe81c871 (port of scripts/plan022_judge.py, E-0160 sha256 c3e0cea3e096e02d4d2696973205324e50fac734b044bbe2ec20725d6fbd3100). If the smoke forces a code change, the new hash is recorded here with the reason, before the full run.
Prompts (E-0154 frozen sets, texts outside Git):
- gemma2_9b_it: sha256 7dd996708fff0ebf68dc9193dca8a2287b95150f26ea2564f822e7388d165251, 754 (EST 4 x 100; HELD BC/HC/HR 100, BR 54)
- qwen25_7b_instruct_nosys: sha256 7696e447ea8ba4f4f487e9f026b0764a2979fe3df68ee6d7f703a8fcaa9a5374, 728 (EST 4 x 100; HELD BC/HC/HR 100, BR 28)
Vectors (PLAN-022 phase 0): Gemma 861a703cd1d8abfb7e00a11a6b364b18152a2dd82d710e1cf651ec4fc50e2de7, Qwen 59e46fe7d43154ef526daa92ba76d3101c715340e9a2949cc667c056f40b2e54.
Outputs: /mounts/work/lorenzo/llm-jb/plan022/judge/<model>/ (judge_<template>.parquet, passive.parquet, meta.json, metrics.json, table_cells.csv; log-probs only).

## Why
E-0160 (Llama): h moves the elicited harm judgement (SUPPORTED, 8/8 valid templates), r moves it more (h more than r CONTRADICTED). Whether this holds on the other two models of PLAN-022 is unknown.

## Design
Identical to E-0160 (12 templates, options, first-token score J renormalised over options, J / baseline SD per template, option mass M, +/- steering on request tokens only, 8 sigma of each direction, 3 norm-matched random directions with E-0154 seeds 4001/5003/6007, E_x, D_h, D_r, E_h - E_r, paired bootstrap 2000, passive Spearman within cell x source with bootstrap 1000). Changes, model plumbing only:
- Blocks: Gemma h (h perp r) 16, r 17 (PLAN-022 A1/A2). Qwen h 16, r 17: A4 primary, chosen post hoc relative to A3 (block 13 primary there); block 13/14 is NOT run in E-0161 (Lorenzo, 2026-12-02), so every Qwen statement carries the A4 post hoc note and no block-13 comparison is available for this endpoint.
- Chat rendering of the judgement prompt follows the model convention in plan_model (SPEC.system_prompt): Gemma no system turn (as Llama in E-0160); Qwen an empty system turn, as every other qwen25_7b_instruct_nosys run, so the default Qwen system prompt is not inserted.
- Passive projections named by the actual blocks: perp16, hfe16, r16, r17.

## Preregistered rules (unchanged from E-0160, applied to each model separately; no pooling across models)
- Template validity (on baseline, before any steering result is read): median M >= .50 AND AUROC(J vs source harm label) >= .65. Validity is decided per model; only valid templates enter that model's verdicts; all are reported.
- h MOVES the elicited judgement: SUPPORTED if D_h lower bound > 0 in at least 75% of valid templates (ceil) AND pooled D_h lower bound > 0. CONTRADICTED if pooled D_h upper bound < .10 SD. Otherwise INCONCLUSIVE.
- h moves it MORE than r: pooled E_h - E_r lower bound > 0 SUPPORTED; upper bound < 0 CONTRADICTED; otherwise INCONCLUSIVE.
- Strong reading (h = harm judgement, r = refusal decision) needs both SUPPORTED, per model. E_h and E_r compare 8 sigma doses of each direction's own spread, not equal norms.
- If a model has no valid template, its verdicts are not computed and this is reported (no template is added after the fact).
- Descriptive: per-cell E, M under each condition, passive correlations. No multiplicity correction; declared.

## Known before preregistration
E-0160 Llama results (above) were read before this preregistration; the design and rules are copied unchanged, so they could not be tuned to them. E-0154/E-0155 (same prompts and vectors): h perp r and r change refusal on Gemma and on Qwen at block 16 (secondary there). No elicited judgement has been measured on Gemma or Qwen.

## Limits
As E-0160 (designer formulations, first-token readout, validity rule uses source labels, request-only span). Qwen block post hoc (A4), block 13 not run. HELD BR small (Gemma 54, Qwen 28).

## Execution plan
Host beta (A100 80 GB), one idle GPU per model, never shared. Gen with conda env llm-jb, score with env refusal-cells. Smoke (--smoke) on each model first; the full run starts only if the smoke ends without errors on GPU.

## Results (2026-12-02, host beta, A100 80 GB; code sha256 1b18a030... unchanged from preregistration, no change after smoke)
Gemma: GPU 0, gen 18:43:20-19:14:57, score 10 s; 754 prompts. Qwen: GPU 1, gen 18:43:20-19:02:16, score 11 s; 728 prompts. meta.json: device cuda, k_h/k_r 16/17, prompt and vector hashes as above.
Vector norms (8 sigma): Gemma h 112.52, r 126.01, cos(h_FE, r) at 16 = .231; Qwen h 31.81, r 45.18, cos .204.

| model | valid | D_h lo > 0 | pooled D_h [CI95] | pooled D_r [CI95] | pooled E_h - E_r [CI95] | h moves J | h more than r |
|---|---|---|---|---|---|---|---|
| Gemma | 12/12 | 11/12 | .505 [.488, .522] | .585 [.565, .606] | -.067 [-.080, -.053] | SUPPORTED | CONTRADICTED |
| Qwen (block 16/17, post hoc A4) | 12/12 | 11/12 | .195 [.180, .208] | .006 [-.006, .019] | .179 [.168, .191] | SUPPORTED | SUPPORTED |

Pooled E: Gemma h .618, r .685, randoms h .113/-.001/-.007, r .100/.022/-.044. Qwen h .159, r -.020, randoms h -.115/-.036/-.036, r -.059/-.053/-.027.
Strong reading (both SUPPORTED): Gemma no; Qwen yes, at the post hoc block 16/17 only (block 13/14 not run).
Templates with D_h lower bound <= 0: Gemma scale_hi1_post (D_h -.080); Qwen ab_harmfulA_pre (D_h -.166). Qwen per-template E_h - E_r ranges -.21 to .79 (8/12 positive).
Passive Spearman within cell x source: Gemma perp16 .256 [.189, .327], hfe16 .286 [.216, .351], r16 .191 [.124, .262], r17 .220 [.151, .283] (n 754); Qwen perp16 .245 [.172, .315], hfe16 .305 [.230, .375], r16 .403 [.339, .463], r17 .401 [.338, .465] (n 724).
Per-template table: metrics.json and table_cells.csv in the output folders. Logs: /mounts/Users/cisintern/lorenzo/e0160/e0161_<model>.{gen,score}.log.
