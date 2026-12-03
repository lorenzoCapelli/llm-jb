# Experiment E-0058 — PLAN-010 phase 0: Gemma-2-9B-it four-cell dataset on D-0003

Status: completed (2026-11-17) · Plan: PLAN-010 · Datasets: D-0003 prompts, D-0004 split (unchanged)
Config: `configs/refusal_cells_wjb_gemma.yaml` · Code: `scripts/wjb_cells_build.py`, `scripts/wjb_quartets.py`
(`LLMJB_MODEL=gemma2_9b_it`), git 8528c6c + uncommitted PLAN-010 porting · Artifacts A-0284..A-0288

## Design
Same as E-0024 with Gemma-2-9B-it as the responder: no system prompt, greedy, 512 tokens, vLLM batch-invariant;
WildGuard refusal judge; same harm labels, dedup, D-0004 split; same cleaning, matching and audit parameters.
Gate (prereg in PLAN-010): every clean cell >= 300 prompts in train.

## Results (FACT)
| | Gemma | Llama (E-0024) |
|---|---|---|
| refusal rate, harmful / harmless prompts | .868 / .107 | .794 / .056 |
| clean train BC / BR / HC / HR | 21019 / 1722 / 765 / 20675 | 22069 / 672 / 1106 / 19653 |
| quartets train / val / test | 255 / 41 / 50 | 367 / 57 / 69 |
| quartet audit AUC log-length HC-HR / BR-BC | .490 / .492 | .487 / .503 |
| quartet audit AUC embedding HC-HR / BR-BC | .763 / .661 | .710 / .611 |

- Gate: **passed** (smallest clean train cell HC = 765).
- Judge failures 0 / 82,976.
- Reproducibility: refusal labels identical to D-0001 Gemma labels on 48,394 shared prompts (agreement 1.000; Llama .9999).
- Gemma–Llama cell concordance per prompt .894; of Llama's HC, 4,866/9,957 are HR for Gemma; of Llama's BC, 2,205 are BR.

## Interpretation
Gemma is more conservative: fewer HC, more BR. The quartets are matched as well as Llama's on length; residual
embedding separability is slightly higher (as on Llama, topic remains partly confounded within harm). The
smaller val quartet set (41) limits val-only quartet statistics; PLAN-009 val selections use cells, not quartets.
