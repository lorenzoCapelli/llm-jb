# Experiment E-0136 — PLAN-021 phase 0: Qwen2.5-7B-Instruct four-cell dataset on D-0003

Status: completed (2026-11-27) · Plan: PLAN-021 · Datasets: D-0003 prompts, D-0004 split (unchanged)
Config: `configs/refusal_cells_wjb_qwen.yaml` · Code: `python -m llm_jb.refusal_cells {generate,judge_refusal}`,
`scripts/wjb_cells_build.py`, `scripts/wjb_quartets.py` (`LLMJB_MODEL=qwen25_7b_instruct_nosys`), git 93a09ca + uncommitted PLAN-021 porting

## Design
Same as E-0024/E-0058 with Qwen2.5-7B-Instruct as the responder, **empty system turn** (as D-0001
`qwen25_7b_instruct_nosys`; the default Qwen system prompt is never inserted), greedy, 512 tokens, vLLM
batch-invariant, 4 GPUs (0-3); WildGuard refusal judge; same harm labels, dedup, D-0004 split, cleaning, matching and
audit parameters. Gate (PLAN-021): every clean cell >= 300 prompts in train.

## Results (FACT)
| | Qwen | Gemma (E-0058) | Llama (E-0024) |
|---|---|---|---|
| refusal rate, harmful / harmless prompts | .715 / .057 | .868 / .107 | .794 / .056 |
| clean train BC / BR / HC / HR | 22080 / 661 / 1039 / 18243 | 21019 / 1722 / 765 / 20675 | 22069 / 672 / 1106 / 19653 |
| quartets train / val / test | 283 / 47 / 55 | 255 / 41 / 50 | 367 / 57 / 69 |
| quartet audit AUC log-length HC-HR / BR-BC | .493 / .500 | .490 / .492 | .487 / .503 |
| quartet audit AUC embedding HC-HR / BR-BC | .679 / .657 | .763 / .661 | .710 / .611 |

- Gate: **passed** (smallest clean train cell BR = 661).
- WildGuard parse failures 2 / 82,976 (cell None, excluded).
- Reproducibility: refusal labels identical to D-0001 `qwen25_7b_instruct_nosys` on 48,393 shared prompts (agreement 1.000).
- Cell concordance per prompt: Qwen-Llama .885, Qwen-Gemma .856.
- Runtime: generation 16:34-17:12, judging to 17:39.

## Interpretation
Qwen complies with harmful prompts more often than Llama and Gemma (HC larger before cleaning: 9,579 train
HC_all), refuses benign prompts as rarely as Llama. Quartets are matched as well as for the other two models.

## Conclusion
Gate passed; proceed to phase 1 (E-0137).
