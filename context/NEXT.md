# Next action

PLAN-022 (2026-11-30, approved by Lorenzo, in progress): research/plans/active/PLAN-022-layer-selection-multisource.md.
Phases 0-3 done (E-0143..E-0147, F-034; reports written). Layers alpha 8, span A: k_h/k_r Llama 10/11, Gemma 16/17, Qwen 16/17. Exact next action (decide with Lorenzo): judge issue on HR under -h (WildGuard vs explicit refusal), then phase 4 (512 tokens, new prompts, Zhao, A0, norm control, r clamp). It subsumes the
phase 1b sweep and Llama h_FE uniformity item below.

Decide with Lorenzo whether to make Llama uniform with Gemma and Qwen: set `h_dir="fe"` for Llama in scripts/plan_model.py
(new base folder and experiment IDs, preregistered) and rerun the phase 1b sweep, the phase 2 harm steering and the phase 4
r clamp with h_FE. Then run the source-label 512-token clamp on Qwen so the clamp row is comparable across models.

Earlier queues (PLAN-012, 014, 018-020): `git show archive/pre-three-model-core:context/NEXT.md`.
