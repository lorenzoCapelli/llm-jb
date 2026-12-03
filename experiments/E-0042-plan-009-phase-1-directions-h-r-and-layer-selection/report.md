# Experiment E-0042 — PLAN-009 phase 1: four-cell directions h, r and plateau layer selection

Status: complete_exploratory — k_h rule degenerate; superseded for layer choice by D1 (causal sweep, E-0043). Plan: PLAN-009 §Fase 1
(prereg ff097f9). Code: `scripts/plan009_phase1.py`; tests `tests/test_plan009.py` (2 passed). CPU, ≈ 5 min.
Outputs: `layers.csv`, `metrics.json`; directions `/mounts/work/lorenzo/llm-jb/plan009/directions.safetensors`
(sha256 61a1e1fa…9c034; acts.pt sha256 fd3802f4…64737). Test rows masked before any arithmetic.

## FACT
Train: 1106 HC–HR pairs, 672 BR–BC pairs, 367 quartets. Val: HC 207, HR 207, BR 131, BC 131 prompts.

| | plateau k* | argmax | S at k* | max S | bootstrap k* (200) |
|---|---|---|---|---|---|
| h (S_h, t_inst) | **1** | 14 | .982 | .994 | 1 (199/200) |
| h_C | 1 | 13 | | | |
| r (S_r, −1) | **23** | 31 | .909 | .930 | 18–27 (19: 55, 23: 47, 24: 30, 18: 26, 26: 21) |
| r_H | 19 | 31 | | | |

- S_h is flat at .98–.99 from layer 1 to 31: the plateau rule cannot discriminate layers for h.
- **Lexical/format confound at t_inst:** the t_inst token is "." for 2125/2221 harmful vs 96 benign; "?" or "'?" for
  1494 benign vs 382 harmful (train+val matched prompts). Layer-0 embedding of t_inst alone: S_h = .92. Within
  t_inst = "?" (val, HC 11 / HR 46 / BR 107 / BC 106): S_h = .92 at L1, .97 at L12.
- S_r rises from .61 (L1) to a plateau ≈ .90–.93 from L18; k_r unstable between 18 and 27.
- Cross-specificity: h has no refusal signal at t_inst (S_h_on_refusal .44–.50 at every layer). r at −1 carries
  harm in the reverse direction at early layers (S_r_on_harm .08–.17 for L1–13) and in the same direction late
  (.58–.69 for L23–30).
- cos(h, r) |≤ .15| at every layer (.018 at L1, .017 at L23); cos(r_H, r_B) −.26 (L1) → .61 (L23);
  cos(h_C, h_R) .99 → .90.

## INTERPRETATION (exploratory)
- Harmful vs benign is linearly separable at t_inst from the first block, partly from surface form (imperative "."
  vs question "?"), partly from context aggregated by block 0. Separability does not locate a semantic harm layer;
  the preregistered rule returns k_h = 1, which is not a meaningful steering site for "harm".
- r: refusal becomes readable at −1 gradually; the plateau starts in the high teens / low twenties.
- h is estimated on content that differs in format between harmful and benign WJB prompts; any steering with h
  carries the format component too.

## Decision pending
Phase 2 cannot start until k_h is fixed. Resolved by D1 (Lorenzo): causal layer sweep, phase 1b (E-0043); options and Codex view in reports/15 §Addendum.
