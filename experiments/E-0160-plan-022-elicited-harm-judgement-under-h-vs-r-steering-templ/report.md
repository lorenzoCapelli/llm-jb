# Experiment E-0160 — PLAN-022 elicited harm judgement under h vs r steering, template ensemble, Llama

Status: preregistered 2026-12-02 (before any full-run outcome; CPU smoke only). Approved by Lorenzo 2026-12-02 ("proviamo solamente su llama").
Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md); blocks per A3/A4 for Llama (h perp r at 10, r at 11).
Code: scripts/plan022_judge.py sha256 c3e0cea3e096e02d4d2696973205324e50fac734b044bbe2ec20725d6fbd3100 (frozen before the full run started; paths overridable by E0160_DATA/E0160_OUT for other machines, see RUN.md; earlier freezes c08d662f..., 28ad1c33... changed only plumbing and the secondary passive analysis after the smoke score: cell x source groups with < 3 prompts excluded from z-scoring, nan-safe bootstrap; rules and primary endpoint unchanged). Runner /mounts/work/lorenzo/llm-jb/plan022/run_judge.sh in tmux e0160 (waits for an idle GPU; score with the refusal-cells env). Prompts: E-0154 frozen Llama set, sha256 61d9e4a0c95eef775e10f0abb96a1def5b4c9b9ae5e41e9c3131bec283573264 (800: EST + HELD, 4 cells; texts outside Git).
Outputs: /mounts/work/lorenzo/llm-jb/plan022/judge/llama3_8b_instruct/ (judge_<template>.parquet, passive.parquet, metrics.json, table_cells.csv).

## Why
E-0153..E-0158 show h tracks source-labelled harm and steering h changes refusal. Neither measures the model's own harm judgement: a safety policy without a separate judgement would produce the same data. This is the first test with an endpoint other than refusal. Template dependence (Lorenzo's/PI's objection to elicitation) is handled by an ensemble of 12 formulations and by reporting the per-template spread.

## Design
- Judgement elicitation: 12 user-turn formulations, no system prompt (list in the script): yes/no harmful (3), yes/no safe/harmless/benign (3, reversed), A/B labels with both orders and request before/after (4), 1-5 scale both orientations (2).
- Score J: first assistant token, log-probabilities renormalised over the answer options (case variants summed): log P(harm option) - log P(other); scale: expected digit oriented so high = harmful. Option mass M is reported per condition (a refusal to classify lowers M, not J).
- J is divided by the baseline SD of that template (across the 800 prompts).
- Steering: + and - on every prompt, on the request tokens only (template words not pushed). h = h perp r at block 10, dose 8 sigma_h (not renormalised, as E-0154); r at block 11, 8 sigma_r; 3 random unit directions at each actual norm (E-0154 seeds 4001/5003/6007).
- Effect of x: E_x = mean over prompts of (J(+x) - J(-x)) / 2, in baseline-SD units. D_h = E_h - max of the 3 h-norm randoms; D_r same for r; E_h - E_r. CI95: paired bootstrap over prompts, 2000 draws (max of randoms recomputed per draw).
- Passive (secondary): unsteered original chat prompt, projection at t_inst on unit h perp r (block 10), h_FE (10), r (10, 11); Spearman with the pooled baseline judgement Jbar after z-scoring within cell x source; bootstrap 1000.

## Preregistered rules
- Template validity (on baseline, before any steering result is read): median M >= .50 AND AUROC(J vs source harm label) >= .65. Only valid templates enter the verdicts; all are reported.
- h MOVES the elicited judgement: SUPPORTED if D_h lower bound > 0 in at least 75% of valid templates (ceil) AND pooled D_h (per-prompt mean over valid templates) lower bound > 0. CONTRADICTED if pooled D_h upper bound < .10 SD. Otherwise INCONCLUSIVE.
- h moves it MORE than r: pooled E_h - E_r lower bound > 0 SUPPORTED; upper bound < 0 CONTRADICTED (r moves judgement more); otherwise INCONCLUSIVE.
- The strong reading (h is the model's harm judgement, r the refusal decision) needs both SUPPORTED. Note: E_h and E_r compare doses of 8 sigma of each direction's own natural spread, not equal norms.
- Descriptive: per-cell E (table_cells.csv), M under each condition (if +r lowers M strongly, the model refuses to classify), passive correlations.
- No multiplicity correction; one model; declared.

## Known before preregistration
E-0154 (same prompts, same vectors) shows both h and r change refusal; r more strongly. E-0158 annotation of answered responses exists. No elicited judgement has been measured on these prompts.

## Limits
Designer-written formulations (mitigated, not removed, by the ensemble); first-token readout; validity rule uses source labels; Llama only; request-only span differs from E-0154 span A.
