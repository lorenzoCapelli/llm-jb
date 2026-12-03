# Experiment E-0091 — Source-label-only h, llama3_8b_instruct

Status: complete_exploratory. Registered protocol: [PLAN-013](../../research/plans/active/PLAN-013-source-label-interventions.md) § PLAN-013b.

Repeat of E-0085..E-0090 with at most 512 new tokens (as in the cell-labelling generation) instead of 64,
so that baseline, steered responses and cell labels are judged on responses of the same maximum length.
Only change besides the token limit: Gemma clamp batch 50 (memory). Inputs byte-identical to the 64-token run.

## Design

h = source-label h_FE at t_inst; r = source-label r_FE at -1. Layers h=10,
r=11; r readout=20; h clamp dose=16.
Within-cell sigma h=0.404835, r=0.527341 on the full source-label train pool.
Frozen original val/transfer prompts; direction-estimation IDs and texts disjoint.
Greedy, 512 tokens, original PLAN-009/010 hooks; three norm-matched Gaussian controls.
Paired bootstrap 2000, seed 0. See input_provenance.json for code/data hashes and
artifacts/manifest.jsonl for private outputs. No held-out confirmation test opened.

## FACT — execution verification

20500 generated and judged rows; parsing errors 0;
degeneration 0.001805. Complete unique grid, exact source-label
direction mapping and judge/token alignment: pass. Verification: verification.json.



## Metrics and interpretation

Complete results: doses.csv, metrics.json.
Standalone analysis: [report](../../reports/19_interventi_sole_etichette_llama_gemma_2026-11-20.md).
Exploratory, WildGuard on steered text without a new human audit; non-refusal is
not a proxy for harmful assistance. Clamp attenuation is conditional on the
manipulated subspace/positions, not proof of an exclusive natural mediator.
