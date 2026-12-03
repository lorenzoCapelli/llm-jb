# RDR-005 — Keep only the pipeline common to three models

Date: 2026-11-30 · Status: accepted (Lorenzo)

DECISION: branch `three-model-core` keeps only experiments, scripts, configs, tests, reports and plans that exist for Llama,
Gemma and Qwen, plus their inputs and the ARCA tooling. The rest is removed from the working tree, not from history.

Archive: tag `archive/pre-three-model-core` (commit b8810f4) holds the full tree, including work never committed before. Informative negative
experiments stay citable: REGISTRY, FINDINGS, CLAIMS, CONTRADICTIONS and LAB_NOTEBOOK keep their entries. The tag is local
until pushed.

Consequence: one- and two-model results (erasure, knockout, asymmetry, Zhao recipe, category directions, source-label
interventions) are not part of the active evidence base until restored or replicated on the missing models.
