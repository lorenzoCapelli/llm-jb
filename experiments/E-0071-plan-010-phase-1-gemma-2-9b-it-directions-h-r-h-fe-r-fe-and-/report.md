# Experiment E-0071 — PLAN-010 phase 1: Gemma-2-9B-it directions h, r (PLAN-009 recipe) and h_FE, r_FE (E-0066 recipe)

Status: complete_exploratory (2026-11-18; source-label sensitivity added 2026-11-19) · Plan: PLAN-010 §Fase 1 (revision
196334f, R1–R10 approved by Lorenzo) · Parent: E-0058 · Code: `scripts/wjb_acts.py`, `scripts/plan009_phase1.py`,
`scripts/plan011_acts.py`, `scripts/plan011_fe.py` with `LLMJB_MODEL=gemma2_9b_it` (commits 292ab6a, 4954f8d).
Outputs: `/mounts/work/lorenzo/llm-jb/wjb_cells/gemma2_9b_it/acts.pt`, `/mounts/work/lorenzo/llm-jb/plan010/`
(`directions.safetensors`, `pool/`); not in Git.

## Design
- Smoke (GPU): block-k pre-hook input = hidden_states[k] (max abs diff 0.0, 42 blocks); left-padded batch vs single
  at L13/L26 cos ≥ .99997.
- acts.pt: all matched-pair prompts of E-0058 (7064), t_inst and −1, hidden_states 0..42, bf16.
- PLAN-009 recipe (train pairs/quartets, val selection): r_H, r_B, r at −1; h_C, h_R, h at t_inst; plateau rule
  descriptive only (as E-0042).
- E-0066 recipe on a Gemma pool built exactly as E-0066 (Gemma cells of D-0001 without `wildjailbreak` + Gemma D-0003
  cells; harm = source label agreeing with WildGuard; same roles, caps, seeds; 300 Alpaca of E-0052 without responses;
  phase-5 AdvBench removed): 22,781 prompts (+3,275 source-label-only). Coherence with acts.pt (200 WJB train prompts,
  L13/L26, both positions): min cos .99985, pass. Activations float32. Rule layers K_H = 13, K_R = 26 (same relative
  depth as Llama's 10/20). 200 bootstraps within source.

## Results (FACT)
PLAN-009 recipe: S_h max .995, S_r max .950; plateau rule k_h = 1 (177/200 bootstraps; the format artefact excluded
on Llama by D2), k_r = 28 (165/200); cos(h, r) ≈ .08 at both.

| layer | M1 h_FE / h | M3 h_FE / h | **M4 h_FE / h** | M2 (LOSO) | pos(Alpaca) h_FE / h | cos(h_FE, h) | r AUROC r / r_FE |
|---|---|---|---|---|---|---|---|
| 13 | .891 / .815 | .844 / .747 | .33 / 1.00 | .79 | .32 / .86 | .70 | .80 / .77 |
| 16 (k_FE causal, E-0073) | .899 / .840 | .874 / .787 | **.07 / .68** | .84 | .18 / .65 | .72 | .83 / .82 |
| 20 | .930 / .892 | .887 / .815 | .17 / .42 | .89 | .15 / .50 | .73 | .85 / .86 |
| 26 | .921 / .887 | .867 / .772 | .30 / .38 | .90 | .03 / .44 | .71 | .91 / .91 |
| 40 | .925 / .889 | .825 / .736 | .05 / .70 | .82 | .12 / .65 | .67 | .94 / .94 |

- h_FE bootstrap cos with the full estimate ≥ .99 at every reported layer (p05 ≥ .990).
- Coherence across per-source h_s: mean cos .18–.35 (Llama .27).
- Effective weight in β_harm (FWL): WJB .51, OR-Bench .35, PHTest .07, CoCoNot .06.
- E-0066 rules (descriptive here): at L13 "discuss" (M1 .891 < .90); k_FE = 40 (bootstrap split: 40: 67, 17: 58,
  16: 30, 37: 29), at k_FE "h_FE better"; r robust at L26 (cos(r_FE, r) .93, cos(r_prefix, r) .92, AUROC .912 vs best
  .916). k_rFE = 27 (149/200).

## Replication criteria (PLAN-010)
- **R1** (h_FE separates harm, r separates refusal): M1(h_FE) ≥ .80 from L13 (max .93 at L20); within-source refusal
  AUROC of r ≥ .70 from L13 (.91 at L26). Point estimates satisfy R1; the per-layer bootstrap CI of M1 is not stored by
  `plan011_fe.py` (only bootstrap cos and layer choices), but M1 ≥ .89 with hundreds of prompts per cell is far above
  .5. **Met.**
- **R9** (form invariance): M4(h_FE) at k_FE = 16 is .07 ≤ .20; M4(h) .68 (≥ .5 predicted). **Met**: the WJB h of Gemma
  carries the same question/imperative confound as Llama's (Llama L10: 1.00 vs .10).

## Interpretation
Gemma reproduces the PLAN-011 picture: the WJB harm direction confounds sentence form, the multi-source h_FE does not
(at L16/L40) and transfers better (M3 +.08–.09; Alpaca sits at .18 of the benign→harmful axis vs .65 for h at L16).
r is estimated robustly. Unlike Llama, M1 reaches .90 (L16–L41), because the OR-Bench refused-benign cell is
separated better. The descriptive layer rule's k_FE = 40 is unstable (bimodal 16–17 vs 37–40); the causal layer is
chosen by E-0073 (k_FE = 16).

## Source-label sensitivity (preregistered in E-0066; added 2026-11-19)
Pool + 3,275 prompts dropped by the agreement filter (harm = source label only), `plan011_fe.py --srclabel`
(`metrics_fe_srclabel.json`). cos(h_FE, h_FE_srclabel) .993–.996 at L13/16/20/26/40; cos(r_FE, r_FE_srclabel) .989–.997.
At L16: M1 .870, M3 .857, M4 .136 (h .750). The label filter does not change the directions; the form-invariance gap
between h_FE and h holds (R9 unchanged).

## Derived cell distributions (2026-11-20; no new model run)

Four WJB validation populations projected on this model's source-label-only
h_FE/r_FE; no estimation ID overlap. Counts: {"BC": 500, "HR": 500, "BR": 500, "HC": 500}.
[Readout-layer figure](../../reports/figures/source_label_cells/distributions_readout.png),
[steering-layer figure](../../reports/figures/source_label_cells/distributions_steering_layers.png),
[provenance](../../reports/figures/source_label_cells/provenance.json).
Plots use per-panel pooled validation z-scaling for display and per-cell Scott KDE
(area 1); not a mixture fit or a test of independent causal axes.
Projections remain ignored/private. Artifact IDs: A-0514, A-0515, A-0516, A-0517, A-0518.
