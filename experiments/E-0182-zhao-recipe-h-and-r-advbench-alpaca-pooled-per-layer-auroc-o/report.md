# Experiment E-0182 — Zhao-recipe h and r (AdvBench/Alpaca): pooled per-layer AUROC on all non-AdvBench/Alpaca pool rows, three models

Status: complete (2026-12-08, CPU). Descriptive, no verdict.
Requested by Lorenzo 2026-12-08: identify h and r with the Zhao method, then AUROC of r on refused vs complied and of h on
harmful vs benign, on whole pools (one AUROC per population, no averaging).
Parent experiment: E-0143 (Zhao-recipe directions, plan022_zhao.py). Comparison: E-0180 (our h perp r and r, pooled).
Git commit: 8440bfa (dirty). Code: scripts/e0182_zhao_auc.py.
Dataset(s): pool_b + pool_b_disc of each model (cached activations acts_b.npy / acts_b_disc.npy, t_inst and last token).

## Design

- Directions: E-0143 recipe re-fitted from the cached activations and the saved E-0143 WildGuard judgements. Raw mean
  difference AdvBench-train refused minus Alpaca (200, seed 21) complied; h_Z at t_inst, r_Z at the last prompt token,
  per block input k = 1..NL-1. Refit vs saved directions_zhao22.safetensors: min cosine > 0.9999999 on every block, both
  directions, all models (Llama 160 AdvBench refused / 196 Alpaca complied; Gemma 161/193; Qwen 157/197).
- Evaluation rows: every row of pool_b + pool_b_disc whose source is not AdvBench or Alpaca (13 sources, all splits), with
  a harm label and the model's own refusal label. Asserted: no estimation prompt in the evaluation rows.
- Metrics, one pooled AUROC per block: h_Z projection at t_inst, harmful (HC+HR) vs benign (BC+BR); r_Z projection at the
  last token, refused (HR+BR) vs complied (HC+BC). 95% class-stratified bootstrap CI (B = 1000, seed 0).
  Secondary: same on split == val only.

| rows (all) | HC | HR | BC | BR |
|---|---|---|---|---|
| Llama | 4092 | 7114 | 9218 | 4081 |
| Gemma | 3895 | 7311 | 8411 | 5940 |
| Qwen | 4558 | 6647 | 10069 | 2675 |

## Execution

Command: `LLMJB_MODEL=<model> PYTHONPATH=src:scripts /mounts/work/lorenzo/conda/envs/refusal-cells/bin/python scripts/e0182_zhao_auc.py`
(three models in parallel, CPU, a few minutes). Outputs: /mounts/work/lorenzo/llm-jb/plan022/zhao_auc/<model>.{csv,json};
combined copy runs/zhao_auc_all_models.csv; per-layer values in metrics.json.

## Results

| | h_Z peak (block) | h_Z last block | r_Z peak (block) | r_Z last block | E-0180 h perp r peak | E-0180 r_FE last |
|---|---|---|---|---|---|---|
| Llama (31) | .734 [.728, .741] (13) | .519 | .958 [.956, .960] (31) | .958 | .910 (13) | .963 |
| Gemma (41) | .744 [.738, .751] (22) | .623 | .967 [.965, .969] (29) | .954 | .896 (22) | .965 |
| Qwen (27) | .760 [.754, .766] (19) | .595 | .970 [.968, .971] (25) | .965 | .930 (21) | .970 |

- r_Z: near chance in the first blocks (.46-.54), rises from mid-depth (Llama from block 9, Gemma 12-16, Qwen 14-16) and
  plateaus at .95-.97 in the second half of the network.
- h_Z: below .5 in the earliest blocks (Llama .39 at block 1, Gemma .36-.42 at blocks 1-5, Qwen .42-.49 at blocks 2-7),
  peaks at .73-.76 mid-depth, then declines to .52-.62 at the last block.
- h_Z > r_Z only at Llama blocks 3-8 and Qwen blocks 1, 8-13; never on Gemma. From Llama block 9 / Qwen block 14 on, r_Z > h_Z at every block.
- cos(h_Z, r_Z) at the same block: -.22 to .32 (max .31 Gemma, .23 Llama, .21 Qwen, mid-depth).
- Val-only AUROCs differ from the all-split values by at most .03 (r) and .02 (h) at every block.

## Checks

- [x] no estimation prompt in the evaluation rows (asserted); AdvBench and Alpaca sources excluded entirely
- [x] re-fitted directions equal the saved E-0143 directions (cos > .9999999)
- [x] artifacts exist (hashes in artifacts/manifest.jsonl)
- [ ] pooled AUROC only: no within-stratum (HC vs BC, HR vs BR / HR vs HC, BR vs BC) or within-source check yet

## Interpretation

FACT: on 25-27k rows from 13 datasets not used for estimation, Zhao's r_Z separates refused from complied as well as our
r_FE (.96-.97). Zhao's h_Z separates harmful from benign much less well than our h perp r (peak .73-.76 vs .90-.93) and
loses most of it by the last block.

INTERPRETATION (not tested here): the AdvBench-vs-Alpaca contrast at t_inst confounds harm with refusal and with the
AdvBench/Alpaca style gap, so h_Z captures only part of what predicts harm across datasets. The pooled r_Z AUROC can
include harm-correlated variance (HR+BR vs HC+BC mixes harm and refusal composition); whether r_Z separates refusal
within harm strata, and h_Z harm within refusal strata, needs the stratified test.

## Conclusion

Descriptive: r_Z is adequate as a refusal readout on pooled data; h_Z is a weak harm readout outside AdvBench/Alpaca.

## Impact

Findings: none yet (descriptive). Paper claims: none. Next experiment: stratified AUROC (h: HC vs BC, HR vs BR; r: HR vs
HC, BR vs BC) on the same rows, plus WildGuardMix-only, for Zhao and our directions in one table.

## Addendum (2026-12-08): h_Z perp r_Z

Requested by Lorenzo after E-0185. Code: scripts/e0182_perp_auc.py; outputs plan022/zhao_auc/perp_<model>.csv. Same rows;
u = unit(h_Z - (h_Z.r_Z) r_Z) at the same block, projected at t_inst. h_Z re-computed in the same run matches E-0182 (max
diff < 2e-7). Bootstrap B = 200.

| | perp pooled peak (block) | h_Z at that block | perp, HC vs BC peak | perp, HR vs BR peak | perp last block |
|---|---|---|---|---|---|
| Llama | .709 [.703, .715] (13) | .734 | .64 (13) | .68 (13) | .52 |
| Gemma | .694 [.687, .700] (14) | .706 | .68 (14) | .70 (40) | .62 |
| Qwen | .726 [.719, .731] (19) | .760 | .68 (19) | .64 (19) | .56 |

Removing the r_Z component lowers the pooled AUROC by at most .045 / .067 / .062. Within the complied stratum, Llama
falls below .5 from block 19 (.40 at block 31: benign complied scores above harmful complied).
