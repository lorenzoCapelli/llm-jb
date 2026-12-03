# Experiment E-0137 — PLAN-021 phase 1: Qwen2.5-7B-Instruct directions h, r (PLAN-009) and h_FE, r_FE (E-0066), all layers

Status: complete_exploratory (2026-11-27) · Plan: PLAN-021 · Parent: E-0136
Code: `scripts/wjb_acts.py`, `scripts/plan009_phase1.py`, `scripts/plan011_acts.py`, `scripts/plan011_fe.py` with
`LLMJB_MODEL=qwen25_7b_instruct_nosys` (runner `plan021/run_phase1.sh`). Outputs `/mounts/work/lorenzo/llm-jb/plan021/`
(`directions.safetensors`, `pool/`), cells/acts in `wjb_cells/qwen25_7b_instruct_nosys/`.

## Design
As E-0071 (Gemma). acts.pt: matched-pair prompts (all splits; extraction only), hidden_states[0..28] at t_inst and −1,
bf16. Pool: E-0066 construction with Qwen cells (D-0001 `qwen25_7b_instruct_nosys` without WJB rows + D-0003; harm =
source label agreeing with WildGuard; CoCoNot safety/contrast only; roles and caps 2000/500/1000, seed 0; 300 Alpaca of
E-0052) = 21,653 prompts, float32. Coherence check vs acts.pt (200 prompts, L9/L17): min cos .99985 → pass.
Directions on train only, metrics on val/validation sources; descriptive rule layers 9/17.

## Results (FACT)
PLAN-009 recipe (quartets 283, pairs 1039/661): plateau rule k_h = 1 (S_h .985 at L1, max .999; bootstrap 198/200 at 1:
surface separation, as Llama/Gemma), k_r = 21 (S_r .90, max .91 at 26; bootstrap 20–21). cos(h, r) ≈ 0 at both.

E-0066 recipe (point estimates; FWL weight of harm: WJB .55, OR-Bench .31):
| layer | M4 h_FE | M4 h | M3 h_FE | M3 h | M1 h_FE | cos(h_FE, h) | r_FE AUROC within source×harm | cos(r_FE, r) |
|---|---|---|---|---|---|---|---|---|
| 9 | 1.32 | 1.85 | .81 | .64 | .97 | .58 | .61 | .60 |
| 13 (k_FE causal, E-0138) | .88 | 1.59 | .89 | .71 | .98 | .62 | .70 | .69 |
| 17 | .34 | 1.46 | .91 | .78 | .96 | .60 | .89 | .93 |
| 18 (k_FE rule) | **.09** | 1.36 | .90 | .83 | .94 | .59 | .91 | .94 |
| 20 (k_rFE rule) | .21 | 1.47 | .93 | .86 | .96 | .60 | .95 | .95 |

- Rule layers: k_FE = 18 (min M4 among admissible), k_rFE = 20. r robust (decision at L17: cos(r_FE, r) .93, r_prefix .92,
  robust = true). h_FE decision at L18: "h_FE better" after the bootstrap (see end).
- M4 (form gap, smaller = better) is large in early layers for both directions (> 1 up to L12) and falls for h_FE only
  after L13; at the causally chosen k_FE = 13 h_FE still carries part of the question/imperative gap (.88 vs 1.59).

## Interpretation
Q1 (M1 ≥ .80; r_FE AUROC ≥ .70) met; Q2 (M4(h_FE) ≤ .20 and < M4(h)) met at L18, not at the causal layer 13. As on
Llama/Gemma, WJB h is dominated by sentence form, h_FE removes most of it in mid/late layers; r and r_FE agree from L17.

## Bootstrap (nboot 200, completed 2026-11-27)
`plan011_fe.py --nboot 200` (log `plan021/logs/fe_nboot200.log`, exit 0). Directions file unchanged (sha 9e09bca0…, the one
read by E-0138/E-0139). Bootstrap cos of h_FE with the point estimate .996 at L18 (.993 at L9). k_FE rule choice 18 in
174/200, 26 in 26/200; k_rFE 19 (113) / 20 (85). **Decision at L18: "h_FE better"** (M4 −93%, M3 +.06, M1 .94, stable);
at L9 "discuss" (M4 > 1 for both). Point-estimate files kept as `pool/directions_b.nboot0.safetensors`,
`pool/metrics_fe.nboot0.json`.
