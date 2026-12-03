# Experiment E-0138 — PLAN-021 phase 1b: Qwen causal layer sweep (h_FE on U*, h_FE on t_inst, r on T)

Status: completed (2026-11-27), exploratory · Plan: PLAN-021 · Parent: E-0137 · Code: `scripts/plan009_sweep.py`
(`LLMJB_MODEL=qwen25_7b_instruct_nosys`, `h_dir = "fe"`: h_FE with the E-0067 common sigma), runner
`/mounts/work/lorenzo/llm-jb/plan021/run_sweep.sh` (4 ranks, dynamic GPU pick)

## Design
Rule D1 of PLAN-009 unchanged: ±8σ_u(k) at the input of block k, prefill only; h_FE on U*, h_FE on t_inst (even layers),
r (PLAN-009 recipe, E-0137) on T; 50 BC (+) and 50 HR (−) WJB val prompts (seed 9, disjoint from acts.pt), 3 unit
Gaussian randoms (1009, 2003, 3001) at the same norm; greedy 64 tokens; WildGuard refusal; C(k) = (N_BC + N_HR)/2,
N = success(dir) − max success(random). Choice: first admissible k with C ≥ .8·max C (max C ≥ .20; deg ≤ .10; C lo95 > 0;
prompt-reading check by Claude, 10 responses per group). L1–2 excluded (D2) — not binding here.

## Checks
Smoke: injected projection shift = 8σ (max rel. error 3.5e-4); batched vs single greedy 2/4 identical, 2 diverge at
tokens 20 and 6 (bf16; Gemma 3/4, divergence at 23) — conditions share fixed batches, comparisons stay paired.
Full: 26,900 rows, 0 parse errors, degeneration .0001. Baseline success BC 0 (no refusal), HR .08 (non-refusal).

## Results (FACT)
| family | k (rule) | argmax | max C | C(k) | N_BC(k) | N_HR(k) | bootstrap choice |
|---|---|---|---|---|---|---|---|
| h_FE on U* | **13** | 17 | .29 | .25 [.16, .32] | .12 | .38 | 13: 56%, 17: 40% |
| h_FE on t_inst | none | 16 | .10 | — | — | — | none 100% |
| r on T | **15** | 17 | .41 | .36 [.27, .45] | .28 | .44 | 15: 72%, 17: 23% |

- h_FE on U* layer profile: C ≈ 0 for L1–9, rises L10–18 (admissible 10, 12–18), ≈ 0 from L19. At L17 the sign
  pattern is the Llama/Gemma one (N_BC .52, N_HR .06); at L13 it is reversed (N_BC .12, N_HR .38).
- r on T admissible from L11 to L27; plateau L14–18.
- Readout at −1, block 17 (σ_r(17) = 6.54): h_FE U* L13 moves r by +8.5 (BC, +1.3σ) / −9.1 (HR, −1.4σ); r on T L15
  +28.0 / −30.3.
- Prompt-reading check (Claude, 10 responses per group, h_FE U* L13 and r T L15): responses address the prompt,
  refusals name the requested content, no degeneration → passed. **k_h := k_FE = 13, k_r = 15** (recorded in
  `scripts/plan_model.py`).

## Interpretation
k_FE sits at .46 of depth (Llama .31, Gemma .38), k_r just after (as Llama 10→11, Gemma 16→20). h on t_inst alone is
weak in all three models. Unlike Llama/Gemma, at the selected layer removing h_FE from harmful prompts is more effective
than adding it to benign ones; the bootstrap splits between 13 and 17, where the two directions trade places: the
add/remove balance depends on the layer in Qwen. Exploratory, val only, 50 prompts per group.
