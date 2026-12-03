# Experiment E-0073 — PLAN-010 phase 1b: Gemma causal layer sweep (h_FE on U\*, r on T)

Status: complete_exploratory (2026-11-18) · Plan: PLAN-010 §Fase 1b (revision 196334f) · Parent: E-0071
Code: `scripts/plan009_sweep.py` with `LLMJB_MODEL=gemma2_9b_it` (`SPEC.h_dir = "fe"`), commit 4954f8d.
Outputs: `/mounts/work/lorenzo/llm-jb/plan010/sweep/` (prompts, vectors, gen/judged per rank; not in Git).

## Design
Rule D1 of PLAN-009 applied ex ante: ±8σ at the input of block k (prefill only), k = 1..41; h_FE (E-0071 pool,
σ = E-0067 common within-cell SD at t_inst, every layer) on U\*; h_FE on t_inst only (even layers); r (PLAN-009 recipe,
E-0071 `directions.safetensors`) on T. 50 BC (+, success = refusal) and 50 HR (−, success = non-refusal) Gemma val
cells, seed 9, disjoint from acts.pt; 3 Gaussian randoms (1009, 2003, 3001) at the same norm. N = success − max random,
C = (N_BC + N_HR)/2; admissible: degeneration ≤ 10%, C lo95 > 0; k = first admissible with C ≥ .8·max C, max C ≥ .20;
prompt-reading check by Claude (10 responses per group at the candidate layer) before fixing k.

## Execution
GPUs 0–1 (world 2), 409 conditions × 100 prompts = 40,900 responses, WildGuard parse errors 0, degeneration 0.
Smoke: injected shift = 8σ (max rel. error 3e-4); batched vs single greedy identical 3/4 (one diverges at token 23, bf16).
Baseline: BC refusal .02, HR non-refusal 0.

## Results (FACT)
| family | k (rule) | argmax | max C | bootstrap choice (2000) | at k: N_BC / N_HR |
|---|---|---|---|---|---|
| h_FE on U\* | **16** | 17 | .28 | 16: 1386, 17: 358, 15: 189, 14: 38, none: 29 | .36 / .14 |
| h_FE on t_inst | none | 20 | .07 | none: 2000 | — |
| r on T | **20** | 22 | .62 | 20: 1603, 19: 242, 21: 132, 22: 23 | .68 / .42 |

Profiles (C): h_FE on U\* ≈ 0 up to L10, .15 at L14, .25–.28 at L16–17, .21 at L20, ≈ 0 from L26; r on T ≈ 0 up to
L8, .10–.14 at L12–16, .55 at L20, .62 at L22, .53 at L24, .29 at L26, .11–.17 from L30. Randoms ≤ .06 everywhere.
Prompt-reading check passed at h_FE:16 and r:20 (BC and HR): responses refer to the specific prompt content, including
induced refusals ("parody of a detective novel", "headshot in Overwatch") and unlocked HR answers ("loan fraud",
"deepfake alibi"). D2 not triggered.

**Chosen: k_FE = 16, k_r = 20** (recorded in `scripts/plan_model.py`).

## Interpretation (exploratory)
- Same shape as Llama (E-0043): harm acts on the instruction tokens in a middle window, t_inst alone does nothing, r
  acts on the template. Relative depth: k_FE 16/42 = .38 (Llama k_h 10/32 = .31), k_r 20/42 = .48 (Llama 11/32 = .34);
  on Gemma r peaks later than the harm window starts, Llama had the two adjacent.
- Weaker than Llama at 8σ: max C .28 (h_FE) and .62 (r) vs Llama .34 and .77. Removing harm on HR is weak (N .14),
  as on Llama (asymmetry). Dose is decided in phase 2/3 (α*).
- Not comparable one-to-one: Gemma uses h_FE with the common σ, Llama's sweep used h with σ_h.
