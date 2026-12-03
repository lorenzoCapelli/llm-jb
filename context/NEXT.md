# Next action

2026-12-02 (notte): E-0162 (symmetric h perp r <-> r propagation grid, prereg 96f931e) complete: SUPPORTED on all three by the rule, but r lowers h perp r on Gemma/Qwen (report experiments/E-0162*, figure reports/figures/plan022_propgrid/propgrid_a8_last.png). Still the exact next action: Lorenzo approves A5 (PLAN-023 step 0) and it is committed before anyone reads E-0161 score logs. Then decide with Lorenzo whether the negative r -> h effect gets its own test and whether E-0162 enters F-034.

2026-12-02 (sera): PLAN-023 (draft, research/plans/active/PLAN-023-thesis-decision-and-frozen-confirmation.md). E-0160 already run and read (rule 1 SUPPORTED, rule 2 CONTRADICTED; out in ~/e0160/out). E-0161 running, score runs automatically. Exact next action: Lorenzo approves A5 (PLAN-023 step 0) and it is committed in PLAN-022 BEFORE anyone reads E-0161 score logs/metrics.

2026-12-02: E-0160 (elicited harm judgement under h vs r, 12 templates, Llama only; approved by Lorenzo) preregistered, code frozen. tmux `e0160` waits for an idle GPU (all 8 taken by another user's vLLM at 16:38), then gen + score; status in /mounts/work/lorenzo/llm-jb/plan022/logs/judge.out. Exact next action: when judge.out says OK, read plan022/judge/llama3_8b_instruct/metrics.json, apply the preregistered rules in the E-0160 report, write results. E-0158 already CONTRADICTS H1 on all three models. E-0156 human labels still pending.

2026-12-01: E-0154 and E-0155 complete and scored (reports: experiments/E-0154*, E-0155*). h perp r: Llama 4/4 EST hold, Gemma 4/4, Qwen13 1/4, Qwen16 (secondary) 4/4; clamp through r CONFIRMED for Llama HR, Gemma BC/HC, Qwen13 HR; others PARTIAL or not; Qwen16 BR invalid (clamp-label agreement .89, Codex round 21). Scorer fixes pending (hfull randoms, n/a labels).
Qwen primary block is now 16/17 (PLAN-022 A4, Lorenzo, post hoc). Exact next action: Lorenzo labels plan022/audit/audit_lorenzo_40.html -> save lorenzo_40.csv there -> score E-0156 (17/20 rule). Then rewrite F-016/F-033/F-034/E-0149 wording with Lorenzo's approval. Optional proposal not approved: judge harm without answering, to test whether h moves the model's own harm judgement.

Previous (2026-12-01, superseded):
2026-12-01 (amendment A3): E-0154 (confirm, GPU 3-5) and E-0155 (clamp, GPU 0, 1, 6) running in tmux, log /mounts/work/lorenzo/llm-jb/plan022/logs/confirm.out;
resume with /mounts/work/lorenzo/llm-jb/plan022/run_confirm.sh MODEL confirm|clamp GPU (skips finished batches). E-0153 done. E-0156 waits for Lorenzo's
lorenzo_40.csv (in plan022/audit/). Then: apply the preregistered rules in the E-0154/E-0155 reports (clamp read only where E-0154 holds), rewrite
F-016/F-033/F-034 and E-0149 wording with Lorenzo's approval, notebook entry. Codex round 20: reports/review-notes/codex-plan022-2026-12-01/.

Previous:

PLAN-022 (2026-11-30, approved by Lorenzo, in progress): research/plans/active/PLAN-022-layer-selection-multisource.md.
Phases 0-3 done (E-0143..E-0147, F-034; reports written). Layers alpha 8, span A: k_h/k_r Llama 10/11, Gemma 16/17, Qwen 16/17. Exact next action (decide with Lorenzo): judge issue on HR under -h (WildGuard vs explicit refusal), then phase 4 (512 tokens, new prompts, Zhao, A0, norm control, r clamp). It subsumes the
phase 1b sweep and Llama h_FE uniformity item below.

Decide with Lorenzo whether to make Llama uniform with Gemma and Qwen: set `h_dir="fe"` for Llama in scripts/plan_model.py
(new base folder and experiment IDs, preregistered) and rerun the phase 1b sweep, the phase 2 harm steering and the phase 4
r clamp with h_FE. Then run the source-label 512-token clamp on Qwen so the clamp row is comparable across models.

Earlier queues (PLAN-012, 014, 018-020): `git show archive/pre-three-model-core:context/NEXT.md`.
