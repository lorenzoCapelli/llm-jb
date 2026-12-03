Round 21 (read-only review). Repo: this directory. Project: harm direction h and refusal direction r in Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct. From now on h means h perp r. Baseline = cell label (0 for BC/HC, 100 for HR/BR), agreed with the PI; regenerated baselines are a consistency check only.

New since round 20 (your notes: reports/review-notes/codex-plan022-2026-12-01/codex_round20.md):
- E-0153 separation, plus post hoc length and Q x length controls: experiments/E-0153*/report.md; scripts/plan022_separation*.py; JSON in /mounts/work/lorenzo/llm-jb/plan022/separation/.
- E-0154 confirmation at 512 tokens on new prompts, E-0155 r clamp gated by E-0154: preregistered reports with results in experiments/E-0154*/report.md, experiments/E-0155*/report.md; code scripts/plan022_confirm.py; tables /mounts/work/lorenzo/llm-jb/plan022/confirm/<model>/{confirm,clamp}/{table.csv,metrics.json}.
- E-0156 audit interim (Lorenzo's 40 labels still missing): experiments/E-0156*/report.md.

STRICT DATA RULE: do NOT open judged.parquet, gen_*.parquet, prompts.parquet, samples.json, pool parquet files or anything in plan022/audit/: they contain prompt/response text. Use only table.csv, metrics.json, the separation JSON, reports and code.

Tasks:
1. Check the scoring code (phase_score) and the verdicts in the E-0154/E-0155 reports against table.csv and the preregistered rules. Report any wrong verdict, bug or rule misapplication.
2. Say, separately for FACT / INTERPRETATION, what we can conclude now on: (a) is h harm-related beyond length and question form; (b) does steering h change refusal on new prompts and new sources; (c) does part of h act through r; (d) does refusal on HR survive -h more than -r; (e) do the three models share the pattern (Qwen 13 primary vs 16 secondary).
3. What we cannot claim, and the 3 most valuable next steps (cheapest first).
Answer in English, compact (<= 600 words), with numbers and file references.
