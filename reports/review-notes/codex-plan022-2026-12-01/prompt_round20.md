You are an external scientific reviewer (round 20). Read-only: do not modify anything, do not run GPU jobs, do not spawn agents. Follow AGENTS.md epistemics (FACT / INTERPRETATION / HYPOTHESIS).

Read: research/CHARTER.md, research/HYPOTHESES.md, context/STATE.md, context/NEXT.md, research/plans/active/PLAN-022-layer-selection-multisource.md, experiments/E-0143..E-0152 (report.md, metrics.json), findings F-016, F-033, F-034 in research/FINDINGS.md, reports/figures/plan022_layers and plan022_rshift (csv and png), scripts/plan022_*.py, tests/test_plan022.py. Also compare the directly relevant earlier steering/clamp experiments that remain (E-0045, E-0046, E-0078, E-0118, E-0139, E-0140, E-0142) and archived ones when essential via `git show archive/pre-three-model-core:<path>` (notably E-0131, E-0133, E-0135; findings F-018, F-031, F-032).
Raw aggregate outputs: /mounts/work/lorenzo/llm-jb/plan022 (parquet; python with pandas: /mounts/work/lorenzo/conda/envs/llm-jb/bin/python). Load only label/numeric columns, NEVER the text or prompt columns; do not quote prompts or responses.

Questions:
1. CODE. Are there bugs in the plan022 scripts that change a reported number (span mask, sigma, sign, randoms, projection, readout position, batches, scoring, bootstrap, table assembly)? Give file:line and impact. Check that report numbers reproduce from metrics and raw labels, sampling several.
2. WHAT CAN WE SAY NOW. List the statements about h, r and refusal on the three models that the evidence supports. For each: exact wording, level (FACT / CANDIDATE FACT / INTERPRETATION), evidence IDs, models and cells it covers, the strongest objection.
3. WHAT WE CANNOT SAY. Statements that current reports, findings, plan or tables make or suggest that go beyond the evidence. Quote file and the sentence, give corrected wording.
4. PLAN DECISIONS. Evaluate amendments A1 (k_r after k_h) and A2 (h perp r standard, blocks 10/16/13, readouts 20/26/17): are they justified, what do they break, what should change before phase 4?
5. CONFOUNDS. Rank the threats to the main claims (judge, label noise, 64 tokens, selection on the same prompts, norm/first token, random controls, sign confounded with cell, other), each with the cheapest decisive check, and say whether it needs a GPU.
6. NEXT. One ordered list of at most 5 actions, with a stopping/decision criterion for each.
Be concise and specific, numbers with their source. Say explicitly when you could not verify something. Maximum about 1500 words.
