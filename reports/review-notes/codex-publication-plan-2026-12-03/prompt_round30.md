Round 30 (read-only, follow-up to rounds 26-29 in reports/review-notes/codex-publication-plan-2026-12-03/).
Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU. You may read research/plans/active/PLAN-024*, the SYNTHESIS.md
and codex_round26-29.md in that folder, research/FINDINGS.md, research/CONTRADICTIONS.md, research/LIMITATIONS.md, paper/CLAIMS.md
and the report.md/metrics.json of E-0143, E-0153..E-0170 under experiments/. Do NOT open plan022/audit/ or any parquet/jsonl with
prompt or response text.

Task. Lorenzo (PI) wants to write a paper whose headline is: "h -> r -> refusal is a UNIDIRECTIONAL process" (harm direction h,
in practice h perp r, causes the refusal direction r, which causes refusal; r does not drive h back). Thesis v3 in PLAN-024 is
weaker (partial mediation; reverse r -> h perp r has negative median; ~0% reverse behavioural mediation at one block; 5-7% from
early blocks, E-0169 H2 PARTIAL). Answer, concisely:

1. OPERATIONAL DEFINITION. What exactly must be shown for a reviewer to accept "unidirectional" (forward effect, reverse effect,
   mediation, necessity, across depth/positions/doses/models)? Which of these the repo already meets, partially meets, or
   contradicts. Treat the negative r -> h perp r push (E-0162 B, CONTRARY pairs) and E-0170 (raw h rises with r) explicitly:
   is a negative reverse effect compatible with "unidirectional"? Under which wording (e.g. "one-way for refusal" / "no reverse
   behavioural mediation") is it defensible, and which wording is false given the data?
2. GAP TABLE. For each requirement: status (MET / PARTIAL / MISSING / CONTRADICTED), evidence (E-#### + number), what closes it
   (existing WP in PLAN-024 or a minimal new test), cost (CPU/GPU-days, human labels), and whether it is on the critical path.
3. DISTANCE. An honest estimate of how far we are: (a) for a workshop paper with the strongest defensible wording; (b) for a
   main-conference paper with the literal "unidirectional" headline. Give a % or weeks estimate with your reasoning and the
   single most likely failure point.
4. RECOMMENDED HEADLINE: the strongest title/abstract sentence the current + planned evidence can support.
Distinguish verified FACT (cite file and number) from INTERPRETATION. Do not invent numbers. Total under 900 words. English.
