Round 27 (read-only, follow-up to your round 26 review: reports/review-notes/codex-publication-plan-2026-12-03/codex_round26.md).
Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No code to run, no GPU. Same reading permissions as round 26
(experiments/E-0143..E-0166 report.md, research/plans/active/PLAN-022*, PLAN-023*, PLAN-024*, research/FINDINGS.md,
research/CONTRADICTIONS.md, research/literature/). Do NOT open plan022/audit/ or any parquet/json/jsonl with prompt or response text.

Lorenzo (PI) disagrees with "workshop paper" and asks you directly, in his words: "Why do you think it is a workshop paper?
What is missing for it to be a valid main-conference paper? It seemed to me we had started to get interesting answers:
h influences r, but r does not influence h, or does not influence it in the way we expect."

Please answer him directly and concretely:
1. Exactly why workshop and not main conference (ICML/NeurIPS/ICLR, ACL/EMNLP) today. Separate (a) what the evidence is
   missing (validation-only, post hoc choices, endpoint, controls) from (b) what the contribution/novelty is missing relative to
   Zhao, HARC, Arditi, Joad. Which of these are fixable in weeks vs months?
2. Take Lorenzo's reading of E-0162 seriously: h perp r pushes r up (A > 0) while r pushes h perp r DOWN (B < 0 beyond
   randoms on most Gemma pairs and part of Qwen; Llama closer to null). Is this asymmetric/signed coupling ("h feeds r; r
   suppresses the residual harm feature") a potentially main-conference result? What would it take to establish it as a
   real mechanism rather than an artefact (units, re-estimated per-block directions, orthogonalisation, layer-norm, dose,
   span A including the last token)? Propose the minimal set of experiments, with the controls a reviewer would demand, and
   say what result would make it a headline vs what result would kill it.
3. Give a concrete main-conference version of the paper: title-level claim, 3-4 contributions, the experiments that must exist
   for each, and a realistic ordering. Also say what you would keep as the workshop fallback if the main-conference
   experiments fail.
4. Where you think Lorenzo is right and where you think he is over-reading the data. Be blunt but fair.
Mark FACT (with file path/line) vs OPINION. Answer in English.
