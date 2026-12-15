Round 35 (read-only adversarial review of a preregistered experiment, before its full run).
Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU, no edits. You may read: experiments/E-0186-*/report.md
(the preregistration under review), experiments/E-0174-*/, E-0175-*/, E-0176-*/, E-0177-*/ (report.md, metrics.json),
scripts/plan026_specbehav.py, scripts/plan026_comparator.py, scripts/e0186_coupling.py, scripts/plan025_pilot.py,
scripts/plan026_revbehav.py, research/plans/active/PLAN-026*, paper/CLAIMS.md, research/FINDINGS.md, and
/mounts/work/lorenzo/llm-jb/plan026/specbehav/gemma2_9b_it/{full,kc19/full}/metrics.json and
/mounts/work/lorenzo/llm-jb/plan026/specbehav/gemma2_9b_it/full/coupling.json. Do NOT open any parquet/jsonl/csv with
prompt or response text. Do NOT read /mounts/work/lorenzo/llm-jb/plan026/specbehav/{llama3_8b_instruct,qwen25_7b_instruct_nosys}/
(smoke/full running).

CONTEXT. Target: ACL 2027 main. Paper claims P-009..P-011 (E-0177): pushing h perp r (harm-label direction, orthogonal
to r at injection) shifts downstream r more than random directions; resetting r attenuates its WildGuard refusal effect
beyond displacement-matched controls; reverse share < .25 of forward. Main reviewer objection: the r reset may act on a
shared refusal output mechanism, so nothing harm-specific is shown. Gemma pilots (E-0175 at h's block 16, E-0176 phase 3
at c's own block 19) with a benign non-compliance comparator c perp r (CoCoNot, same FE recipe, E-0174) suggest: clamp
attenuation share for c ~.4-.5 vs ~.6 for h (mediation not very specific); at equal norm and block c moves r much less
(kappa .068); per unit of behavioural effect, inconclusive at block 16 (lambda .55 [.41,.76]) and roughly equal at block 19.
E-0186 runs the frozen E-0175 pipeline on Llama (block 11) and Qwen (block 16) with a new primary (kappa, equal-norm
coupling ratio) and secondary (lambda, coupling per unit of behavioural effect).

TASK. Act as a hostile but fair ACL/ICML reviewer. List the strongest objections to E-0186 as a test of
"coupling to r is specific to the harm direction", ranked by severity. For each: what exactly is wrong (cite file:line),
whether it can be fixed before the full run (rule/design change), after (analysis), or only by a new experiment, and
the minimal fix. Cover at least: fairness of the comparison (block chosen for h; sigma_h norm scale; c's estimation set
size and quality; c vs cc), the choice of kappa as primary given the lambda/E-0176 evidence, readout location (last
prompt token, last block) and whether it measures "recruitment" vs a geometric artefact, circularity (dev prompts used
to select block/directions), multiplicity and per-model vs pooled statements, single comparator (one semantic
category), whether a positive result would actually answer the shared-output-mechanism objection, and what the paper
may say under each outcome. End with a verdict (PROCEED AS IS / PROCEED WITH EDITS / STOP AND REDESIGN) and the list of
edits that must be made before the full run. Answer in English, compact; separate FACT (from files) from
INTERPRETATION.
