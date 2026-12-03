# ARCA v2 — Project workflow

ARCA means Agentic Research Context Architecture. This project adopts its portable structure; the supplied UniBo name is a proposed template name, not an institutional endorsement.

Start sessions with AGENTS.md and context/STATE.md + context/NEXT.md. Use context/MAP.md to locate evidence without loading every report. Maintain an active plan for substantial cross-session work.

For a new scientific experiment, create an E-#### record with scripts/new_experiment.py. Fill the question, discriminating prediction, baseline, config, original code revision/dirty state, dataset fingerprint, split, seed policy, environment and metrics before execution. After execution, preserve machine-readable outputs, register artifact hashes and update the report, findings and claim ledger. Do not mark an unexecuted check complete.

Keep FACT, SOURCE CLAIM, HYPOTHESIS, INTERPRETATION and DECISION distinct. Preserve informative failures and counterevidence. A retrospective evidence index is not a replication. Publishable quantitative claims must trace through paper/CLAIMS.md → research/FINDINGS.md → experiment record → metric/config/code/data/artifact provenance. Missing fields block publication; do not invent values.

Use shared prompt-level splits, within-source and length controls, baseline comparability and leakage checks appropriate to each experiment. Follow the critical review's requirements for label validation, independent harm readouts, source transfer, uncertainty and model/layer coverage.

Keep prompts/responses, secrets, large activations and local runtime files out of Git. Register evidence pointers and hashes without exposing content. No memory backend or automatic hooks are configured. Optional future skills should be focused and justified by repeated needs.

Before a meaningful handoff, update STATE/NEXT and the lab notebook. NEXT should start with one executable action. Run `python3 scripts/arca_check.py` to check repository evidence consistency; this does not reproduce scientific results. `scripts/session_checkpoint.py` writes a local ignored snapshot.
