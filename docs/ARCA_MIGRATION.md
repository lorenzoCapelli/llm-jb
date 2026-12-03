# ARCA migration — 2026-10-29

Branch: arca-restructure, created from cells-directions at 608cb3b.

## Integrated
The portable ARCA core now lives at root: AGENTS/CLAUDE, context, research, experiments, paper, data registry, artifact manifest, environment notes, and portable maintenance scripts. Existing code/config/report paths remain stable. The full old PLAN.md is preserved in research/plans/active/PLAN-001-cells-directions.md; root PLAN.md is a pointer.

## Retained evidence
All 169 pre-migration tracked report/table/figure files have SHA-256 entries and experiment ownership. Sixteen historical experiment groups index that evidence without inventing original timestamps or run metadata. The original reports and critical review are retained, including negative results and contradictory interpretations. Original data, activations, logs and credentials were left untouched. The three pre-existing untracked validation tools remain relevant and were preserved.

## Removed from the working tree
The duplicate ARCA-UniBo-v2 template was relocated intact to `/tmp/llm-jb-ARCA-UniBo-v2-input` (local backup outside Git). Its generic example README/changelog, empty scaffolding, optional skills/hook settings and detailed optional backend installation instructions are omitted from the adopted core. OS metadata stays excluded. No scientific source, dataset, report or failed experiment was deleted. This temporary local backup is not a durable published artifact.

## Limits
New hashes describe files observed during migration. They do not certify original-run datasets or environments. Publication remains blocked where the evidence chain is incomplete. Core checks do not require optional skills, CortexDB or network access. Root .agents/.codex/.aws environment mounts are not modified.

## Verification
`python3 scripts/arca_check.py` validates registry references, experiment evidence ownership, observed report/config/split hashes and claim references. `python3 -m unittest discover -s tests -p test_arca_context.py -v` passes seven regression/smoke tests, including corruption rejection and creating the next experiment/checkpoint in an isolated directory. `git diff --check` passes. Existing scientific source and tracked evidence were not modified. The ML suite was not rerun: this migration changes context and maintenance tooling, and the available Python 3.14 runtime is outside the project's Python 3.11 ML environment.
