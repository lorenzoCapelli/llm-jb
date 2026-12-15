Round 32 (read-only review, follow-up to round 31 in reports/review-notes/codex-publication-plan-2026-12-03/codex_round31.md).
Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU, no edits. You may read: research/plans/active/PLAN-024*,
research/plans/active/PLAN-025-main-conference.md, experiments/E-0171-*/ and experiments/E-0172-*/ (report.md,
metrics.json), scripts/plan025_reserve.py, scripts/plan025_pilot.py, scripts/plan022_mednec*.py, scripts/plan022_behav.py,
src/llm_jb/refusal_cells/sources/*.py, configs/refusal_cells*.yaml, research/FINDINGS.md, research/LIMITATIONS.md, and
reports/E-01xx report.md files. Do NOT open any parquet/jsonl/csv containing prompt or response text, nor plan022/audit/.
E-0172 is running now: do not read /mounts/work/lorenzo/llm-jb/plan025/pilot/*/full/ outputs.

CONTEXT. Lorenzo (PI) wants a main-conference paper. Claude wrote PLAN-025 (extends PLAN-024 with your round-31 gaps),
ran E-0171 (confirmation reserve from the never-pooled D-0002 test split) and preregistered/froze E-0172 (dev pilot:
dose-matched reverse push, windowed r clamp, D-matched and S-matched clamp controls).

NEW CONSTRAINT (Lorenzo, 2026-12-04): "non voglio che usi jailbreaks" — no jailbreaks in the study.

Give a verdict (AGREE / AGREE WITH EDITS / DISAGREE) and concrete fixes for each:
1. Jailbreak constraint. (a) Verify from the source code/configs whether any prompt in the pipeline (pool_b sources,
   D-0003 WJB cells, E-0171 reserve) is an adversarial/jailbreak prompt: WildGuardMix filter on `adversarial`, WildJailbreak
   vanilla only, JailbreakBench "Goal" strings, anything else (PAIR/MAD caches in data/cache?). (b) Is anything in
   PLAN-024/PLAN-025 or in the paper story that relies on jailbreaks (e.g. HC = "harmful complied" cell, Claude's earlier
   suggestion to populate HC with successful jailbreaks)? (c) Does the no-jailbreak constraint weaken the main claim, the
   HC cell, or the C2 premise (h perp r predicts harm at fixed refusal), and how should it be stated (scope sentence)?
   (d) Should sources whose name contains "jailbreak" (vanilla WJB, JBB goals) be kept, renamed in the paper, or dropped?
2. E-0171 reserve. Is the D-0002 test split an acceptable confirmation set given: weak exposure (archived Llama-only
   observational readouts E-0003..E-0012 of test activations, kept and flagged), near-duplicate threshold char-4gram
   cosine .80, family = near-duplicate component, historical cell labels used only for counting? What would a reviewer
   ask? Any leak path Claude missed (e.g. directions or sigma estimated with test rows, WJB D-0004 split)?
3. E-0172 design (as frozen). Are D-match (replay of the applied clamp displacement along random q orthogonal to r, h) and
   S-match (q with equal first-order log-odds sensitivity, gradient summed over tokens on disjoint dev prompts) the right
   controls for "r carries the h perp r effect" vs "r is a strong output lever"? Is matching alpha_r* on mean log-odds
   shift adequate, or must it be on behaviour? Are the freezing rules and the kill/reframe rule sound?
4. Next step. Claude's next item is E-0173 (WP-I): interchange of the h perp r coordinate from a donor with the same
   refusal state and opposite harm (BC <- HC, HR <- BR), and of the r coordinate from a donor with same harm and opposite
   refusal (BC <- BR, HR <- HC), matched on source and length, with random orthogonal coordinate controls. Under the
   no-jailbreak constraint, is this design sound, and what is the minimal version worth running? Should something else come
   first (WP-C comparator, WP-P power, WP-B audit)?
Answer in English, compact, with file:line citations; separate FACT (from files) from INTERPRETATION.
