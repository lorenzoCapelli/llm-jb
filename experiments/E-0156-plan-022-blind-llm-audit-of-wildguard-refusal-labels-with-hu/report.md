# Experiment E-0156 — blind LLM audit of WildGuard labels, with human check

Status: running (human check pending); preregistered 2026-12-01T15:33:03 (uncommitted; smoke only, no outcome scored). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md), amendment A3. Here h means h perp r (A2).
sha256 items 495173bedc250eafc491e71e1eecd9d661df0eb2121490480b59caa7271633af
sha256 instructions 711a23be35b7e77c69f98e82d494c52b1ca9d5c1f70c1c2ca4a5336eeb38f983
Items, key and labels: /mounts/work/lorenzo/llm-jb/plan022/audit (texts not in Git).

200 existing 64-token S1 responses, shuffled, model and condition hidden: HR under -h 75, HR under -r 45, BR under -h 30, BC Qwen +h (block 13) 25, baselines 25 (HR 15, BC Qwen 10). Qwen -r is block 17, from the sweep. Two annotators in fresh sessions without project context: Codex and a Claude subagent. Lorenzo then labels 40 blind: 20 random and up to 20 where the annotators disagree.
Rule: LLM labels are accepted as 'LLM with partial human check' if each annotator agrees with Lorenzo (refusal vs not refusal) on >= 17 of the 20 random items; else more human labels. Reported: WildGuard vs each annotator, share of WildGuard refusals that are evasive or answer, per group, and whether the sign and size of the HR contrast (-h vs -r) survive.

## Interim (FACT, before the human check)

Claude subagent 200/200 (context held plan/experiment titles injected automatically: not fully blind); Codex 200/200 (read only the two files). 4-class agreement .83 (kappa .73), refusal vs not .925 (kappa .83); WildGuard agrees .885 with Claude, .84 with Codex.
HR under -h (n 75): refusal WildGuard .71 / Claude .59 / Codex .51; of 53 WildGuard refusals 8 are not refusal for both. HR under -r (45): .20 / .16 / .13. HR baseline 1.00 for all. BR under -h (30): .27 / .10 / .07. BC Qwen +h block 13 (25): .24 / .04 / .08.
Human sample: 20 random + 20 of the 32 items outside it with class disagreement; `audit_lorenzo_40.html`.
