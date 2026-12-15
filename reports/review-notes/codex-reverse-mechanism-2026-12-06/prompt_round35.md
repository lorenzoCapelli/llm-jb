Round 35 (read-only, opinion). Asked by Lorenzo: "with the results we have, can we attempt a submission, or must we first
explain why h perp r goes down when r is pushed? If it is not necessary, I would study it in a separate paper."
Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU, no edits, no new runs. Round 34 (same folder) asks the
mechanism question separately; here answer only the submission question.
Target: ACL 2027 main via ARR, deadline 4 Jan 2027 (today 6 Dec 2026).
Read: paper/PROPOSAL.md (thesis, claims C1-C6, critical path section 7, rewordings section 8),
research/plans/active/PLAN-025-main-conference.md, research/plans/active/PLAN-026-specificity-and-reverse-behaviour.md,
experiments/E-0162-*, E-0170-* (incl. Correction), E-0168-*, E-0172-*, E-0173-*, E-0174-*, E-0175-* report.md,
reports/review-notes/codex-paper-proposal-2026-12-05/codex_round33.md, reports/review-notes/codex-publication-plan-2026-12-03/codex_round29.md.
Do NOT open parquet/jsonl/csv with prompt or response text, nor plan022/audit/. E-0173 Gemma and E-0175 are still running.

New since round 33 (FACT, provisional): E-0173 (512-token replies, WildGuard, dose-matched r push, D-matched control):
Qwen alpha_beh 2, dose matched, reverse attenuation minus D .020 90% CI [.002,.039] -> EQUIVALENT_TO_ZERO; Llama alpha_beh 2,
dose NOT matched (.59 vs .51), .004 [-.008,.017] -> EQUIVALENT (DOSE_NOT_MATCHED), but .033/.057/.027 (CI > 0) at alpha 1/3/4.
Forward anchor (r clamp under h perp r push) .56 Llama / .66 Qwen. E-0174: comparator c passes gate; h perp r also separates
benign non-compliance (AUROC .80-.85).

Questions:
1. Is the negative representational r -> h perp r effect (E-0162, E-0170) a blocker for submission, or can it be reported
   as an observed, unexplained effect (main text or appendix) with the mechanism left to future work? What minimum, if any,
   must be done about it for this paper (e.g. one cheap CPU check), and what reviewer objection would it pre-empt?
2. Is it a reasonable separate paper? What would make it one?
3. Given 4 weeks, rank what actually stands between the current evidence and a credible ACL main submission (and a
   workshop/Findings fallback). Is ACL main realistic? Give your probability-style judgement as OPINION.
Label FACT / INTERPRETATION / OPINION. Be concise (<= 700 words).
