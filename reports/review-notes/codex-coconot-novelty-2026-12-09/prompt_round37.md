Round 37 (read-only opinion; no edits, no GPU). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb.
You may read: experiments/E-0174-*/, E-0175-*/, E-0176-*/, E-0177-*/, E-0186-*/, E-0187-*/, E-0188-*/ (report.md,
metrics*.json, coupling*.json), research/FINDINGS.md, paper/CLAIMS.md, research/plans/active/PLAN-026*,
reports/review-notes/codex-e0186-2026-12-08/codex_round35.md (your earlier review of E-0186). Do NOT open any
parquet/jsonl/csv with prompt or response text.

CONTEXT. Target ACL 2027 (ARR). Core claims (E-0177, held-out, three models): pushing h perp r (harm direction orthogonal
to the refusal direction r) shifts downstream r beyond equal-norm randoms; resetting r attenuates its refusal effect beyond
displacement-matched controls; reverse share small. CoCoNot comparator c perp r (benign non-compliance, same recipe):
at h's block and equal norm, c's net downstream r shift is .07 (Gemma pilot) / .21 (Llama) / .24 (Qwen) of h's
(E-0186 primary C_BELOW_HALF_H, preregistered conjunction met); at equal norm c moves r no more than random directions;
c is a weak, one-sided behavioural lever; per unit of behavioural effect its r shift and clamp share are similar to h's
(lambda ~1, descriptive); matched behavioural dose never reached (DOSE_NOT_MATCHED, E-0175/E-0176/E-0186). E-0188: on
Qwen the first-block conversion is c-specific (confirmed), on Llama not (CONVERSION_SHARED).

QUESTION from the PI (Lorenzo), verbatim in spirit: "This is not a negative result: we found another direction (c) that
also acts on r, and saw it is not as strong as h. Can this be considered a novelty?"
Claude (other agent) answered: (1) "c also acts on r" is not supported, since at equal norm c does not exceed random
directions; (2) "c's induced refusal passes through r" is expected from prior work (single refusal direction), not novel;
(3) the value of CoCoNot is as a specificity control that turns "h perp r drives r" into "harm information drives r",
pre-empting the "any refusal-related feature would do" objection; (4) it must be stated as "h perp r is a much more
effective input to r than a refusal-related, harm-unrelated direction", not as "h and c use different routes", because
strength vs route is unresolved (lambda ~1, no dose overlap).

TASK. Give your own independent opinion as a fair but demanding ACL reviewer and as a co-author. Specifically:
(a) Is the PI's framing ("another direction acting on r, weaker than h") defensible? Which parts yes, which no, with
file:line evidence.
(b) Do you agree with each of Claude's points (1)-(4)? Where do you disagree or would refine?
(c) Is there a genuine novelty contribution in the CoCoNot results, relative to prior work on separating harmfulness and
refusal (e.g. Zhao et al. 2025; Pan et al. ICML 2025) and to multi-direction refusal work? Be explicit about what is
known vs what you are unsure of in the literature.
(d) Propose the single best sentence for the paper (English) and the main limitation sentence.
Label FACT / INTERPRETATION. Be concise (<= 700 words).
