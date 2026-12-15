Round 36 (read-only, opinion). Asked by Lorenzo: "given these observations, is there any other experiment or thing we
should do?" Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU, no edits, no new runs.
Target: ACL 2027 via ARR, deadline 4 Jan 2027 (today 8 Dec 2026). Lorenzo is the only human annotator available.

Read (only what you need):
- Draft manuscript: "Report (18).pdf" (9 pages, first draft; text via pdftotext).
- paper/CLAIMS.md, paper/STATUS.md, paper/README.md; context/STATE.md, context/NEXT.md.
- experiments/E-0177-*/report.md (frozen confirmation C2-C5 on the held-out reserve, three models).
- experiments/E-0181-*/report.md (C3 net of direct geometric term), E-0183-*/report.md (C2 by source; C2 drops to
  .52-.78 on the reserve without WildJailbreak), E-0184-*/report.md (NEW today: h perp r refit without any WJB row;
  C3/C4 SURVIVE on all three on 400 dev prompts, forward share .63-.74, C5 <= .08), E-0176-*/report.md and
  /mounts/work/lorenzo/llm-jb/plan026/specbehav/gemma2_9b_it/kc19/full/metrics.json (benign non-compliance comparator
  phase 3: INCONCLUSIVE, DOSE_NOT_MATCHED; at alpha 24 behavioural effect .43/.38/.48 but r shift beyond random
  -0.09 to -0.13; results not yet written in the report), E-0178 (PLAN-027, Qwen, LOCAL_R_SENSITIVITY_ONLY).
- Reviews already done today: reports/review-notes/draft-review-2026-12-08/REVIEW.md, venue-fit-2026-12-08/REVIEW.md,
  paper-readiness-2026-12-07/REVIEW.md; Codex rounds 34-35 (codex-publishability-2026-12-07, codex-reverse-mechanism-2026-12-06).
- experiments/REGISTRY.csv for E-0185 (created by another session today; check what it is).

Claude's current list of what is missing (critique it, do not just agree):
1. Manuscript revision (draft exists; draft-review lists wording overclaims: "models compute refusal partly from harm",
   "reverse experiment rules this out").
2. Blinded human audit (WP-B) of 40-60 E-0177 replies, condition-stratified, to validate WildGuard under steering.
3. Related work verified on primary sources (Zhao, Wu, Pan, Joad, Arditi, HARC).
4. Write E-0176 phase 3 into its report; specificity stays a limitation.
5. Remaining provenance checks; per-source C2 table; E-0181 and E-0184 in the appendix; fix mislabel
   scripts/plot_plan022_talk.py:725 (WildGuardMix is vanilla only).
6. No new experiments unless the audit surprises.

Answer, in English, compact, with file:line citations, FACT vs INTERPRETATION separated:
1. Does E-0184 actually close the "WJB-style direction" objection? Check design flaws (sigma_h rescaling and dose
   differences between arms; r unchanged and itself fit with WJB; dev prompts include WJB prompts; one seed; no Holm).
   Is a further control needed (e.g. matching behavioural dose between arms, or refitting r without WJB too)?
2. The strongest remaining reviewer objection after E-0184 (the draft-review says: the downstream reset may act on a
   shared output mechanism). Is there a small, feasible (<= 2 GPU-days, before ~20 Dec) experiment that would materially
   reduce it, or is wording the right answer? Consider e.g. reset at a single block/early window only, reading r at
   the window end, a "natural" interchange from spontaneous HC/BC donors on one model, a dose-matched benign
   non-compliance comparator, or a clamp of a sensitivity-matched direction.
3. Anything in E-0176 phase 3 (c pushes refusal at alpha 24 without moving r beyond random) that the paper should use
   (e.g. as evidence that not every refusal-inducing direction goes through r)? Is it valid to report given the
   INCONCLUSIVE verdict?
4. Any issue in the human-audit plan (sample size, stratification, blinding, what agreement level would change claims)?
5. Ranked list: what to do before 4 Jan (with time estimates), and what to explicitly not do.
Give an overall verdict: AGREE / AGREE WITH EDITS / DISAGREE with Claude's list.
