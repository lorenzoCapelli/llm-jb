Round 26 (read-only REVIEW of a publication plan). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No code to run, no GPU.
Read: research/plans/active/PLAN-024-publication-closeout.md (the plan under review), PLAN-022*.md, PLAN-023*.md,
experiments/E-0153..E-0166 report.md, research/FINDINGS.md (F-016, F-033, F-034), paper/CLAIMS.md, research/CONTRADICTIONS.md,
research/literature/EVIDENCE_MATRIX.md, reports/review-notes/codex-judgement-direction-2026-12-03/SYNTHESIS.md.
Do NOT open plan022/audit/ or any parquet/json/jsonl that contains prompt or response text.

## Context
Lorenzo (PI) asked whether we have a paper. Claude's view: yes, if we commit to ONE thesis and close specific gaps. The thesis
proposed in PLAN-024: source-label harm direction is not causally "separately encoded" from refusal (contra Zhao et al.):
C1 single-source h is form-dominated; C2 h perp r separates harm at fixed refusal; C3 directed coupling h -> r, not r -> h perp r
(E-0162); C4 h's refusal effect is largely mediated by r (E-0155, E-0164/E-0166); C5 (secondary) h is not consistently an
elicited harm judgement (E-0160/E-0161, Qwen opposite). Everything so far is exploratory on validation prompts, with post hoc
amendments A1, A2, A4.

## What I want from you (be blunt; rank by severity)
1. Is the thesis worth a paper (workshop? main conference?) given the closest prior work (Zhao et al. "harmfulness and refusal
   encoded separately", HARC, Arditi single refusal direction)? What is the single strongest claim, and which claims would you cut?
2. Is WP1 (specificity: non-harm comparison directions through the same E-0162/E-0164 pipeline) the right decisive test? Is
   the proposed rule well posed (doses in own sigma AND equal norm; "comparison directions with behavioural effect of the same
   order")? Which comparison directions would a reviewer accept, and which are trivially beatable or ill-defined?
3. Check C3 in E-0162 against the report: is the ORDERED rule and the "minus direct geometric component, minus max of 3 randoms"
   construction sound? Any way the h -> r asymmetry is an artefact (units SD of r vs SD of hp; hp re-estimated per block;
   orthogonalisation making r -> hp small by construction at m = l+1; r direction being near the unembedding of refusal tokens)?
4. C4: is the mediation claim defensible with first-token/two-token log-odds endpoints, and what must be said about Llama
   (PARTIAL) and H3 (uninformative)?
5. Missing threats a reviewer would raise that PLAN-024 does not address (e.g. validation-only, label noise of source labels,
   single prompt format/system turn, steering vs natural computation, multiplicity, 8-sigma doses).
6. Is the frozen confirmation (WP6) correctly scoped and ordered? Minimum set of primary contrasts? Power/size?
7. What to cut or move to "out of scope" to reach a submission fastest without losing defensibility. Propose a concrete order.
Answer in English, structured by these 7 points, then a short list of concrete edits to PLAN-024. Mark FACT (checked in a file,
with path) vs OPINION.
