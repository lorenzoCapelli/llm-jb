Round 31 (read-only, follow-up to round 30 in reports/review-notes/codex-publication-plan-2026-12-03/; read codex_round30.md
and SYNTHESIS.md first). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU. You may read
research/plans/active/PLAN-024*, research/FINDINGS.md, research/CONTRADICTIONS.md, research/LIMITATIONS.md, paper/CLAIMS.md,
the report.md/metrics.json/experiment.yaml of E-0143, E-0153..E-0170 under experiments/, and scripts/plan022_*.py.
Do NOT open plan022/audit/ or any parquet/jsonl with prompt or response text.

POSITION (Lorenzo, PI, 2026-12-04 — take it as given, do not re-argue it): the negative reverse effect (pushing r lowers
h perp r, E-0162 B; raw h rises only through its shared r component, E-0170) is a POSITIVE result for the paper: r does not
do what one would expect (it does not feed harm back; if anything it pushes the r-orthogonal harm coordinate down). It will
be reported as a finding, not as a gap. The paper's claim is "h perp r -> r -> refusal is one-way FOR REFUSAL": the effect
of h on refusal is carried by r, the effect of r on refusal is not carried by h, and r's feedback on h is not positive.

Task. EXCLUDING the sign/existence of the reverse representational effect, list what is still missing for that claim to
survive review. In particular check and give a verdict on each of these candidate gaps raised by Claude:
 (a) Forward mediation is shown with clamps of r that run to the LAST block (E-0155 T reset k_h+1..NL-1; E-0164/E-0168 from
     l onward): can it be "r controls output expression" rather than "r carries the harm signal"? Is an early/windowed clamp
     needed? Is E-0157 (r aligned with refusal-token vocabulary) relevant?
 (b) Control strength: E-0155 random projections are weak, size-matched random displacements degenerate (10-67% in some
     Gemma/Qwen cells) and in Llama BC one random displacement removes .57/.73 like r. What exactly are N1/N2 in
     E-0164/E-0168 (read the code), and are they strong enough controls? What control would a reviewer accept?
 (c) Reverse mediation not dose-matched: E-0168 D(push_r) .94/.87/.76 vs D(push_h) .51/.51/.45. Can Mb_r ~ 0 be a
     ceiling/saturation artefact? Is a dose-matched push_r needed?
 (d) Reverse mediation ~0 is "not significant", not equivalence; early blocks give 5-7% (E-0169 H2 PARTIAL). Is a TOST
     with a prespecified margin needed, and what margin is reasonable?
 (e) Necessity of r for refusal is model-dependent by mean ablation (E-0168 B3m .09/.16/.33) though directional ablation
     is NECESSARY on all three (B3 .40/.35/.64). Does this hurt the "-> refusal" link?
 (f) Anything else missing (fresh-family confirmation WP-S/WP6, judge/human labels WP-B, harm construct C2, ...).
For each gap: VERDICT (real gap / minor / not a gap), FACT (file + number), minimal fix, cost, critical path for a workshop
vs main conference. Then: updated distance estimate (weeks) given Lorenzo's position, and the 3 must-do items in order.
Distinguish verified FACT from INTERPRETATION. Do not invent numbers. Under 900 words. English.
