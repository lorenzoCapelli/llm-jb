# Codex round 26 — review of PLAN-024 v1 (publication closeout), 2026-12-03

Requested by Lorenzo ("facciamo un piano per chiudere tutto e passare a una pubblicazione ... fai una revisione con codex").
Read-only review; files: prompt_round26.md (Claude), codex_round26.md (Codex), round26.log. Outcome: PLAN-024 v2.

## Verdict (Codex, OPINION)
Workshop paper: yes. v1 thesis overstated. Strongest result: a direction that predicts source-label harm at fixed refusal,
orthogonal to r at injection, still moves downstream r; resetting r attenuates the effect on refusal-prefix log-odds.
"Geometric separation does not establish causal independence."

## Accepted corrections (verified by Claude in the files)
- E-0162 reverse branch is not null: B below all randoms in 76/210, 305/378, 45/91 pairs; |B| < A/3 with A > 0 only
  17/210, 27/378, 21/91; t_inst alpha 8 INCONCLUSIVE on Gemma/Qwen (report lines 73-105). "Not vice versa" removed.
- Zhao §3.4 already shows h induces refusal; novelty must be orthogonalised + fixed-refusal + routed through r.
- C4 endpoints validated on sweep pushes, not under push+clamp; no model meets the full-chain rule; Llama PARTIAL.
- H3: keep verdicts, drop the necessity-order inference.
- Split reservation must come before any further calibration; family-level exclusions.
- WP1 rule rewritten: one learned comparator, equal norm primary, dev-only overlap band, margins, no-overlap = INCONCLUSIVE.
- Behavioural language gated on a targeted blind human check (baseline / push / push + r clamp / push + control clamp).

## Moved out of the workshop critical path
Mean-ablation necessity, d_J, second E-0158 annotator, full HARC replication, extended Zhao inversion suite, Joad (related work only).

## Open for Lorenzo (WP0)
Approve thesis; all-three-models headline vs per-model; specificity in title (makes WP-C critical) or not; challenge Zhao §3.5
(needs compact polarity/span check) or related work only; venue and deadline.

## Round 27 (2026-12-03) — why workshop, what a main-conference version needs
Asked by Lorenzo, who reads E-0162 as "h influences r, r does not influence h (or not as expected)". Files: prompt_round27.md,
codex_round27.md. Codex: round 26 was too conservative on upside. Main-conference hypothesis = signed coupling (h perp r
recruits r; r pushes h perp r down with little effect on refusal through that route). Needs: fresh-family confirmation of both
signs at equal norm and low dose; fixed independent harm readout (Delta hp ∝ Delta h - <h,r> Delta r: the fall of hp can be
basis geometry); RMSNorm-matched controls; request-only vs last-token span; learned non-compliance comparator; targeted
patch/rescue of the negative write (Gemma); early r reset with blinded generation labels. Timeline: weeks for confirmation,
1-3 months for specificity + mechanism. Kill: reverse effect vanishes with fixed readout / RMS controls / low dose, or is
reproduced by refusal-effective comparators. Workshop fallback = forward result + clamp.
Claude note: raw h_FE projection is recoverable on CPU from E-0162 proj.npy (h_FE_unit = c r + sqrt(1-c^2) hp per block), a
zero-GPU first go/no-go for the fixed-readout check. Not run yet.

## Round 28 (2026-12-04) — check of the E-0170 correction and thesis v3
Asked by Lorenzo ("chiedi a codex una conferma"). Files: prompt_round28.md, codex_round28.md, round28.log.
Verdict: AGREE WITH EDITS. Geometry correction right (hp(m) ⊥ r(m) per block, scripts/plan022_propgrid.py:49, :94); Codex's
round-27 identity was right, its "basis geometry" inference wrong. Overstatements in thesis v3: "never positive" is false
(12/16/1 CONTRARY pairs in E-0162 primary), Llama is mixed rather than "unchanged", "no role in refusal" holds only at one
start block (E-0168); E-0169 reverse mediation 5-7%, H2 PARTIAL on all three. Proposed replacement wording in codex_round28.md.
Applied 2026-12-04 (approved by Lorenzo) to Tesi v3 in PLAN-024 and to the E-0170 Correction.

## Round 29 (2026-12-04) — reviewer objections to thesis v3
Asked by Lorenzo ("quali obiezioni ci possono fare e perché"). Files: prompt_round29.md, codex_round29.md, round29.log.
12 ranked objections; top 3 for rejection: no untouched-family confirmation (WP-S/WP6), weak harm identification in C2
(length/form, source labels), mediation vs control of refusal expression (late clamp; E-0155 Llama BC random clamp .57/.73).
Claude spot-checked E-0155 (.73, random .57), E-0156 (WildGuard .71 vs .59/.51), E-0153 (length .78-.85; within-length h .73-.90).

## Round 30 (2026-12-04) — what "h -> r -> refusal is unidirectional" needs, and how far we are
Asked by Lorenzo ("cosa manca e quanto siamo lontani dall'obiettivo"). Files: prompt_round30.md, codex_round30.md, round30.log.
Codex: literal "unidirectional" (r leaves h unchanged) is CONTRADICTED on the measured coordinates (E-0162 B reverse medians
-.43/-.54/-.45 SD; E-0170 raw h rises in 147/210, 332/378, 83/91). Defensible: "little reverse behavioural mediation at the
tested start blocks" (E-0168 B2 -1/+1/0%; E-0169 early 7/5/7%, H2 PARTIAL). Gaps: fresh confirmation MISSING (WP-S -> WP6),
forward mediation PARTIAL (late clamp vs random clamp, E-0155 Llama BC .73), reverse equivalence needs a new prespecified
equivalence test. Estimate: workshop 2-4 weeks with GPU access; literal main-conference headline no credible date, a scoped
asymmetry claim 4-12 weeks; likeliest failure = reverse equivalence on Gemma (305/378 below all controls).
Claude note: E-0168 B3m (mean-ablation necessity of r) is NOT_NECESSARY on Llama (.09), INCONCLUSIVE Gemma (.16), NECESSARY
Qwen (.33): the "r -> refusal" link is shown by steering, but necessity of r is model-dependent.

## Round 31 (2026-12-04) — remaining gaps, with the negative reverse effect taken as a finding
POSITION (Lorenzo): r -> h perp r negative is a positive result (r does not feed harm back) and is reported as a finding,
not a gap. Claim: "h perp r -> r -> refusal is one-way FOR REFUSAL". Files: prompt_round31.md, codex_round31.md, round31.log.
Codex verdicts: (a) terminal clamp REAL GAP (early-only vs late-only reset, release + rescue); (b) controls REAL GAP: N1/N2 are
two normalised Gaussian directions (seeds 7001/7003, scripts/plan022_mednec.py), matched on rank and schedule, not on realised
displacement or output sensitivity -> displacement-matched non-degenerate control + learned control matched on refusal-logit
sensitivity; (c) reverse dose mismatch REAL GAP (D push_r .94/.87/.76 vs push_h .51/.51/.45; lower r dose to match);
(d) equivalence REAL GAP (TOST, margin ±5 pp judged refusal proposed, 10% mediated share as sensitivity); (e) mean vs directional
necessity of r NOT A GAP for the intervention claim (report both); (f) fresh families, human labels, C2 construct/provenance.
Estimate: workshop 2-4 weeks, main-conference claim 4-8 weeks if contrasts pass. Order: WP-S + freeze margins/power ->
dev pilot of early reset, matched controls, non-saturating reverse dose -> frozen WP6 with blinded labels.
