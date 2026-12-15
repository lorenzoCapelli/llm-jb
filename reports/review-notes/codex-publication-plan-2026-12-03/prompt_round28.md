Round 28 (read-only, follow-up to rounds 26-27 in reports/review-notes/codex-publication-plan-2026-12-03/).
Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU. You may read report.md/metrics.json files under experiments/
(E-0162, E-0164, E-0166, E-0168, E-0169, E-0170), research/plans/active/PLAN-024*, scripts/plan022_propgrid_rawh.py and the
E-0162 scoring code it imports. Do NOT open plan022/audit/ or any parquet/jsonl with prompt or response text.

Context. In round 27 you proposed a "fixed independent harm readout" check of the E-0162 reverse branch (r push lowers the
h perp r readout, B < 0). Claude ran it as E-0170 (raw h_FE readout) and the rule returned ARTEFACT on all three models.
Lorenzo (PI) then objected that the reasoning was inconsistent: the quantity of interest is how much the part of h that does
NOT belong to r moves. Claude agreed and appended a "Correction" section to the E-0170 report withdrawing the
interpretation: hp(m) = unit(h(m) - c_m r(m)) is orthogonal to r(m), so a shift along r cannot move the hp readout by
construction; the neutral null for "the r push only moves r" is "hp unchanged, raw h up by c_m * d r"; observed raw h rises
by only .71/.64/.95 of c_m * d r because hp falls; hence raw h is the contaminated readout and the E-0162 negative B is a real
shift of the r-orthogonal harm component. On this basis Lorenzo decided thesis v3 in PLAN-024 (section "Tesi v3"):
one-directional pathway h perp r -> r -> refusal; r -> h perp r null (Llama) or negative (Gemma, part of Qwen), never
positive, and not used for refusal (E-0168 B2 ~0%).

We want an independent check that we all agree. Please answer:
1. Is the correction right? Verify the geometry in the code (is hp(m) exactly orthogonal to r(m) at the read block; are r
   and hp unit and computed per block m; anything in standardisation, direct-component subtraction or random controls that
   breaks the argument). Was your own round-27 remark "Delta hp ∝ Delta h - <h,r> Delta r: the fall of hp can be basis
   geometry" correct or not, given this?
2. Are the numbers in the correction and in Tesi v3 faithful to the reports (E-0162 A/B tables and pair counts, E-0168
   B1/B2, E-0169)? Is "never positive" / "null on Llama" an accurate summary?
3. Is Tesi v3, as worded, defensible for a paper? What is the strongest remaining objection specific to the one-directional
   claim (not generic ones like validation-only, which are already in WP6), and does it change the wording?
4. Bottom line: AGREE / AGREE WITH EDITS / DISAGREE, with the exact edits if any.
Mark FACT (file path/line) vs OPINION. Answer in English, concise.
