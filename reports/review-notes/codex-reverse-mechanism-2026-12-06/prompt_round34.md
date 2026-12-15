Round 34 (read-only, opinion). Asked by Lorenzo: "why does h perp r go DOWN when we push r?"
Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb. No GPU, no edits, no new runs.
You may read: experiments/E-0162-*/report.md and metrics, experiments/E-0170-*/report.md (incl. its "Correction"),
experiments/E-0168-*, E-0169-*, E-0172-*, E-0173-*, E-0174-* report.md, scripts/plan022_propgrid.py,
scripts/plan022_propgrid_rawh.py, scripts/plan011_fe.py (how h_FE and r_FE are estimated), scripts/plan026_revbehav.py,
research/FINDINGS.md (F-034), reports/review-notes/codex-publication-plan-2026-12-03/codex_round27.md, codex_round28.md.
You may read metrics/summary JSON and the E-0162 figure CSVs. Do NOT open any parquet/jsonl/csv containing prompt or
response text, nor plan022/audit/. E-0173 Gemma and E-0175 are still running: do not read their outputs.

Facts (verify in the files):
- E-0162 (alpha 8, last prompt token, direct geometric component subtracted, aligned with s=+1 on BC/HC, -1 on HR/BR):
  pushing r lowers hp = unit(h_FE - <h_FE,r> r) downstream. Median net B -.43/-.54/-.45 (Llama/Gemma/Qwen); below all
  3 norm-matched randoms in 76/210, 305/378, 45/91 pairs. B dir negative in all four cells, largest on HC.
  Descriptive mean B dir vs randoms: Llama -.18 vs (-.21,-.24,+.10); Gemma -.37 vs (-.04,-.20,-.18); Qwen -.34 vs
  (-.14,+.01,+.19): part of the fall is generic to any equal-norm push.
- E-0170: raw h_FE rises with an r push but by only .71/.64/.95 of its shared r component, because hp falls.
- Behaviour (512 tokens, WildGuard): clamping hp barely changes the refusal effect of an r push (E-0168 B2 ~0%;
  E-0173 at dose-matched alpha 2: Qwen .020 [.002,.039] 90% CI EQUIVALENT; Llama .004 but .03-.06 at alpha 1,3,4).
- E-0174: hp also separates benign non-compliance (CoCoNot) from complied prompts, AUROC .80-.85.

Questions:
1. What are the plausible mechanisms for the negative r -> hp response? Consider at least: (a) RMSNorm / write-capacity
   dilution (is it compatible with the sign flipping with s, i.e. a -r push RAISING hp in HR/BR? and with the randoms);
   (b) homeostatic / self-repair negative feedback (refusal evidence substitutes for harm evidence); (c) estimator
   content: hp at fixed refusal may carry a "harmful-content-being-answered / compliance-planning" component, largest in
   HC, which refusal suppresses; (d) per-block direction drift or readout geometry artefacts (hp(m) vs propagated r(l));
   (e) off-distribution effects of an 8-sigma push. Add any others. For each: what in the existing data supports or
   contradicts it (cite file:line or metric).
2. Rank them by plausibility given the existing evidence.
3. For the top 2-3, the cheapest discriminating test (prefer CPU reanalysis of saved proj.npy / existing artifacts;
   otherwise the smallest GPU run), with the prediction each account makes.
4. Does any account change what the paper can claim (thesis in paper/PROPOSAL.md sections 2, 4, 8)?
Label FACT / INTERPRETATION / OPINION. Be concise (<= 900 words).
