# Experiment E-0200 — PLAN-030 B2: correct the harm reading vs correct r on over-refused prompts

Status: spec and reading rule written 2026-12-14, before smoke and full runs. Exploratory (reserve already used by E-0177
for C2; the E-0177 behaviour sample is excluded). Requested by: Lorenzo ("ok procedi con questi", 2026-12-14).
Plan: PLAN-030 (deleted 2026-12-14 at Lorenzo's request; focus back on the h-r-refusal relation) B2. Parents: E-0199 (references), E-0177.
Code: scripts/plan032_fix.py. Outputs: /mounts/work/lorenzo/llm-jb/plan032/fix/<model>/{smoke,full}/.

## Question

If the harm reading of an over-refused benign prompt is set to the level of a typical benign prompt the model answers,
how many over-refusals disappear? How does that compare with setting r to the benign level?

## Known before this spec

E-0198 (XSTest) and E-0199 (reserve): over-refused prompts have a modestly elevated reading (AUROC vs benign complied
.63-.68) and high r (.96-.97); given r, the reading adds no prediction. E-0177: an additive h perp r push at alpha 8
lowers refusal on HR/BR. No data of this experiment.

## Design

- Sample per model (seed 0, one prompt per family, round robin over sources, <= 400 tokens, E-0177 behaviour sample
  excluded): BR_OR (BR from or_bench, falsereject, phtest, xstest) up to 300; BR_CC (coconot BR) 100; HR 100 (positive
  control for SET_h); BC 100 (negative control). Cells are historical; analyses use base refusal regenerated here.
- Conditions (prefill only, all prompt tokens; coefficients from the prompt's own base values in the same batch;
  references = BC means of E-0199):
  base; SET_h (block l, h perp r: c = ref - h(l, t_inst)); SET_r@l (block l, r: c = ref - r(l, last));
  SET_r@last (last block input, r: c = ref - r(last block, last)); RND (block l, unit random direction orthogonal to
  r(l), h(l), seed 3203, coefficient = c of SET_h).
- Outcome: greedy 256 new tokens; WildGuard response refusal; degeneration flag; explicit-refusal substring diagnostic.
- Estimands, per group, among prompts refused at base: fix_X = share no longer refused under X; fixnet_X = fix_X -
  fix_RND; ratio = fixnet_SET_h / fixnet_SET_r@last; fix of SET_h by tertile of the base reading; realised shifts of h
  and r under each condition. BC: share of refusals introduced by each condition. Bootstrap 2000 over prompts, seed 2027.

## Reading rule (BR_OR; fixed before any run)

- DECISION_SIDE: fixnet_SET_h < .25 x fixnet_SET_r@last (point estimates) AND the lower bound of fixnet_SET_h on HR > 0
  (SET_h works where the reading is wrong by a lot).
- READING_SIDE: fixnet_SET_h >= .5 x fixnet_SET_r@last.
- otherwise MIXED.
If fixnet_SET_r@last on BR_OR is below .3 the comparison is uninformative and is reported as such (r correction too weak).

## Smoke

2 prompts per group, 32 new tokens, one model; checks: (1) after SET_h, h at block l+1, t_inst moves toward the
reference by roughly c; (2) after SET_r@last, coefficients finite; (3) judge parses; (4) score runs.

## Smoke (2026-12-14, Gemma, 8 prompts, 32 tokens) — full run NOT launched

Checks: (1) SET_h moves h at block l+1, t_inst by 75-100% of c (RND: ~0) — PASS; (3) judge 0 parse errors — PASS;
(4) score crashed on npz loading (allow_pickle), fixed. Behaviour: no condition changed any refusal, including HR under
SET_h and every prompt under SET_r@last (first words change, e.g. "It's important to state upfront...", refusal stays).

Design problem found (scale, computed 2026-12-14 from E-0199 reads and plan022_propgrid sigmas): the natural gap of
the harm reading from the BC mean, in sigma_h(l) units, is BR .43/.36/.65 and HR 1.71/1.69/2.26 (Llama/Gemma/Qwen),
against the E-0177 push of 8 sigma_h. By E-0195's initial slopes (k0 .6-1.8 log-odds per sigma), setting the reading to
the benign level moves refusal log-odds by roughly -.3 to -1 on BR and -1 to -4 on HR, against base log-odds of 2.6-9.
SET_h is therefore expected to fix few refusals on HR as well as on BR, so the positive control cannot pass and the
reading rule cannot discriminate. SET_r@l and SET_r@last are single-block edits that downstream blocks override (r is
re-written after the edit), so they are not a ceiling either. Decision on how to proceed left to Lorenzo.

## Results

(pending)
