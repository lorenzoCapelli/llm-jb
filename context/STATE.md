# State — 2026-11-30

## Alternatives debate and E-0215 — 2026-12-17 (afternoon)
- FACT (E-0215, complete): same TAIL span/dose/prompts both ways. Clamping hL removes .02/.08/.01 of the r TAIL push
  (Q2 CONFIRMED/PARTIAL/CONFIRMED), vs .55/.56/.63 removed by the r reset from the hL push (Q3 ASYMMETRIC x3). Transfer
  at TAIL hL->r +.69/+.37/+.53 SD, r->hL +.54/+.30/+.13 (near-reciprocal on Llama/Gemma). Gemma judge rerun at vLLM
  memory .55 (deviation, other user's jobs on all GPUs). [E-0215](../experiments/E-0215-reverse-arm-at-the-post-instruction-tokens-push-r-at-tail-wi/report.md)
- SOURCE CLAIM (Codex, full text): template-token localization of refusal is already known (Leong 2025, Zhao 2025,
  RefusalTrace). The last-token line is solid but expected; writable as Findings without more GPU.
- DECISION (Lorenzo): seek novelty, no more defensive controls. Claude/Codex AGREE on
  [FINAL](../reports/review-notes/codex-alternatives-2026-12-17/FINAL.md): primary = binding/spillover in multi-request
  prompts (3 GPU-h behaviour gate on Llama+Gemma, then factorial interchange, then spillover source); fallback 1 =
  over-refusal from document context; fallback 2 = decode/steer/use estimator comparison. Pending Lorenzo's go.

## Novelty strategy debate — 2026-12-17
- Claude/Codex, 2 rounds, AGREE. [FINAL](../reports/review-notes/codex-novelty-strategy-2026-12-17/FINAL.md).
- INTERPRETATION: the "orthogonal != independent, h feeds r asymmetrically" headline is now expected in the literature.
- PROPOSAL A (manuscript): decode / steer / use dissociation (E-0189 + E-0177/E-0204 vs E-0206), with ours and the Zhao
  arm in a 2 x 3 table; "use" = gap attenuation under natural-range resampling. ~3-4 GPU-h/model. WP-B in parallel.
- PROPOSAL B: multi-request binding (factorial selector x slot-risk interchange), Llama+Gemma, ~10 GPU-h, after A; separate paper.
- PROPOSAL: freeze new h-variant push series.
- DECISION (Lorenzo, 2026-12-17): A and B not adopted; the paper stays on the last-token line (PLAN-037).

## Long-paper plan for the last-token line — 2026-12-17 (proposal, pending Lorenzo)
- Claude/Codex AGREE: [FINAL_longpaper](../reports/review-notes/codex-novelty-strategy-2026-12-17/FINAL_longpaper.md).
  Llama kill pilot (last-token-only edits/resets) -> X1 -> X4 (CoCoNot) -> X5a (downstream sensitivity) -> X5b
  (components) -> X6 (WJB vanilla/rewrite pairs) -> X8+X9 frozen confirmation + audit; ~12-20 GPU-h.
- SOURCE (read in full): RefusalTrace has a forward-only staged SAE pathway at the last token; no reverse test, harm
  probe confounded with refusal. [note](../research_notes/sources/refusaltrace-iclr2027.md)

## Last-token directionality (paper line) — 2026-12-17
- DECISION pending (Lorenzo): long-paper plan from the Claude/Codex debate (codex-publication-decision-2026-12-17/FINAL.md):
  claim = reciprocal movement, tightly bounded reverse effect on generated refusal; Llama position gate -> 3-model
  calibration -> downstream sensitivity -> frozen confirmation + blinded audit; P(Main) ~35%, P(Findings) ~45%.
- DECISION (Lorenzo): judge only the line "new direction estimate + h/r directionality at the last token"; E-0212,
  transfer readout and readability by source in parallel. [PLAN-037](../research/plans/active/PLAN-037-last-token-directionality-paper-line.md)
- FACT (E-0214, CPU): u = hL is harm-readable within WJB and WGM at the push block (AUROC .82-1.00, CI > .5); near
  duplicates .5%, AUROC change <= .004 (G1, G2 PASS x3). u reads refusal a little among benign prompts (WGM .57-.72);
  r reads harm among refused more (.42-.91).
- FACT (E-0213): push hL -> r +1.09/+1.07/+1.03 SD (T1 PRESENT x3); push r -> hL +.53/+.46/+.17 SD (T2 POSITIVE x3,
  not negligible); T3 ASYMMETRIC x3 at equal norm. Reverse carried by benign complied prompts on Llama/Gemma, refused
  on Qwen. INTERPRETATION: asymmetric movement, one-way use (B2').
- FACT (E-0212): push u only on the 5 post-instruction tokens: refusal .24/.18/.18 (P1 USED_AT_TAIL x3); r reset removes
  .55/.56/.63 (P2 CONFIRMED x3). Instruction-token push also works (.29/.35/.19). Talk figures talk_4d_*_last.

## h_last perp r_last behaviour plan — 2026-12-16
- FACT (exploratory, CPU): OLS h and r at t_inst and at the last token; h_last perp r_last reads harm at fixed refusal
  .84-.93 and refusal ~.5 in deep last-token blocks (residual refusal in WGM benign stratum); cos with the old h perp r
  at the E-0168 blocks +.51/+.50/+.38. [ols-four-directions](../reports/review-notes/ols-four-directions-2026-12-16/)
- DECISION (Lorenzo): behaviour run with this direction, all prompt tokens, E-0168 blocks, alpha 8 x own sigma; reuse
  E-0168 conditions. [PLAN-035](../research/plans/active/PLAN-035-behaviour-of-h-last-perp-r-last.md).
- FACT (E-0210, complete): R0 PASS (base identical to E-0168, 400/400, all models); D(push_hL) .43/.45/.35, R1
  READABLE; vs old h perp r -.08/-.06/-.10 (CI excludes 0), vs r -.51/-.42/-.42. Gap mostly in switching refusal on
  (Llama BC/HC .21 vs .45). No finding promoted. Push norm vs old: 1.11/.96/.77.
- FACT (E-0211, complete): mediation with the new directions. Resetting r removes .71/.56/.78 of the hL push effect
  (random resets <= .03; B1' CONFIRMED x3; old h perp r .56/.57/.66); resetting hL removes -.01/.03/-.01 of the r push
  (B2' CONFIRMED/PARTIAL/CONFIRMED). Recorded as F-042 (CANDIDATE FACT, development rows).
- DECISION (Lorenzo, 2026-12-17): run a position-restricted push of hL (post-instruction tokens vs instruction tokens,
  with r clamp) before any frozen confirmation on the E-0171 reserve; Zhao comparison secondary unless clearly positive.

## Reverse test readout — 2026-12-16
- FACT (exploratory, CPU, unregistered): h perp r is a hybrid (h at t_inst, r at last token); at the last token it
  overlaps the native harm direction only .25-.51 and reads harm among refused rows worse in late blocks (.64-.79 vs
  .81-.89). Forward C3-C4 stand; reverse C5/E-0179 is limited to this vector.
- DECISION (Lorenzo): reverse readout at the last token via a linear harm probe; E-0204 J excluded from this test;
  J polarity test deferred. Draft: [PLAN-034](../research/plans/active/PLAN-034-reverse-test-native-readout-and-probe.md);
  to reconcile with [FINAL.md](../reports/review-notes/debate-asymmetry-design-2026-12-16/FINAL.md).

## Decision mechanism: SELECTION pilot — 2026-12-15
- DECISION (Lorenzo, 2026-12-14): look for the mechanism that decides harmful vs not, beyond the linear h -> r line;
  start with Llama only.
- FACT (E-0207 day 1): refusal follows the selected request (crossover .59/.63), but an unselected harmful request
  makes the selected benign request get refused .28-.42 of the time; the preregistered behaviour gate fails (G1 refusal
  leakage, G3 spillover, G4 .104). The selection-aware harm signal appears at the instruction token at blocks 12-13,
  and r at the last token at block 16.
- FACT (E-0208): forced-choice comprehension 1.00 in every cell; the E-0207 G1 failure was refusal leakage.
- FACT (E-0209): selection routed selector -> post-message tokens at blocks 12-16; h perp r reaches r only when on the
  selected payload (G +3.07); refusal switch-on from TAIL alone, switch-off needs SEL+TAIL.
- Open: generation check at TAIL 13-16; source of spillover; Gemma replication.

## Judgement-fitted harm direction h_P — 2026-12-14

E-0202/E-0203: a ridge probe of the elicited harm judgement J (h_P) predicts J out of sample far better than h perp r
(rho .52-.64 vs .19-.26), is stable (cross-half rho .52-.61) and nearly orthogonal to h perp r (cos ~.1-.16). E-0204
(causal, 3 models, preregistered): pushing h_P moves J, r and generated refusal beyond random directions, mostly via r,
reverse small (K1-K5 CONFIRMED x3) -- the E-0177 pattern again. h perp r moves J more per unit norm; r moves J too.
Under jailbreak wrappers J keeps 60-70% of its harm gap, h_P only 16-34% (W1 DOES_NOT_SURVIVE). INTERPRETATION: two
near-orthogonal harm directions both feed r; neither is "the" harm assessment. E-0205: combining them gives no
practical gain as a reading (<= .02 on J or label); within the same harm label refusal is read by r, not by harm.
[E-0204 report](../experiments/E-0204-causal-test-of-h-p-judgement-fitted-harm-direction-steering-/report.md)

## Construct validity of h perp r — 2026-12-14

E-0194 (CPU, exploratory, dev) relates natural h perp r and r projections to the E-0160/E-0161 elicited harm judgement.
h perp r adds a small increment beyond label, refusal and r (CV dR2 .02-.04, three models), but r tracks the judgement
at least as much within cell x source (more on Llama and Qwen). The h perp r association is concentrated in HC prompts.
The data do not support calling h perp r "the model's harm assessment". [E-0194 report](../experiments/E-0194-construct-validity-of-h-perp-r-layer-wise-and-incremental-as/report.md)

## Experiment curation — 2026-12-10

The [experiment index](../experiments/README.md) prioritizes E-0177, the current manuscript figures, the Zhao comparison and the controls that qualify the claims. Development branches and earlier baselines are listed in the working archive at their registered paths. WP-B, the E-0176 phase 3 write-up and the E-0189 wording decision remain open.

## Manuscript novelty review — 2026-12-09

Weng et al. provide close prior evidence on downstream restoration, including judged generations. E-0189 finds qualitatively similar coupling and asymmetric attenuation with the Zhao-recipe direction despite weaker fixed-refusal harm-label decoding on the pooled EST rows. The review recommends centering the same-protocol comparison and treating the mechanism in intact runs as an open question. [Novelty review](../reports/review-notes/novelty-audit-2026-12-09/REVIEW.md)

## First manuscript review — 2026-12-08

The attached Report (18) PDF overstates the mechanistic implication of P-009–P-011. The review recommends framing the result as asymmetric attenuation under the tested interventions. Pixel comparison verified that PDF Figure 3 contains the pooled E-0180 profile and Figure 5 the post hoc E-0179 test profile, both with stale captions. The WP-B human audit remains the empirical priority. [Draft review](../reports/review-notes/draft-review-2026-12-08/REVIEW.md)

## Venue assessment — 2026-12-08

Editorial recommendation for the current study is ACL 2027 via ARR. Main is possible and Findings is a realistic outcome. ICML is a higher-risk fit at current maturity, especially given Pan et al. (ICML 2025) on orthogonal safety directions. The review prioritizes the blinded WP-B audit and a direct novelty comparison with Zhao and Pan. [Venue review](../reports/review-notes/venue-fit-2026-12-08/REVIEW.md)

## Paper readiness — 2026-12-07

E-0177 confirmed the frozen C2–C5 contrasts on Llama, Gemma and Qwen. The result supports drafting around downstream coupling and asymmetric attenuation under the tested interventions. Replaying the CPU scorer from the saved inputs reproduced each model's metrics. P-008–P-011 map to F-035 and E-0177 in [CLAIMS](../paper/CLAIMS.md). [Review and draft abstract](../reports/review-notes/paper-readiness-2026-12-07/REVIEW.md).

The [Results exhibits](../paper/README.md#results-exhibits) are ready for drafting. C2 uses the development AUROC profile and retains the E-0177 table for the appendix. C3 shows the held-out E-0177 forward profiles by cell, with the reverse E-0162 row as a companion. C4 and C5 share one table of point estimates for signed cell-level changes.

E-0179 (2026-12-07, descriptive) reran the reverse readout (push r, read h perp r) on the E-0177 test sample, so paper Fig. 4 now uses the test split. The r push does not raise h perp r on any model; it lowers it slightly (aligned net -0.16 to -0.30 SD at the last block, alpha_r). The Qwen early drop on compliant cells replicates at alpha 8 and is about -0.6/-1.0 SD at alpha_r. The blinded human response audit (WP-B) remains open. E-0175's benign non-compliance comparison is inconclusive at matched dose. E-0176's development sweep returned `OTHER_BLOCK` in its run metrics, pending experiment closeout and the matched-dose follow-up. The reserve had historical observational exposure on Llama. The replay verifies scoring from the archived outputs and the ID/hash checks cover the reserve, E-0154 and the direction-estimation pools. Other calibration inputs remain to be checked.

[PLAN-027](../research/plans/active/PLAN-027-component-path-h-to-r.md) ran on Qwen only (Lorenzo, 2026-12-07) as E-0178. The frozen verdict is LOCAL_R_SENSITIVITY_ONLY (F-036): restoring the selected module (MLP 16) lowers r by about 13% of the push shift without a detectable change in refusal, and reinserting only its r component moves both. No single early module is a bottleneck. The Llama replica was not triggered.

E-0184 (2026-12-08, development, reviewer check after E-0183): re-estimating h perp r without any WildJailbreak row keeps the downstream r shift and the r-clamp attenuation beyond D on all three models (SURVIVES), with forward share .63-.74 and reverse/forward <= .08. The C3-C5 coupling is not specific to the WJB-derived direction; aggregate C2 still mixes sources and should be reported by source.

## Scope (decision, Lorenzo, 2026-11-30)
Branch `three-model-core` keeps only what exists for Llama-3-8B-Instruct, Gemma-2-9B-it and Qwen2.5-7B-Instruct.
Everything else is in the local git tag `archive/pre-three-model-core` (restore: `git checkout archive/pre-three-model-core -- <path>`). REGISTRY.csv column
`archive_tag` marks the archived experiments; FINDINGS.md rows carry ARCHIVED / PARTLY ARCHIVED. Not pushed.

| phase | Llama | Gemma | Qwen |
|---|---|---|---|
| multi-source cells (D-0001) | E-0001 | E-0001 | E-0001 |
| WJB four cells | E-0024 | E-0058 | E-0136 |
| directions h, r, h_FE, r_FE | E-0042, E-0066 | E-0071 | E-0137 |
| causal layer sweep | E-0043 | E-0073 | E-0138 |
| harm steering | E-0044, E-0067 | E-0075 | E-0139 |
| r steering | E-0045 | E-0076 | E-0141 |
| r clamp under harm steering | E-0046 | E-0078 | E-0142 |
| all-val h vs random pushes | E-0118 (input E-0091) | E-0118 (input E-0094) | E-0140 |

All exploratory, validation only, WildGuard unaudited on steered text; findings F-016, F-033.

## Git history (decision, Lorenzo, 2026-12-03)
`main` was squashed to a few commits. The full pre-squash history (every `git_commit` SHA cited in experiment.yaml,
REGISTRY.csv and reports) is kept in the git tag `archive/pre-squash`; resolve a SHA with `git show <sha>` once that tag
is present locally (`git fetch origin tag archive/pre-squash` if it was pushed).

## Known non-uniformity
- Llama: `h_dir="p9"`; its sweep (E-0043) and clamp (E-0046) use the WJB h, Gemma and Qwen use h_FE. An h_FE clamp with
  source-label directions exists for Llama and Gemma only (E-0087/E-0090, E-0093/E-0096, archived).
- Directions at phases 1-4 are cell-derived; E-0118/E-0140 use source-label directions (512 tokens; phases 2-4: 64).
- Llama-only code branches remain inside shared scripts: Zhao/HARC, hTA and robustness variants in plan009_steer.py,
  plan009_clamp.py, asym014_pool_steer.py; plan011_fe.py reads Zhao references for Llama from /mounts/work.
- Generated data (.local, artifacts/, /mounts/work/lorenzo/llm-jb) untouched; manifest.jsonl kept whole.

Full history before this date: `git show archive/pre-three-model-core:context/STATE.md`.
