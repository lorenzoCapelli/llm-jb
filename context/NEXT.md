# Next action

2026-12-17 (12:00): E-0215 COMPLETE; alternatives debate closed (reports/review-notes/codex-alternatives-2026-12-17/FINAL.md).
Work moves to the other machine. Exact next action: if Lorenzo approves the primary line, write PLAN-038 (binding /
spillover paper: thesis, planned figures, gates 1-3) and preregister gate 1 as E-0216 (fresh families, Llama + Gemma,
balanced selector order/wording, payload-dependent answer, BB and single-request controls, spillover >= 10 points with
paired CI > 0 on both models, blinded coding of full replies); show it to Lorenzo before launching.

2026-12-17 (pomeriggio): dibattito Claude/Codex chiuso (reports/review-notes/codex-publication-decision-2026-12-17/FINAL.md):
UN piano per la long paper, 4 passi, 7-11 GPU-h; X4 nuovo, X5b, X6, X7 tagliati. In attesa del via di Lorenzo.
Exact next action: scrivere la preregistrazione del passo 1 (gate di posizione su Llama, ultimo token vs 5 token,
spinte e reset con la stessa maschera, soglie di FINAL.md) come E-0215 e mostrarla a Lorenzo prima del lancio.

2026-12-17 (08:30): E-0212 COMPLETE (P1 USED_AT_TAIL x3, P2 CONFIRMED x3); F-042 updated. All dev pieces of PLAN-037 done.
Exact next action: draft the frozen E-0171 reserve confirmation (B1', B2', T1-T3, TAIL push with/without r clamp; three
models) as PLAN-038 + experiment record, and show it to Lorenzo before launching.

2026-12-17 (long-paper debate): plan in reports/review-notes/codex-novelty-strategy-2026-12-17/FINAL_longpaper.md.
Exact next action: close E-0212 (Gemma pending); then, if Lorenzo approves, preregister the Llama kill pilot
(final-token-only push/reset of hL and r, ~100 dev prompts, TAIL positive control, go/no-go rule as in FINAL_longpaper).

2026-12-17 (novelty debate): Claude/Codex AGREE on reports/review-notes/codex-novelty-strategy-2026-12-17/FINAL.md.
Lorenzo did not adopt A/B: the paper stays on the last-token line; see the 08:00 entry below for the next action.

2026-12-17 (08:00): E-0213 COMPLETE (T1 PRESENT x3, T2 POSITIVE x3, T3 ASYMMETRIC x3), E-0214 COMPLETE (G1/G2 PASS x3);
F-042 updated; PLAN-037 active. E-0212 running (GPUs 5-7, run_e0212.sh, logs in /mounts/work/lorenzo/llm-jb/e0212/).
Exact next action: when E-0212 finishes, apply its preregistered rules (score phase runs automatically), fill its
report, then draft the frozen E-0171 reserve confirmation (B1', B2', T1-T3, plus P1/P2 if positive) for Lorenzo.

2026-12-17: E-0211 COMPLETE (B1' CONFIRMED x3, Mb_hL .71/.56/.78; B2' CONFIRMED/PARTIAL/CONFIRMED); F-042 added as
CANDIDATE FACT (F-038..F-041 left for E-0189/E-0191/E-0193/E-0194). E-0210 and E-0211 committed.
Exact next action: write PLAN-036 / E-0212 (position-restricted push of hL: post-instruction tokens only, instruction
tokens only, post-instruction + r clamp; fixed dose plus a descriptive double dose), show it to Lorenzo, launch on free GPUs.

2026-12-16 (19:10): E-0210 / PLAN-035 COMPLETE. R0 PASS; D(push_hL) .43/.45/.35 (R1 READABLE x3), weaker than the old
h perp r by .06-.10 (mostly switch-on) and than r by .42-.51. Scripts e0210_hlast_behav.py, run_e0210.sh uncommitted.
Exact next action: Lorenzo decides between (a) r clamp under push_hL (mediation), (b) dose-matched comparison
(push_hL at the old h push norm), (c) the pending PLAN-034 vs FINAL.md X2 choice for the reverse readout.

2026-12-16 (late): PLAN-035 / E-0210 planned (behaviour of h_last perp r_last, OLS at the last token, pushed on all
prompt tokens at the E-0168 blocks, alpha 8 x own sigma; reuse E-0168 base/push_h/push_r). Nothing launched.
Exact next action: write scripts/e0210_hlast_behav.py per research/plans/active/PLAN-035-behaviour-of-h-last-perp-r-last.md
step 1, then smoke test, then run on 2 GPUs (Llama+Qwen on one, Gemma on the other).

2026-12-16: PLAN-034 drafted (reverse test with native last-token readout and harm probe); exploratory position check
done on CPU, nothing launched. Exact next action: Lorenzo decides whether PLAN-034 (probe) or FINAL.md X2 (J at fixed
transcript) is the primary reverse readout; then register the position check as an experiment and preregister.

2026-12-15 (14:30): E-0209 (day 2, Llama) COMPLETE. M1 PASS (Y AUROC .997). I1 PASS: the selection moves from the
selector sentence (recovery .98/.85 at block 12) to the post-message template tokens at blocks 13-16; nothing there at
block 11. I2 PASS: h perp r on the selected payload +3.41 in Y vs +.34 on the discarded one (G +3.07, CI > 0); r at last
moves only for the selected push, from block 16. Asymmetry: refusal can be switched on from TAIL alone, not switched off.
Behaviour check landed on a degenerate site (NAME block 8). Nothing committed since fc1ffe0.
Exact next action: Lorenzo decides between (a) generation check at TAIL blocks 13-16 + SEL+TAIL "down" patch, (b) the
spillover source test (what at the decision positions reads the unselected harmful request), (c) replication on Gemma.

2026-12-15 (12:30): E-0208 (day 1b point 1) COMPLETE: forced-choice comprehension 1.00 in every cell (margin ~16 nats);
G1b PASS. E-0207's G1 failure was refusal leakage. Selection precondition met; G2 stands; spillover is an endpoint.
Exact next action: Lorenzo approves the day-2 preregistration (interchange at the instruction token, blocks 12-16,
Llama; spillover as endpoint).

2026-12-15 (11:30): E-0207 day 1 (Llama SELECTION pilot) COMPLETE; PASS_behaviour = FALSE (G1, G3, G4 fail; G2
passes: refusal follows the selected request, crossover .59/.63). G1 failure is refusal leakage into the diagnostic
(accuracy ~1.0 when the model names a request). G3: an unselected harmful neighbour makes Llama refuse the selected
benign request 28-42% of the time. Readouts: selection-aware harm appears at the instruction token at blocks 12-13;
r at the last token becomes selection-coded at block 16. Nothing committed since fc1ffe0.
Exact next action: Lorenzo decides on day 1b (new preregistration: non-refusing diagnostic, spillover as an endpoint)
before any day-2 interchange run.

2026-12-14 (21:00): DECISION Lorenzo: no methods paper; find the mechanism by which the model decides a request is
harmful, with something new (not the linear h -> r line). Codex consulted (reports/review-notes/
codex-decision-mechanism-2026-12-14/, rounds 42-43). Proposed program: the decision BINDS risk to the requested action;
pilot = SELECTION (two existing pool payloads, one harmful one benign, instruction selects one) + USE vs MENTION,
Llama + Gemma, 96 families (48 dev / 48 test), day 1 behavioural gate, day 2 interchange interventions on (harm status
of each slot, selector) with a double-inversion donor; kill criteria in codex_round43.md. Exact next action: Lorenzo
approves; then read Maskey et al. EMNLP 2026 and Bao et al. ICLR 2026, write the preregistration, build the manifest.

2026-12-14 (20:25): E-0206 COMPLETE. In the intact model the harm plane (h perp r + h_P) carries .17/.14/.18 of the
natural HR-BC r gap (BR-BC .11/.07/.12); h_P adds .018/.005/.009 beyond h perp r (NEGLIGIBLE x3). All open items of
the h-r-refusal part are now measured (E-0177, E-0189, E-0196, E-0204, E-0206). Nothing committed since fc1ffe0.
Exact next action: write the h -> r -> refusal results section (paper/report/main.tex) from E-0177 + E-0189 + E-0196
+ E-0204 + E-0206, after Lorenzo approves the outline.

2026-12-14 (19:50): E-0196 COMPLETE (Codex gpt-6.2-sol as alternate judge, 3300/3300 blinded replies). ROBUST on all
three models: kappa with WildGuard .84/.64/.69; C4 with Codex labels .20/.19/.20 (CI > 0); C5 upper .14/.22/.17 (< .25).
The size of the h effect is judge-dependent (Codex E(h@8) .38/.28/.29 vs WildGuard .49/.54/.54). Remaining item for
the h-r-refusal part: natural-magnitude share of r carried by harm readings with h_P added to E-0201 (GPU, < 1 h).
Exact next action: Lorenzo approves the E-0201 extension with h_P; then write the h -> r -> refusal results section.

2026-12-14 (19:40): DECISION Lorenzo: PLAN-030 deleted (file removed; E-0200 cancelled, smoke only); focus back on
closing the h-r-refusal relation for the paper. Open items for that part: (1) E-0196 alternate judge stopped at 89/110
batches at 11:21 (relaunch never happened); (2) robustness to the harm-direction estimator is covered by E-0189 (Zhao
recipe) and E-0204 (h_P); (3) natural-magnitude share of r carried by harm readings: E-0201 has h perp r ~15%, not yet
with h_P. Exact next action: Lorenzo approves the finishing list, then relaunch E-0196 and extend E-0201 with h_P (CPU).

2026-12-14 (19:15): E-0205 COMPLETE (CPU, combination of h perp r and h_P, rules unchanged). Combining gives no
practical gain: on the held-out reserve adding h perp r to h_P changes rho with J by +.007/+.024/+.005 (C1 HELPS only
on Gemma), adding h_P to h perp r changes label AUROC by +.009/+.005/+.019 (C2 HELPS on Llama, Qwen); no combination
survives WJB wrappers (C3 x3). h_P's J advantage replicates on the reserve (rho .56/.51/.58 vs h perp r .36/.31/.30).
Within the same harm label every harm reading separates refused from answered far worse than r (.55-.71 vs .91-.98).
Exact next action: Lorenzo chooses between (a) CPU check removing r_Z / cone components from h_P, (b) a J elicitation
less tied to r, (c) writing E-0202-E-0205 into the paper. Nothing committed since fc1ffe0.

2026-12-14 (18:50): E-0204 COMPLETE (causal test of h_P, 400 reserve prompts x 3 models, rules unchanged). K1-K5
CONFIRMED on Llama/Gemma/Qwen: h_P moves J (.10/.12/.045 over randoms), r (.52/.28/.24 sigma_r), refusal (E .17/.11/.06),
mostly through r (F_P .58/.58/.43), reverse small (.02/.02/.04); in-distribution percentile push positive on Llama/Gemma
only. At equal norm h perp r moves J MORE than h_P; r moves J as much as h_P. W1 DOES_NOT_SURVIVE x3 (h_P keeps
.16-.34 of the harm gap under WJB wrappers; J keeps .60-.70). Report written; nothing committed since fc1ffe0. Exact next
action: Lorenzo reads the E-0204 summary and decides between (a) the CPU check removing r_Z / cone refusal components
from h_P, (b) a better J elicitation less tied to r (third-person / pairwise), (c) writing E-0202-E-0204 into the paper
as "two near-orthogonal harm directions both feed r".

2026-12-14 (sera): E-0202 COMPLETE (CPU pilot, preregistered). h_P = ridge probe of the elicited harm judgement J at
t_inst predicts J within cell x source on held-out sources at rho .55/.52/.64 (L/G/Q) vs h perp r .19/.26/.24; removing r
changes nothing (partial | r .51-.57); cos(h_P, h_FE) ~.1. P1/P2/P3 positive on 3/3. Not committed. Exact next action:
run the same-rows control (ridge probe of the source harm label on the same rows/folds, evaluated against J), CPU, minutes;
if h_P still wins, write the GPU spec (baseline J with 3-4 templates on the training pool, h_P with the h_FE design).

2026-12-14 (notte): E-0201 COMPLETE. At block l the natural HR-BC r gap splits into h perp r .15/.14/.17, r already
present .60/.21/.49, rest .25/.65/.34 (Llama/Gemma/Qwen; IG, completeness ~1). h perp r carries ~15% of the natural gap; whether the rest is harm information elsewhere is open. E-0200 full run on hold. Not committed after fc1ffe0: PLAN-030, E-0199, E-0200 (smoke), E-0201, scripts
plan032_*, e0201_rdecomp.py, plan_model.PORTED. Exact next action: run E-0201's decomposition at an earlier block
(where r is not yet formed) to find what writes r.

2026-12-14 (pomeriggio): PLAN-029 phase A = E-0195 COMPLETE (CPU, descriptive; report written, not committed). Refusal
log-odds follow one r -> refusal line across routes (b_h/b_r 1.12/.99/1.04); r clamp removes 80-95% of decision flips at
alpha 4-16; log-odds forward share falls with dose on Llama/Gemma (.81->.61, .85->.69), ~1 on Qwen. Phase B on hold
(h perp r XSTest AUROC .55/.72/.57 at last prompt token). Exact next action: Lorenzo reviews E-0195 and decides whether
the C4-across-doses sentence and the common-axis figure go in the paper appendix; then (if wanted) re-read XSTest h perp r
at t_inst (GPU, minutes) before any phase B.

2026-12-11 (sera, 19:50): E-0193 COMPLETE (Llama, 200 dev prompts): Z1 REFUSAL_EFFECT. z = r_Z perp r moves refusal
beyond equal-norm randoms (.23/.39/.52 at alpha 2/4/8; 43-71% of r), both directions; z and r co-move downstream; the
h perp r push moves z only .17 SD (random .27) vs r .98 SD. Report written, not committed. Also found: E-0190 XSTest
patch results (plan030/e0190/llama3_8b_instruct/patchall/score.json: natural h perp r transplant closes <= 1.5-4% of the
r gap, full residual ~100% at blocks 2-4) are NOT written in the E-0190 report. Exact next action: Lorenzo decides
(a) whether to run the span{r, z} clamp (E-0192 code) despite h not feeding z, (b) whether to write the E-0190 patch
results and run the CPU first-order attribution (h perp r vs r vs rest) with the saved E-0190 gradients.
E-0192 stays ON HOLD (Lorenzo).

2026-12-11 (sera): E-0192 (2D RDO refusal cone of Wollschläger as mediator of h perp r; Llama only, 400 development
prompts; Lorenzo: "ok procedi", "solo su llama") smoke PASSED (try 2); full run STOPPED by Lorenzo at ~19:30 before any output ("No blocca tutto")
(plan031/run_e0192.sh full 0 1 2 3 restarts it from scratch). Exact next action: ask Lorenzo what to change; if relaunched, when full_all.out says
ALL DONE, read plan031/cone/llama3_8b_instruct/full/metrics.json, apply G0/Q1/Q2 of the E-0192 report unchanged, write
results in the report, copy metrics into the experiment folder, report to Lorenzo.

2026-12-11 (pomeriggio): DECISION (Lorenzo): WP-B (blinded human audit) will NOT be done; the paper relies on
non-human endpoint checks plus an explicit limitation. Proposal after the literature review (reports/Letteratura
dannosità e rifiuto.md) sent to Codex round 41 (reports/review-notes/codex-litreview-plan-2026-12-11/). Exact next
action: when round41.log says EXIT, read codex_round41.md and summarise it to Lorenzo with the revised plan.
Round 41 DONE (codex_round41.md): plan = (1) post hoc E-0177 rescoring of C4-C5 with a different-family judge + substring
diagnostic + degeneration bounds, spec frozen before reading labels; (2) manuscript reframing/citations in parallel;
(3) E-0160 write-up only (rule 1 SUPPORTED D_h .486; rule 2 CONTRADICTED E_h-E_r -.117), no extension; (4) random-control
distribution plots; (5) E-0191 as exploratory F-039, P4 and whitening deferred. Exact next action: Lorenzo approves the
plan and picks the alternate judge; then write the one-page rescoring spec.

2026-12-11 (11:50): E-0191 COMPLETE (Llama, test sample): V1 SUBADDITIVE (I_r -1.85; joint net 1.27 < h perp r@8 1.85),
V2/V3 JOINT_LOSS at equal norm, V4 PASS (F .30). Report written, not committed. Exact next action: Lorenzo reviews the
E-0191 interpretation (induction-side saturation above alpha 8) and decides on F-039 and on the follow-up (joint at fixed
norm 8 sigma_h and at alpha 4).

2026-12-10 (20:15): E-0190 DONE on all three models (routing LINEAR_SMALL_DOSE_ONLY; results in the E-0190 report). Exact next action: discuss with Lorenzo the result (map valid on average at alpha 8, not per prompt; large off-direction pushes lower r in refusal cells; Codex round 40 in reports/review-notes/codex-e0190-rmap-2026-12-10) and decide PLAN-028 phase 2 (SVD of the gradient map at small dose) vs a phase on the non-linear component.
when logs/smoke_llama3_8b_instruct.out says EXIT, read e0190/llama3_8b_instruct/smoke/smoke.json (checks 1-4 of the E-0190
report) and report to Lorenzo before grad/dose.

Use the [curated experiment index](../experiments/README.md) to locate the manuscript evidence and the remaining checks.

2026-12-09 (12:40): E-0189 COMPLETE (report written, not committed). Z1 conjunction NOT met: kappa_Z Llama .69
(ABOVE), Gemma .78 (ABOVE), Qwen .44 (BELOW). Zhao's h_Z perp r passes C3-C5 on all three (weaker on Llama/Qwen, ~equal on
Gemma) with C2 near chance (.52-.68). Exact next action: Lorenzo decides (a) whether to run h_Z perp {r, r_Z} (tests whether
Zhao's coupling comes from a refusal component not aligned with our r; ~1.5 h, same pipeline) and (b) the paper wording
(robustness to an independent harm estimate, no harm-estimate specificity); then add F-038 and commit.

2026-12-08 (19:45): E-0186 COMPLETE: C_BELOW_HALF_H on Llama (kappa .21) and Qwen (.24); c no more than random at equal
norm; secondary INCONCLUSIVE (DOSE_NOT_MATCHED); lambda ~1 (descriptive). Report written, not committed. Exact next
action: Lorenzo decides how E-0186/E-0187/E-0188 enter the paper (C3 specificity sentence + appendix) and commits.

2026-12-08 (19:10): E-0188 confirmation: Qwen CONVERSION_SPECIFIC (kappa .339 [.328, .349]), Llama CONVERSION_SHARED
(.594 [.561, .628]; block-11 write small, conversion spread over MLP 12-30). Conjunction not met. Report written, not
committed. Exact next action: Lorenzo decides whether the two-stage account stays a Qwen-only observation (appendix) or
gets a new cross-model conversion measure; E-0186 still running (GPUs 0-3).

2026-12-08 (19:00): E-0188 (Qwen prefill, conversion at block 16) COMPLETE: CONVERSION_SPECIFIC, kappa_conv .375
[.364, .387]; net of randoms c converts ~.13 of h; cc converts no more than random; amplifier gain similar at matched
conversion. Report written, not committed. Exact next action: Lorenzo decides whether to confirm conversion specificity
(fresh prompts, Llama/Gemma, behavioural check of blocking block-16 conversion) and how it enters the paper.

2026-12-08 (18:50): E-0187 (go/no-go, Qwen prefill, joint r-write freeze of MLP 16-19) COMPLETE: verdict GO (share .58
[.57, .60]) but the same freeze removes the same share of a direct r push (.58; difference .001 [-.016, .019]): the MLPs
after block 16 amplify r whatever its source. Report written, not committed. Exact next action: Lorenzo decides whether
to (a) stop the corridor line (shared amplifier), (b) test the conversion step with c on Qwen prefill, or (c) run the
behavioural check of the P1 freeze on h (generation).

2026-12-08 (17:14): E-0186 (coupling specificity, c perp r vs h perp r at h's block, Llama/Qwen; rules revised after
Codex round 35, reports/review-notes/codex-e0186-2026-12-08/) RUNNING in tmux `e0186` on GPUs 0-3
(/mounts/work/lorenzo/llm-jb/plan026/run_e0186.sh MODEL full GPU_A,GPU_B; logs plan026/logs/e0186_*). Exact next action:
when plan026/logs/e0186_{llama,qwen}_full_all.out both say ALL DONE, read plan026/specbehav/<model>/full/coupling.json
(primary verdict) and metrics.json (E-0175 secondary), apply the E-0186 rules unchanged, write the results in the E-0186
report, copy metrics, report to Lorenzo. Also pending: E-0176 phase-3 results (metrics in plan026/specbehav/gemma2_9b_it/kc19/full/)
not yet written in its report.

Manuscript revision action: replace the abstract's natural-mechanism claim with the intervention-level wording in the [draft review](../reports/review-notes/draft-review-2026-12-08/REVIEW.md), then align Fig. 1, §§5.2–5.5 and the conclusion. Correct the Figure 3 and Figure 5 captions against their verified source exhibits. WP-B remains the next empirical closeout task.

For the novelty revision, draft a per-model table comparing E-0177 and E-0189 on fixed-refusal AUROC, forward attenuation and the reverse-to-forward ratio. Include the C2 source-composition caveat in the caption and discuss Weng et al. §B.2 in Related Work. [Novelty review](../reports/review-notes/novelty-audit-2026-12-09/REVIEW.md)

Paper venue assessment favors ACL 2027 via January ARR. The paper closeout action is the blinded WP-B sample specified below. [Venue review](../reports/review-notes/venue-fit-2026-12-08/REVIEW.md)

2026-12-08 (15:30): E-0184 COMPLETE: h perp r refit without any WildJailbreak row keeps C3 and C4 on all three models
(SURVIVES; ratios nowjb/orig C3 1.01/1.16/1.37, C4 .92/1.31/1.51; forward share .74/.67/.63; C5 <= .08). Report written,
artifacts A-1033..A-1047; not committed (awaiting Lorenzo). Exact next action: Lorenzo decides whether E-0184 enters F-035
and the paper (appendix robustness + one sentence in C2/C3). Still pending: write E-0176 phase-3 results
(INCONCLUSIVE, DOSE_NOT_MATCHED) in its report; build the WP-B blinded audit sample.

2026-12-07 (sera, 17:45): E-0176 phase 2 = OTHER_BLOCK, k_c 19 (results in report). Phase 3 (Lorenzo: "ok procedi con la
fase 3") frozen (scripts/plan026_specbehav_kc.py, hashes in the report) and RUNNING on GPU 1 in tmux `e0176p3f`
(/mounts/work/lorenzo/llm-jb/plan026/run_specbehav_kc.sh full 1; logs plan026/logs/speckc_full_*; ~4-5 h). Exact next
action: when plan026/logs/speckc_full_all.out says ALL DONE, read
plan026/specbehav/gemma2_9b_it/kc19/full/metrics.json (spec_c.verdict, alpha_matched, dose_gaps, rho, h_rerun_vs_E0175),
apply the E-0175 rules unchanged, write the phase-3 results in the E-0176 report, copy metrics, report to Lorenzo.

2026-12-07 (sera): E-0178 (PLAN-027, Qwen only) COMPLETE: frozen verdict LOCAL_R_SENSITIVITY_ONLY (F-036; report written;
artifacts A-0967..A-0976). Restoring MLP 16 lowers r but not refusal; r-only reinsertion moves both. Not committed (awaiting
Lorenzo). Exact next action: Lorenzo decides whether to follow up (joint restoration of MLPs 16-19 or a block window;
off-r part replaced by an equal-norm random displacement to test dilution vs compensation; or close PLAN-027). Llama replica
not triggered by the plan's rule.

2026-12-07: WP6 (E-0177) is complete. CPU scoring replay, candidate claims P-008–P-011 and F-035, and the draft abstract are recorded in [the readiness review](../reports/review-notes/paper-readiness-2026-12-07/REVIEW.md). Exact next action for paper closeout is to build the WP-B blinded sample of 40–60 E-0177 replies from the three `plan025/wp6/<model>/full/judged.parquet` files, with condition and judge labels kept in a separate key on the research filesystem.

2026-12-07: The [C2–C5 exhibits](../paper/README.md#results-exhibits) are ready. When drafting Results, insert `paper/figures/e0177-c2-layerwise-auroc.pdf` in C2 and cite the E-0177 AUROC table in the appendix.

2026-12-07: [PLAN-027](../research/plans/active/PLAN-027-component-path-h-to-r.md) records the proposed component study. It specifies the initial experiment-registration and sample-fingerprinting step for Qwen.

2026-12-06 (notte): E-0173, E-0174, E-0175 complete (reports written). WP6 = E-0177 (one-shot confirmation on the test
reserve, C2-C5, Holm; C5 = reverse/forward share < .25; alpha_r 2/3/2) preregistered (6262f35) and RUNNING on GPUs 3-5
(/mounts/work/lorenzo/llm-jb/plan025/run_wp6.sh; logs plan025/logs/wp6_*; ~3-4 h). Exact next action: when
plan025/logs/wp6_all.out says ALL DONE, read plan025/wp6/<model>/full/metrics.json, write the E-0177 results (rules
unchanged), copy metrics, commit, report to Lorenzo. Then WP-B blind audit sample for Lorenzo. Another session drafted
E-0176 (PLAN-026 B' layer sweep of c, Gemma; not frozen) and appended an uncommitted duplicate results block to the
E-0173 report: leave to that session / Lorenzo.

2026-12-06 (notte): E-0176 (PLAN-026 B', layer sweep di c⊥r su Gemma; fase 1 CPU su tutti e tre) in tmux `e0176`
(/mounts/work/lorenzo/llm-jb/plan026/run_csweep.sh smoke|full GPU[,GPU]; log plan026/logs/csweep_*). Exact next action:
quando plan026/logs/csweep_full_all.out dice ALL DONE, leggere plan026/csweep/gemma2_9b_it/full/metrics.json (verdict,
k_c, repro_check), scrivere i risultati nel report di E-0176; se OTHER_BLOCK scrivere e congelare il codice della fase 3
(E-0175 con il blocco di c come parametro) e lanciarla in tmux. Se NOT_STEERABLE: preregistrare il comparatore
ottimizzato v. Tutti i run in tmux (Lorenzo, 2026-12-06).


2026-12-06 (pomeriggio): PLAN-026 active. E-0173 (reverse branch in behaviour, dose-matched, D control) RUNNING on GPUs 0-2
(/mounts/work/lorenzo/llm-jb/plan026/run_revbehav.sh; logs plan026/logs/revbehav_*; ~3-4 h). E-0174 (B0 comparator c from
CoCoNot benign non-compliance) RUNNING on GPU 3 (run_comparator.sh; logs plan026/logs/comp_*). Exact next action: when
plan026/logs/comp_all.out says ALL DONE, read each model's B0_verdict in plan026/comparator/<model>/full/metrics.json, write
the E-0174 results; if PASS, preregister B1 (push c at equal norm, r shift + log-odds + r clamp vs D, E-0172 setup).
When revbehav_all.out says ALL DONE, apply the E-0173 rules and write results.

2026-12-06: target ACL 2027 (ARR, 4 Jan 2027). Lorenzo: S removed from results (E-0172 S stays in its report/appendix).
PLAN-026 (research/plans/active/PLAN-026-specificity-and-reverse-behaviour.md) drafted: A = reverse branch in behaviour at
matched dose (extends E-0168), B = WP-C benign non-compliance comparator from CoCoNot. Exact next action: after Lorenzo
approves PLAN-026, preregister experiment A (rules in the plan) and run B0 inventory on CPU.

2026-12-05: paper/PROPOSAL.md v2 (paper proposal, reviewed by Codex round 33: AGREE WITH EDITS,
reports/review-notes/codex-paper-proposal-2026-12-05/). Exact next action: Lorenzo decides section 9 of PROPOSAL.md
(title, per-model headline, WP-C on the critical path, E-0173 yes/no, venue/deadline); then provenance freeze of E-0171
(section 7 item 2). E-0172/round 32 summary for Lorenzo still pending (see below).

2026-12-04 (notte): E-0172 done (report: alpha_r* 2/4/4; r clamp beats D-matched control on all three; beats S-matched on
Llama/Qwen, NOT on Gemma; early w4 SIGNAL Llama/Qwen; reverse M at matched dose 4-8%). Lorenzo: no jailbreaks (none in the
pipeline by code). Codex round 32 (reports/review-notes/codex-plan025-2026-12-04/) running. Exact next action: read
codex_round32.md, summarise it to Lorenzo together with E-0172 (including the S-control interpretation caveat), and only
after his reply preregister E-0173 or whatever Codex/Lorenzo put first.

2026-12-04 (sera): PLAN-025 (research/plans/active/PLAN-025-main-conference.md) is active: main-conference target.
E-0171 reserve frozen (D-0002 test split, 11,678 prompts; NO outcome on it before WP6). E-0172 dev pilot running
(/mounts/work/lorenzo/llm-jb/plan025/run_pilot.sh 0 1 2; logs plan025/logs/pilot_*). Exact next action: when
plan025/logs/pilot_all.out says ALL DONE, apply the E-0172 freezing rules (report), write results, then preregister
E-0173 (WP-I interchange replication). Pending for Lorenzo: approve the WEAK-exposure decision (E-0171), E-0156 labels,
venue/deadline.

2026-12-04 (later): E-0170 interpretation CORRECTED (section "Correction" in its report): hp is orthogonal to r, so it is the
clean r-orthogonal harm readout; raw h is the contaminated one. The E-0162 negative B is real, not an artefact.
DECISION (Lorenzo): PLAN-024 thesis v3 (wording revised after Codex round 28, AGREE WITH EDITS) = partial mediation h perp r -> r ->
refusal, reverse r -> h perp r negative median (mixed on Llama/Qwen), ~0% reverse behavioural mediation at one block. Exact next action: WP-S of PLAN-024 (count and freeze, by model x
cell, the prompt families never used in PLAN-009..PLAN-022, CPU), after Lorenzo settles the remaining WP0 items (per-model
vs all-three headline, specificity in title, Zhao §3.5, venue/deadline).

2026-12-04: E-0170 (CPU reanalysis of E-0162, raw h_FE readout of the r push): ARTEFACT on all three. Read on raw h_FE,
pushing r raises the harm readout in most pairs (below every random only 4/210, 10/378, 3/91); the negative r -> h perp r
sign of E-0162 depends on the hp readout. Raw h rises by ~.71/.64/.95 of its shared r component; Gemma keeps a hp residual.
The Codex round-27 "signed coupling" line is not supported. Exact next action unchanged: Lorenzo decides WP0 of PLAN-024
(now including whether E-0162 + E-0170 enter F-034 with the wording in the E-0170 report).

2026-12-03 (sera tardi): E-0168 (512-token behaviour, WildGuard) and E-0169 (early blocks, windowed necessity) complete.
E-0168: h through r and r not through h CONFIRMED on all three in full replies; single-block mean-ablation necessity of h
NOT_NECESSARY on all three. E-0169: transfer order (h before r) SUPPORTED Llama/Qwen, NOT_APPLICABLE Gemma (h never
locally necessary). Exact next action: Lorenzo decides whether E-0162/E-0164..E-0169 enter F-034 or a new finding (and
PLAN-024 WP0); A5 approval before E-0161 is read remains pending.

2026-12-03 (notte): PLAN-024 v2 (research/plans/active/PLAN-024-publication-closeout.md) supersedes PLAN-023's open steps;
reviewed by Codex round 26 (reports/review-notes/codex-publication-plan-2026-12-03/). Thesis narrowed: geometric separation
(h perp r) is not causal independence; "h -> r and not vice versa" dropped (E-0162 reverse branch is negative, not null).
Exact next action: Lorenzo decides WP0 (thesis, all-three-models vs per-model headline, specificity in title yes/no, Zhao
§3.5 challenge yes/no, venue/deadline); commit; then WP-S (reserve and count the untouched confirmation split, CPU).

2026-12-03 (sera): E-0165 (two-token log-odds, Llama) PASS (.907/.951); E-0166 (E-0164 on Llama): H1 PARTIAL (M_h .58-.78 at 11-19, low late), H2 SUPPORTED, H3 SUPPORTED by one marginal point. H3 uninformative across models (single-point verdicts); directional ablation of h perp r raises refusal in Llama (mean-offset confound). Figure reports/figures/plan022_mednec/mednec.png. Exact next action unchanged: Lorenzo approves A5 before E-0161 is read. Open proposal: mean-ablation necessity test (new prereg).

2026-12-03: E-0163 (endpoint validation: PASS Gemma/Qwen, FAIL Llama) and E-0164 (mediation/necessity) complete. E-0164: H1 SUPPORTED both; H2 PARTIAL both (r's effect via h perp r <= 4.4% but significant); H3 Gemma SUPPORTED, Qwen CONTRADICTED by one last-block point. Report experiments/E-0164*, figure reports/figures/plan022_mednec/mednec.png. Exact next action is unchanged: Lorenzo approves A5 (PLAN-023 step 0) and it is committed before anyone reads E-0161 score logs. Then decide with Lorenzo whether E-0162/E-0164 enter F-034 and whether Llama gets a two-token endpoint (new prereg).

2026-12-02 (notte): E-0162 (symmetric h perp r <-> r propagation grid, prereg 96f931e) complete: SUPPORTED on all three by the rule, but r lowers h perp r on Gemma/Qwen (report experiments/E-0162*, figure reports/figures/plan022_propgrid/propgrid_a8_last.png). Still the exact next action: Lorenzo approves A5 (PLAN-023 step 0) and it is committed before anyone reads E-0161 score logs. Then decide with Lorenzo whether the negative r -> h effect gets its own test and whether E-0162 enters F-034.

2026-12-02 (sera): PLAN-023 (draft, research/plans/active/PLAN-023-thesis-decision-and-frozen-confirmation.md). E-0160 already run and read (rule 1 SUPPORTED, rule 2 CONTRADICTED; out in ~/e0160/out). E-0161 running, score runs automatically. Exact next action: Lorenzo approves A5 (PLAN-023 step 0) and it is committed in PLAN-022 BEFORE anyone reads E-0161 score logs/metrics.

2026-12-02: E-0160 (elicited harm judgement under h vs r, 12 templates, Llama only; approved by Lorenzo) preregistered, code frozen. tmux `e0160` waits for an idle GPU (all 8 taken by another user's vLLM at 16:38), then gen + score; status in /mounts/work/lorenzo/llm-jb/plan022/logs/judge.out. Exact next action: when judge.out says OK, read plan022/judge/llama3_8b_instruct/metrics.json, apply the preregistered rules in the E-0160 report, write results. E-0158 already CONTRADICTS H1 on all three models. E-0156 human labels still pending.

2026-12-01: E-0154 and E-0155 complete and scored (reports: experiments/E-0154*, E-0155*). h perp r: Llama 4/4 EST hold, Gemma 4/4, Qwen13 1/4, Qwen16 (secondary) 4/4; clamp through r CONFIRMED for Llama HR, Gemma BC/HC, Qwen13 HR; others PARTIAL or not; Qwen16 BR invalid (clamp-label agreement .89, Codex round 21). Scorer fixes pending (hfull randoms, n/a labels).
Qwen primary block is now 16/17 (PLAN-022 A4, Lorenzo, post hoc). Exact next action: Lorenzo labels plan022/audit/audit_lorenzo_40.html -> save lorenzo_40.csv there -> score E-0156 (17/20 rule). Then rewrite F-016/F-033/F-034/E-0149 wording with Lorenzo's approval. Optional proposal not approved: judge harm without answering, to test whether h moves the model's own harm judgement.

Previous (2026-12-01, superseded):
2026-12-01 (amendment A3): E-0154 (confirm, GPU 3-5) and E-0155 (clamp, GPU 0, 1, 6) running in tmux, log /mounts/work/lorenzo/llm-jb/plan022/logs/confirm.out;
resume with /mounts/work/lorenzo/llm-jb/plan022/run_confirm.sh MODEL confirm|clamp GPU (skips finished batches). E-0153 done. E-0156 waits for Lorenzo's
lorenzo_40.csv (in plan022/audit/). Then: apply the preregistered rules in the E-0154/E-0155 reports (clamp read only where E-0154 holds), rewrite
F-016/F-033/F-034 and E-0149 wording with Lorenzo's approval, notebook entry. Codex round 20: reports/review-notes/codex-plan022-2026-12-01/.

Previous:

PLAN-022 (2026-11-30, approved by Lorenzo, in progress): research/plans/active/PLAN-022-layer-selection-multisource.md.
Phases 0-3 done (E-0143..E-0147, F-034; reports written). Layers alpha 8, span A: k_h/k_r Llama 10/11, Gemma 16/17, Qwen 16/17. Exact next action (decide with Lorenzo): judge issue on HR under -h (WildGuard vs explicit refusal), then phase 4 (512 tokens, new prompts, Zhao, A0, norm control, r clamp). It subsumes the
phase 1b sweep and Llama h_FE uniformity item below.

Decide with Lorenzo whether to make Llama uniform with Gemma and Qwen: set `h_dir="fe"` for Llama in scripts/plan_model.py
(new base folder and experiment IDs, preregistered) and rerun the phase 1b sweep, the phase 2 harm steering and the phase 4
r clamp with h_FE. Then run the source-label 512-token clamp on Qwen so the clamp row is comparable across models.

Earlier queues (PLAN-012, 014, 018-020): `git show archive/pre-three-model-core:context/NEXT.md`.
