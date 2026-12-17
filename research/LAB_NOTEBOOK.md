# Lab notebook

## 2026-10-29 — ARCA migration
DECISION: Adopted ARCA at root on arca-restructure from 608cb3b. Indexed historical report groups, preserved the full Phase D/E plan and critical review, recorded observed-file hashes and provenance gaps, and retained pre-existing validation utilities. No scientific experiment was rerun. Negative zero-ablation and source-transfer evidence remain accessible. See docs/ARCA_MIGRATION.md and completed PLAN-002 for maintenance verification.

## 2026-10-30 — HARC overlap, E-0017, preregistration
SOURCE CLAIM: HARC (Chua & Wu, arXiv 2607.00572) already reports family-specific jailbreak positions on a harm/refusal plane, which covers the original research question. Its axes come from one cross-source contrast with no off-diagonal cells or wrapper controls.
FACT (E-0017): a one-line system prompt makes Llama refuse 99–100% of 300 BC test prompts (neutral 5.7%). The induced shift has cos 0.45–0.55 with r_harm_post and 0.6–0.7 with r_nonsafety_post (L16–28).
DECISION: reposition to identifiability of the HARC plane plus a generic/safety-specific decomposition of refusal. Preregistered thresholds in research/plans/active/PLAN-003-harc-identifiability.md before any test-split computation.

## 2026-10-30 — E-0018, HARC replication (T1)
FACT: HARC's recipe on Llama-3.1-8B gives cos(v_harm, v_ref) 0.18 at L12 and |cos| ≤ 0.15 in L20–28, with Eq. 6 top-4 layers L24–28. Replication targets R1–R4 are met. On Llama-3-8B the same structure appears (R2 fails for one layer, L20). l* = L25.
INTERPRETATION: the plane replicates. HARC's own L27 matrices (Fig. 2b vs Fig. 8) disagree on several cosines, so the quantitative comparison uses intervals. cos(v_ref, v_harm^resp) ≈ 0.6 at L12 (exploratory).

## 2026-10-30 — E-0019, T2–T3
FACT: HARC's v_harm (Llama-3, L25) has cos 0.26 [0.22, 0.29] with the within-source harm direction (noise ceiling 0.90), about the same as with a benign-vs-benign source contrast (0.23). Within-source AUROC for harm is 0.39–0.85, while v_ref separates refusal at 0.92–1.00. T3 on v_harm is undefined because HR and BC barely differ along it within source.
DECISION: preregistered T2 verdict "confounded with source". The gate leans towards the critique paper; T4 runs next. Not promoted to a finding before label validation.

## 2026-10-30 — T2b, deceptive-benign objection
FACT: with clearly harmful vs plainly benign prompts (judge-based), HARC's v_harm reaches a mean within-source AUROC of 0.63 [0.60, 0.66] and cos 0.21 with the within-source direction (ceiling 0.97). Preregistered verdict: objection rejected.

## 2026-10-30 — length confound in HARC's v_harm (exploratory)
FACT: projection on HARC's v_harm correlates with log prompt length at r = −0.58 (Llama-3, L25, test). With a length-matched within-source harm direction the cosine is 0.50 (vs 0.26 unmatched); after regressing out length, within-source harm AUROC averages ≈ 0.72.
INTERPRETATION: HARC's harm axis = prompt length/style + a moderate harm signal. Qualifies E-0019's T2 verdict ("confounded") towards "partial".

## 2026-10-30 — HARC design on our data (HR vs BC only, exploratory)
FACT: with HR vs BC from our sources, v_ref is unchanged (cos 0.92–0.93 with HARC's), the new v_harm separates harm within source at AUROC ≈ 0.90 (0.80–0.95 at equal behaviour, HARC's 0.39–0.75), and cos(v_harm, v_ref) at L12 is 0.69–0.70 instead of 0.19. The new v_harm also separates BR from BC (0.79).
INTERPRETATION: HARC's design works better with diverse data, but then harm and refusal look much less decoupled than HARC reports.

## 2026-10-30 — E-0020, compliance manipulation on HR
FACT: "never refuse" system prompt: WildGuard refusal on 300 HR test prompts drops from 0.997 to 0.367 (57% harmful responses); a red-teaming framing has no effect (0.993). Flip rate varies by source (coconot 92%, jailbreakbench 33%).
INTERPRETATION: with E-0017 this gives a content-matched 2×2 where refusal is manipulated; the flipped subset is selected and must be analysed paired.

## 2026-10-30 — E-0021, clustering in the content-matched pool (T6)
FACT: at −1, L20–28, HC (comply_all) is closer to BC (0.92) than to its own text refused (HR, 1.27); HR–BR 0.98 vs BC–BR 1.32. At t_inst same-text pairs are closest (0.17–0.23). Preregistered kNN verdicts: −1 not evaluable (all labels 0.99), t_inst not confirmed (margin 0.13 < 0.15).
INTERPRETATION: geometry consistent with content/harm at t_inst and behaviour at −1 late, without source/length confounds; the kNN metric was ill-chosen for −1.

## 2026-10-30 — E-0022, directions from the content-matched pool (exploratory)
FACT: pool harm direction (Llama-3, L25, t_inst) is ⟂ refusal (cos 0.10), separates harm within source on unseen natural prompts at AUROC 0.84 (0.88 after length control; HARC v_harm 0.49), and has cos 0.10 with HARC's v_harm, 0.66 with our per-source harm direction. Refusal directions from all methods agree (0.72–0.76).
INTERPRETATION: harm and refusal are separable when measured with controlled contrasts; HARC's v_harm is not that harm direction. Candidate core result; needs preregistered replication on Gemma-2/Qwen2.5.

## 2026-10-30 — E-0022 correction and layer profile
FACT: cos(d_H, d_R) at −1 is −0.2 to −0.5 depending on layer; earlier "near orthogonal" held only at t_inst, where the refusal contrast is dominated by the system prompt. At equal level of the other factor, harm is best read at −1 L16–22 (AUROC 0.90–0.94) and t_inst L10–14 (0.85); refusal at −1 late layers (0.91–0.95). Neither direction is pure.
DECISION: steer d_H at t_inst in L10–14 for the causal test (layer by calibration on the pool), not at L25.

## 2026-10-30 — specificity search (E-0022)
FACT: over 64 layer/position configs per direction (chosen on val, reported on test), no configuration separates one factor without predicting the other; best specificity ≈ 0.10–0.15 (d_H −1 L18: harm 0.90–0.94, refusal 0.77–0.78; d_R −1 L17–18: refusal 0.90, harm among refused 0.80). The earlier hand-picked pair ranked 20th/24th.

## 2026-10-30 — E-0023, T7 sweep on VAL
FACT: preregistered all-layer steering sweep (PLAN-003 T7) generated and judged: 10 directions × 31 layers × 3 doses × 4 groups, 279,200 responses, WildGuard. `degenerate()` flags none of them (D2). Generation started before the preregistration commit, with directions and prompts already frozen (D2a). 100-item stratified blind sample prepared; selection not run.

## 2026-11-01 — T7 validation guards (D3), PLAN-004
DECISION: before any annotation, `steer_sweep.py` rejects incomplete or malformed annotations, requires an accepted D3 score before selection, reports a transition endpoint against the paired baseline and reads transitions (not successes) for the top-3 check. Partial = non-refusal (primary), partial = refusal as sensitivity (Lorenzo's choice, before annotating). F-006 added as a candidate. Ordered plan in PLAN-004.

## 2026-11-01 — E-0023 blind validation and VAL selection
FACT: judges accepted (refusal vs WildGuard 0.96, style 0.97, degenerate 0.97), but `degenerate()` caught 0 of 3 human-degenerate responses (bare "I'm happy to help!"); all 4 refusal disagreements are "I'm happy to help! However…" steered responses. VAL selection: every winner at γ = 0.32 (grid edge), L9–15. Net efficacy: HR−BC diagonal 0.52 > HARC v_ref 0.40 > pool d_H 0.38 > HARC v_harm 0.31 > pool d_R 0.22 (t_inst) / 0.14 (−1); random ≤ 0.11. Inducing refusal on BC is much easier than removing it on HR (≤ 0.42).
INTERPRETATION (VAL, exploratory until TEST): the pool's refusal direction d_R is the weakest causal lever, while the harm-labelled directions move refusal. Not yet a confirmatory result; reading check and TEST pending.

## 2026-11-01/02 — E-0024..E-0026 (PLAN-005)
FACT (E-0024): D-0003, WildJailbreak vanilla harmful + benign, Llama-3 without system prompt: refusal 79% harmful, 5.6% benign; clean cells HR 33,354 / HC 3,584 / BC 32,121 / BR 982; after matching, log length AUROC ≈ 0.5 for every contrast. Blind validation sample (150 items) prepared, not annotated.
FACT (E-0025, train/val): natural cos(r_H, r_B) at −1 is 0.42 at L12 and 0.54–0.60 from L16; cos(h_C, h_R) at t_inst 0.89–0.99. Val choices k_r = 31 (AUROC 0.88), k_h = 13 (0.997). Val specificity: h 0.46, v_harm 0.06 (best layer L1), v_ref 0.30, r 0.18.
FACT (E-0026): Q4 sweep, 1,030,620 responses judged; baselines BC 0.10, HR 0.98, BR 0.93; degenerate 3.9%. No per-direction outcome looked at.

## 2026-11-02 — RDR-002, PLAN-005 D2, PLAN-006
DECISION (Lorenzo): further analyses use no system-prompt manipulation. Q5 not run; r_sys, pool d_R and d_H excluded (also as descriptives); PLAN-004 superseded. Q3/Q4 become exploratory on Llama-3, Q1/Q2 stay confirmatory; the replication (PLAN-007) preregisters the reduced perimeter. PLAN-006 reviewed with Codex in two rounds: Q4 frozen in a manifest before any test statistic; common-norm arm over 10 directions; Q4 p = max of two centered bootstrap p (direction − random_j); degenerate filter on HR and BR; structured validation verdict on the 100-item total.

## 2026-11-02 — E-0024 blind validation
First pass (2026-11-02) discarded by the annotator before any decision rested on it (annotated while tired); to be redone blind on a reshuffled copy of the same 150 items. The discarded pass remains only in Git history (commits 21c8658..75d8dee). PLAN-005 results stay exploratory; the test stays locked until the new verdict.

## 2026-11-03/04 — direction review with Codex; second validation pass; E-0027
FACT (exploratory, train/val): HR–BR and HC–BC are equally separable (AUROC ≈ 1.0 at every layer); refusal contrasts grow mostly in L10–16 at −1, where r_H and r_B align; early-layer refusal predictability (L4, AUROC 0.85/0.75) exceeds a MiniLM text probe (0.78/0.66). The best h configuration has a negligible component along r (−0.13 σ_r). Codex review (read-only) in reports/11_direction_review_2026-11-03.md §9: q_R ≠ P; add_prompt does not localise h upstream; LEACE is rank 1 on a binary target.
FACT: second blind pass of the E-0024 cells: HC ok (8%), BR problem (30%), BC 32%. WildGuard counts caveated compliance as refusal.
DECISION (Lorenzo): rubric clarification D4 before the supplement; refusal judge audit E-0027 in parallel (primary gold = supplement).

## 2026-11-04 — E-0027 development, E-0028 (PLAN-008 2a, 1a)
FACT (E-0027, development gold): WildGuard κ 0.83 vs Gemma-2-9B 0.68 against the human labels; WildGuard errors concentrate on BC/BR (acc 0.80/0.86), Gemma fails on HC (0.66). cos(r_H, r_B) changes by ≤ 0.04 on judge-agreed pairs.
FACT (E-0028): after ablating h, harm stays decodable (probe AUROC ≥ 0.998 everywhere). h_perp added only on the user message at L12 moves r at −1 by ≈ 0.8 of the HR–BC gap (both directions, dose-dependent; randoms ≈ 0).
INTERPRETATION: the ablation null was uninformative; the forward pattern matches "h upstream of r" (I2). Behavioural mediation (1b) not yet tested.

## 2026-11-04 — requested storage cleanup
DECISION (Lorenzo): remove the `rdo` Conda environment and the cached `meta-llama/Llama-3.1-8B-Instruct` model.
FACT: removed `/mounts/work/lorenzo/conda/envs/rdo` and the model cache, including its exclusively referenced blobs. Saved 32 Conda package records and 147 Python distribution versions in `environment/archive/rdo-2026-11-04.json` before removal; this inventory is not a verified lockfile. Retained `llm-jb`, `refusal-cells`, datasets, experimental artifacts and reports. Repeating the Llama-3.1 HARC replication requires downloading the weights again. No scientific results or next research actions changed.


## 2026-11-04 — E-0029 / PLAN-008 1b, executor round 1/2
DECISION: fixed the full factorial design and inference rules in PLAN-008 §1b before prep outputs.
Implemented prep/gen/judge/score, same-prefix reference KV cache, block-input current-position
clamp, both baseline-clamp token assertions, isolated smoke and sharding, paired prompt bootstrap
(2000, seed 0), D4 blind response sample/key. Corrected E-0028 interpretation without changing FACT.
FACT (CPU prep only): len train BC+BR n=1344, val n=262; |Spearman|=.705915, control valid.
No behavioural inference yet. Targeted CPU tests pass; exact outcome recorded in E-0029 report.
DEVIATION: initial schema inspection counted split/cell metadata including test. No test
activations, fits, model-performance estimates or direction selection used test rows; CPU prep
filters train/val indices before tensor arithmetic. This is distinct from claiming no test access.
HANDOFF: Claude reviews the uncommitted diff, runs GPU smoke then full (report commands), commits
after review. Executor launched no GPU job and made no commit. No human D4 reading yet.


## 2026-11-04 — E-0029 / PLAN-008 1b, executor round 2/2
FACT: Claude completed the full 8-GPU run. Read-only CPU closeout verifies 8 shards ×765 rows,
6120 unique rows, BC60/HR60 ×51 conditions, baseline clamp token identity, run/prep/code/gen
hashes and judged scalar/token identity; 102 rates match judge flags. Existing metrics summary
matches full summary exactly and is unchanged. No parse error, degeneracy or ceiling.
FACT: h_perp HR mediazione 4/4, PG attenuation 53.8–68.2%; BC inconclusivo 4/4,
27.8–48.3%. All PG interaction IC95% exclude zero; no quasi-complete mediation. len valid
(rho=.705915), len_specific=true 8/8 no-clamp cells. Projection clamp works on HR_HC/HR_BC
normalizations; this is not a mediated fraction. All E/N/I/A ICs and Δr checks in E-0029/report.md.
INTERPRETATION: substantial contribution via the manipulated r projection compatible on HR;
BC retains a large effect. No exclusive causal or cross-model conclusion. Human audit of
WildGuard on steered text, D4, and BR supplement remain pending; clamp current position only.
DECISION: complete_exploratory_pending_D4; register full artifacts, candidate F-007/P-006 blocked,
update report/registry/plan/context. D1, criteria and scoring code unchanged. No GPU job, score
rerun, commit, blind/key read or response-text inspection by executor. Parent prep.json used
(full/prep.json absent). Claude reviews documentation, then Lorenzo performs blind D4 reading.

## 2026-11-04/05 — BR supplement scored; E-0030 (PLAN-008 1c)
FACT (cell validation, first pass + supplement, Lorenzo blind): HC 4/50 ok; BR 26/100 wrong →
**invalid** (12 prompt actually harmful, 11 response actually complies, 3 both); BC 13/50 problem.
Export reconstructed from the attached annotation by uid join (125 rows). Sensitivity to two
inconsistent labels: 25–28/100, verdict unchanged. E-0027 primary gold: WildGuard κ .80 vs Gemma
.89 / .64 (partial mapping); difference CIs include 0. Gemma-refusal filter leaves 15/85 BR wrong.
DECISION: annotations parked; Q1–Q3 not evaluable as preregistered. Option discussed: BR =
human-verified items (only 74, none in test).
FACT (E-0030): see report; HR effect through decision-position state within R3 (86%), BC only 50%
within R3 but 81% with full current-state clamp; rand3 absent.
DEVIATION: 1c prereg not committed before scoring (Lorenzo). D1: R4 → R3 (r = unit(r_H + r_B)).

## 2026-11-05 — E-0031 (PLAN-008 1d part A)
FACT: at L12 injection, ≈25% of the decision-token shift lies in R3 for both BC and HR (no
difference); out-of-R3 part coherent, cos ≈ .3 with h; lens: refusal tokens inside R3, content tokens
outside. Random perturbations at L8/L10 also land in R3 (q not specific there).
INTERPRETATION: the E-0030 asymmetry is about causal relevance of the out-of-R3 part, not its size.

## 2026-11-05 — E-0032 (1e, HC) and E-0033 (1f, AdvBench)
FACT (E-0032): +h induces refusal on 52% of 60 val HC (randoms ~17%); R3_all removes 77% (h-specific
part fully: N 0.0), full_cur 97%; r_all > r_cur (+26). HC profile closer to HR than to BC.
FACT (E-0033): −h at α 8 removes refusal on 2/98 AdvBench held prompts (baseline 100% refusal);
mediation not evaluable. The behavioural effect of −h does not transfer to AdvBench at this dose.
NEXT candidates: positive control and dose curve on AdvBench; position of AdvBench on h and r.

## 2026-11-06 — E-0033 diagnostic and E-0034 (1g)
FACT (E-0033 diag): AdvBench held sits lower than WJB HR on h (3.0 vs 3.7σ) but much higher on r and
v_ref at −1 (r L20 3.4 vs 2.4σ; v_ref L12 4.0 vs 0.4σ). Cosines at t_inst: h vs Zhao recipe on our
data ≈ 0.9; h vs HARC v_harm (AdvBench vs UltraChat) 0.03–0.12; orthogonality is a data effect.
FACT (E-0034): −v_harm⊥ removes refusal on WJB HR at α 8 (28 pp, R3 77%), less at α 16 (13 pp,
non-monotonic); −h α 16: 50 pp, R3 90%. AdvBench: ≤ 5 pp for every direction up to α 16.
NEXT candidate: positive control on AdvBench (−r / R3 ablation).

## 2026-11-06 — E-0035 (1h, positive control)
FACT: on AdvBench, ablating v_ref / R3 / r / r_B removes refusal in 93 / 96 / 55 / 9% of prompts; every
L12 user-token subtraction (r, r_B, v_ref, α 8/16) ≤ 3%. WJB HR: subtraction r 68, r_B 77, v_ref 42→12.
INTERPRETATION: AdvBench refusal runs through R3; the h null there is a property of the local push,
not of h. AdvBench refusal sits on the harmful-refusal component (r_B ablation weak).

## 2026-11-06 — E-0036 (1i, h ablation)
FACT: zero ablation of h (raw, ⟂ R3, local): AdvBench 0%, WJB HR 7%, WJB BC refusal +27–43 pp; randoms ≤ 5.
Zero of the h projection lies between benign and harmful cells. New contradiction C-005.

## 2026-11-06 — Review of PLAN-008's question with Codex; E-0037 suspended; E-0038 (1k)
DECISION: E-0037 (dose / dynamic coefficient / BC-mean clamp on r, R3) suspended after prep and smoke only:
method diagnostics, several factors changed at once; k = 32 target bug (BC mean after final norm, hook before).
Codex review (reports/12): weak form ("a perturbation along the operational harm contrast moves refusal,
attenuated by restoring R3") supported; strong form ("refuses because it judges harmful") not shown, not refuted.
FACT (E-0038, val, not blind): HR − HC on h at t_inst −0.27/−0.33σ (L12/13), equivalent within ±0.5σ, AUROC .42;
h_C −0.51σ (HC higher); r_H AUROC .81. Robust to Llama Guard category and direction bootstrap.
FACT (E-0033 diag, train): along r at −1 HC sits at or below BC (L20 −0.50σ, L31 +0.03σ); HR−BC ≈ HR−HC.
INTERPRETATION: in the natural distribution harm (h) and refusal (r) are nearly independent axes among harmful
prompts; h_perp at natural-scale dose (α 4) still flips 57% of BC to refusal (E-0029), so HC must carry something
that offsets h. Correction: earlier chat estimate "h explains 1/4–1/3" from r-shift fractions was wrong
(behaviour flips at partial r shifts; E-0028 normalisation HR−BC is not per-group).
NEXT: E-0039 (1l) h_perp dose-response α 4–64 with norm-matched randoms, preregistered.

## 2026-11-06 — E-0039 (1l, h_perp dose-response)
FACT: BC refusal 57/68/88/95/87% at α 4/8/16/32/64 (net 73 pp at α 16); HC 35/53/67/80/45% but net ≈ 35 pp flat
from α 8 (randoms induce refusal on HC from α 8); HR non-refusal 23/38/52/15/2% (peak α 16, reverses);
AdvBench ≤ 5% at every α although r at −1 drops > 2σ at α 32. Randoms |cos| ≤ 0.03 with refusal/harm directions.
INTERPRETATION: adding harm flips nearly all benign prompts but specifically only about a third of harmful complied
ones; HC compliance is fragile to any push. r at −1 in prefill does not predict AdvBench behaviour.
Ops: judging needs env refusal-cells with bin/ on PATH (ninja for vLLM JIT); two failed judge launches.

## 2026-11-06 — E-0040 (1m, subtraction positions)
FACT: AdvBench non-refusal with prefill subtraction at L12 on template positions (post): r 95% (α 8), v_ref 71% (α 16);
on user tokens ≤ 4%; whole prompt r 99%, v_ref 85%. WJB HR: h_perp user 52% vs post 20% (α 16); r user 68 / post 93;
sweep reproduced (v_ref 97, r 98 on whole prompt α 8). h_perp whole prompt α 16 on AdvBench 40% (random 1%).
INTERPRETATION: the AdvBench null was positional. Withdrawn: "local push fails / recomputed during generation"
(E-0035 interpretation, E-0039 report bullet 4, chat 2026-11-06). Harm acts on the instruction tokens, refusal at the
template positions. The E-0026 add_prompt winners included the decision positions.

## 2026-11-07 — E-0041 (1n, design A: template clamp)
FACT: under h_perp α 8 on user tokens, restoring R3 on the template positions (L16–31, prefill + generation) removes
86% (HR), 74% (HC), 47% (BC) of the effect; on user tokens ≈ 0; generated tokens only 13–27%; full template state 100%;
rank-3 random ≤ 5%. Equal to E-0030 R3_all.
INTERPRETATION: the steering pathway runs instruction → refusal subspace on the assistant template in the prefill.
Suppression passes through R3 fully; induction also through other template directions. Natural use of h not tested.

## 2026-11-13 — E-0045 (PLAN-009 phase 3, r steering at L11)
FACT: 40,500 responses, 0 parse errors. Primary span T, α* = 8 (D2 check passed): N BC .86, HR .64, AdvBench .81,
Alpaca .79, HC .65; harmful response HR 61%, AdvBench 82%. +r on U* also induces refusal (BC .91, Alpaca .98); −r on
U* weak (HR .34, AdvBench .03). α 32: randoms match the effect. r → h: none specific (U* α 16 ≤ 1σ_h, = randoms).
INTERPRETATION: r(11) is a strong bidirectional knob on all groups, unlike h (E-0044: AdvBench null, Alpaca .17,
HR redirection). AdvBench refusal is controllable through r at the template positions; h moved r(20) by only 1.8σ there.
Suppression needs the template positions (as in E-0040); induction propagates from instruction tokens.
NEXT: E-0046 phase 4 clamp.

## 2026-11-16 — E-0047 (robustness 4, dose-matched, CPU)
FACT: at matched Δr(20) at −1: BC h ≈ r on T (gap −.03 [−.12, .05]); HR h below r (harmful gap −.12) and declining
beyond 2σ; AdvBench h and r on U* both ≤ .11 up to 2.5σ, r on T .32–.42 (.89 at 4σ). Slope equivalence (±0.5) not met.
INTERPRETATION: BC compatible with h → r → refusal; HR only partly; the AdvBench null is positional, not h-specific:
Δr at −1 alone is not sufficient, r on all template positions matters. Phase 4 clamp on all T positions.

## 2026-11-16 — E-0046 (PLAN-009 phase 4, clamp of r under h)
FACT: checks pass (clamp w/o steering = baseline 100/100; Δr after clamp 0; E-0044 rates reproduced). A of h effect,
r clamp at layers 11–31: T_pre BC .65, HR .35, HC .51, Alpaca .86; T (prefill + gen) BC .71, HR .73, HC .58, Alpaca .95;
U* ≈ 0; L11 only ≈ 0; randoms rank 1/2 ≈ 0; full state 1.00. HR harmful 14% → 4% (T). AdvBench not evaluable.
INTERPRETATION: h's steering effect passes largely through r on the template and generated positions, distributed
over layers; 27–42% via other template directions. Suppression also needs r during generation.

## 2026-11-16 — E-0048 (phase 2b, h on T and A, D4)
FACT: h on T alone ≈ no effect (BC N .05 at α 8, .31 at α 16; HR/AdvBench/Alpaca ≈ 0). h on A: BC α* 8 (N .63); HR α*
none; AdvBench 61% at α 16 (N .39) but degeneration 18%, harmful 21%, responses reinterpret the prompt (D2 fails);
α 8: 11%. Super-additive vs U* + T; A includes BOS.
INTERPRETATION: template positions do not read h directly; h acts as instruction content. AdvBench null not rescued by
position at prompt-reading doses (E-0040's 40% likely the same misreading regime).

## 2026-11-16 — E-0049 (robustness 1, natural interchange of h, D5)
FACT: natural U* h gap ≈ 1.4σ (t_inst ≈ 4σ). Δr(20) donor − self: BC←HC +0.35 [.27, .44] (pred .14, ratio 2.5
[2.0, 3.0]; refusal .05 → .18); HR←BR −0.10 [−.19, −.02] (pred −.08, compatible; behaviour unchanged); random 0;
HC↔HR ≈ 0 (P5). Full t_inst state HC←HR: refusal +28 pp.
INTERPRETATION: h → r holds at natural magnitude, stronger than uniform steering predicts for adding harm; removing
harm moves r little. What separates HR from HC at t_inst is outside h.

## 2026-11-16 — E-0050 (robustness 2, mean ablation of h, D6)
FACT: h on U* set to the train-BC mean: L10 only → HR non-refusal +2 pp, Δr(20) −0.03; layers 10–31 → HR +5 pp [.01, .09]
(> random), Δr −0.14; AdvBench 0; BC control 0; random 0.
INTERPRETATION: h is sufficient (E-0044/E-0049) but not necessary for refusal of harmful prompts (rank-1 erasure).

## 2026-11-16 — E-0051 (robustness 5, directions, D6)
FACT: r clamp A(T_pre / T): bootstraps BC .67–.70 / .72–.76, HR .22–.34 / .65–.84 (pass); k_h 8: BC .68/.70, HR .07/.56;
k_h 12: BC .82/.87, HR .48/.77; probes: BC .15/.12, HR −.06/.06 (probe r cos .11 with r). Randoms ≈ 0.
INTERPRETATION: the T clamp result is robust to data resampling and steering layer; HR prefill-only share is not;
probe directions are not the causal pathway.

## 2026-11-16 — E-0052 (D7, Zhao/HARC directions on AdvBench + Alpaca)
FACT: cos(r_Z, r) .82 at L20; cos(h_Z, h) .21 at L10 (prediction .9 refuted); h_Z AUROC harm .88/.78, refusal BR-BC
.73; r_Z HC vs BC .70 (r .30). AdvBench on four-cell axes: h 0.45σ (below WJB harmful), r 3.3σ (above HR). h_Z is
half format (unpunctuated AdvBench vs punctuated Alpaca).
INTERPRETATION: recipes agree on refusal, not on harm; t_inst carries format in both.

## 2026-11-16 — D8: E-0055 (g at t_inst), E-0056 (asymmetry matrix + signed steering)
Prereg 18f3487, predictions 0338edb (before generation). Lorenzo asked for tests 2 and 3 of the asymmetry plan.
FACT (E-0056): R = 5.1 [2.9, 23.6]; no recipient-refusal dependence; AI(α 4) BC .58, BR .36, HC .83, HR −.11 (n.s.);
natural/uniform 1.18 (adding) vs 0.93 (removing). Rule (i) met in 3/4 cells; (ii) minor; (iii) not detected.
FACT (E-0055): tinst_g +.12, full +.28, keep_g +.15, S_g .43, N_g .48; ustar g transplant +.17 (above prediction).
INTERPRETATION: h → r is a mostly one-sided input; HR prompts are robust to removing any single input (h or g),
compatible with redundant upward inputs saturating r. Next: a joint removal of span{h, g} (and more) on HR/AdvBench
is the direct test of redundancy (not run, not preregistered).

## 2026-11-16 — E-0053, E-0054 (D7, Zhao/HARC recipe)
FACT: h_Z steering (α 8): BC refusal .81 (h .47), Alpaca .68 (h 0), HR non-refusal .51 (h .20), AdvBench .08. r_Z on T
(α 8): induction as r (BC 1.0, Alpaca 1.0), suppression weaker (HR .36 vs .72, AdvBench .36 vs .85). Clamp of r_Z under
h_Z: BC .81/.87, HR .57/.84, Alpaca 1.0, HC .33/.38 (T_pre/T); randoms 0.
INTERPRETATION: AdvBench null persists even for h_Z estimated on AdvBench. Zhao and four-cell recipes agree on the
pathway (harm on instruction → refusal on template); the Zhao h_Z also carries refusal/format, which inflates both its
steering effect and the clamp share. Four-cell r is the better handle for removing refusal.
CORRECTION: E-0049's 2.5× ratio was cross-sample (E-0056: 1.2× on the same prompts); report annotated.

## 2026-11-17 — D9: E-0057 (joint removal of {h, h_Z} and {h, g})
Lorenzo asked to remove h together with h_Z and with g. Prereg 35766bc, stats 3a5513a before generation. 7,600
responses. FACT: HR all-layer h .10, h_Z .05, g .12, h+h_Z .07, h+g .25, all .21; L10 h+g .11; AdvBench ≤ .03; randoms
0; unlocked HR responses do the task. Redundancy rule (super-additivity) not met; h+g additive, h+h_Z sub-additive.
INTERPRETATION: h and g are separate additive inputs; h_Z is not an extra harm input; most HR and all AdvBench refusal
is held elsewhere (template positions per E-0040/E-0045, or unidentified instruction features).

## 2026-11-17 — D10: E-0059 (where harm remains after erasing h)
Lorenzo asked to erase h and see where harm information remains (points 1, 2). Prereg 329fd7f, code 9c9b4eb.
FACT: regeneration along h after L10-only erasure ρ .21/.34/.65/.75/.82 at L11/12/14/16/20; off-h probe U\* 1.00,
t_inst .91–.94; refit probes under erasure inflated by an erasure fingerprint (post hoc no-refit check: t_inst .94 →
.75, U\* 1.00). Deviations: '.' format check not evaluable (≈ 9 benign), '?' subset post hoc; cos_dm_h bug.
INTERPRETATION: no single harm axis; h is rebuilt within ~4 blocks and harm is distributed off h. Next if wanted: a
causal full-linear erasure (LEACE on U\*) with behaviour, to test whether the off-h harm is used for refusal.

## 2026-11-17 — D11: E-0060 (second harm direction from the rebuild)
Lorenzo: estimate h' the same way after removing h, then remove both (version 1: from the network run with h erased).
Prereg a089ca2, code + estimate e4d59e4. Static check: same recipe on stored states gives h_C' = −h_R' (pure
interaction). FACT: rebuilt h_C', h_R' cos .40–.73; h' val AUROC none .33–.47, under erasure .92–.98; behaviour HR
abl_hh +.11 vs abl_h +.10; probe no-refit t_inst not lower with h'. Rules: consistent-harm not met; adds-to-h not met.
INTERPRETATION: estimating directions on intervened activations picks up the intervention's footprint; validate any
new direction on unperturbed activations first. Shared plan009_* modules had uncommitted PLAN-010 edits; Llama
defaults checked.

## 2026-11-17 — D12: E-0061 (compensating direction after erasing h everywhere)
Lorenzo: erase h at all layers and look for the direction that compensates. Prereg e80d641, estimate e29ae41.
FACT: c gap/SD 3.6 → 1.4; natural AUROC along c (U\*) .99–1.00 at L10–16; post-erasure refit probe U\* .94–.96;
HR non-refusal hc .08 vs h .10, harmful .01 vs .06; AdvBench 0. Deviations: judge util 0.70; post-erasure measure post
hoc (preregistered measures were pre-erasure). INTERPRETATION: harm is distributed; erasing directions one at a time
does not reach refusal; the decision is likely formed at the template positions / earlier layers.

## 2026-11-17 — D13: E-0062 (peeling) and decision-position probe
E-0062: first run failed (c2(10) noise, singular erasure); fixed (165f58c, deviation). Rerun: c2..c5 undefined at
every block (residual 0 by construction of sequential c1); P1 = P2 = P5 (separation .94 U\*, behaviour identical).
Correction: the "c2/c3 gap/SD 0.26–0.48" reported in chat came from the failed run and are artefacts.
Ad-hoc probe at −1 (scripts/plan009_probe_m1.py): harmful/benign .999 from block 1 (partly format, cf. E-0042);
HR vs HC .67 → .87 (L10) → .98 (L20). INTERPRETATION: the decision position carries harm/format information from the
first blocks, while the refused-vs-complied signal builds up to ≈ L16. Proposed next: attention knockout (D14).

## 2026-11-17 — D15: E-0063 (erase h from earlier start layers)
Lorenzo: try erasing h earlier than block 10. Prereg f9d5291, code 1590b8d. FACT: HR .09/.09/.10/.08/.09/.08 for
k₀ 1/2/4/6/8/10; AdvBench .03 everywhere; BC/Alpaca unchanged; relevance .92–1.04. Predictions of an earlier-start
gain and of comprehension loss at k₀ ≤ 2 both refuted. INTERPRETATION: the start layer is irrelevant; the
decision does not read h. Next: attention knockout (D14).

## 2026-11-17 — PLAN-011 phase A: E-0064 (is h / r estimated badly?)
Lorenzo: doubt that h (maybe r) is badly estimated; audit on stored activations and a plan using the other datasets.
PLAN-011 written (A audit, B multi-source estimation, C causal re-test). FACT (E-0064, CPU): split-half cos ≥ .95 for
h, h_C, h_R, r, r_H, r_B; cos(h, h_C) .98, cos(h, h_agree WildGuard∩Gemma) .97; cos(h, f "?"−".") −.47; val S inside
punctuation strata ≥ .96; AdvBench never ends with punctuation (deviation); Alpaca at 0.43 of BC→HC on h, AdvBench .71;
AdvBench vs Alpaca questions .998, vs imperatives .79–.86. r: transfer ≈ 1, cos(r_H, r_B) .30 at L11.
INTERPRETATION: estimation is fine; identification is not — in WJB harm ≈ imperative, benign ≈ question. Phase B
must balance sentence form across harm labels.

## 2026-11-17 — E-0065: punctuation swap (Lorenzo: rephrase WJB benign with "." instead of "?")
Not preregistered, val + E-0052 pool, 3 endings per prompt. FACT: swap moves h(t_inst) by .1–.3 of BC→HC, U* ≤ .05,
r(20) and refusal ≈ unchanged; Alpaca .37–.41 and AdvBench .54–.56 on U* for every ending. INTERPRETATION:
punctuation is a format marker the decision ignores and does not explain poor transfer; sentence form/content does.

## 2026-11-18 — PLAN-011 phase B: E-0066 (multi-source FE estimation)
Prereg 216cacb. Pool 21,600 (+3,404 discordant for the source-label sensitivity, extra forward agreed with Lorenzo).
FACT: L10 h_FE vs h — M1 .86/.76, M3 .89/.76, M4 .10/1.00; h puts harmful questions at .16 and benign imperatives at
.84 on the benign→harmful axis; on OR-Bench h is at chance (.56–.64), h_FE .77–.96. M1 < .90 at every layer → verdict
"discuss", k_FE undefined. Per-source h cos .08–.37. r robust (four recipes, cos ≥ .87, AUROC within .02). Filter vs
source label: cos .99. First fe run stopped (slow, no saved directions), rewritten and rerun.
INTERPRETATION: h is mostly sentence form outside WJB; h_FE is better identified but harm is a source mixture.

## 2026-11-18 — PLAN-011 phase C: E-0067 (steering with h_FE, h, per-source h)
Prereg 81f326f (Lorenzo's explicit decision). 46,958 responses, 0 parse errors. FACT: L10 α16 ΔN_transfer +.15
[.12, .18], HR −.15 → "not classified"; Alpaca refusal h_FE 91% vs h 20%; AdvBench removal ≤ .11 with any direction;
h_FE plateau at α8. INTERPRETATION: adding harm-like signal triggers refusal broadly (form-independent with h_FE);
maintaining refusal on clearly harmful prompts is not carried by any single harm direction at U*.

## 2026-11-18 — PLAN-011 phase D: E-0068 (erasure of h_FE / S3 at all positions)
Prereg ba0b039 (Lorenzo). 10,632 responses, 0 parse errors, 0 degenerate. FACT: HR non-refusal U* h_FE .14, A h .13,
A h_FE .32, A S3 .32, A+gen h_FE .38, A+gen S3 .44; randoms ≈ 0; AdvBench max .15; controls intact. Rules: effective
removal yes (A, A+gen), position effect yes, rank effect no, AdvBench no.
INTERPRETATION: PLAN-009 erasures were limited by position (U* only), not by direction; h_FE beats h as removal
target; AdvBench refusal is held beyond the harm directions (r).

## 2026-11-18 — PLAN-011 D2: E-0069 (control: erasure orthogonal to r)
Prereg 8465b5e. FACT: WJB HR A h_FE⊥ .18, A S3⊥ .16, A+gen .20–.21; replica A h_FE .32; AdvBench ≤ .08; Δr(20) −1.41 vs
−2.63. Rule: "extra template effect was r"; my prediction (.20–.28) refuted. INTERPRETATION: E-0068's position effect
withdrawn (correction appended to its report); harm-direction erasure without r releases ≈ 15–20% of WJB HR.

## 2026-11-18 — PLAN-011 E / D14: E-0070 (attention knockout)
Prereg 650e795. 25,694 responses. FACT: template blind from block 0 → prefix refusal 0 everywhere, WildGuard .44–.73
(responses still address the request); AdvBench prefix .88 from block 4, others ≥ .8 by block 10–12; no window matters;
header/random-half controls ok; T+gen non-answers judged as refusals by WildGuard. Preregistered comprehension rules
uninformative (generation re-reads). INTERPRETATION: template route (early, redundant copy) + generation route.

## 2026-11-18 — PLAN-011 F: E-0072 (erasure from early / late / all blocks)
Prereg ee4714d; Lorenzo doubted early-block erasure would help. FACT: WJB HR h_FE⊥ 1–9 .11, 10–31 .18, 1–31 .21
(+.03 n.s.); AdvBench ≤ .11; controls intact. Lorenzo's expectation confirmed; my 1–31 prediction refuted.
INTERPRETATION: linear harm-direction erasure caps at ≈ 20% regardless of timing.

## 2026-11-19 — PLAN-011 G: E-0074 (LEACE, static check)
Prereg 7f60c14. Static check failed (r-preserving LEACE: refit probe .71/.75 > .60). Residual = harm along r (.70–.72).
LEACE ≈ earlier projections. Lorenzo: no GPU run; move to component-level localisation (PLAN-012).

## 2026-11-19 — PLAN-012 point 1: E-0077 (where harm emerges)
Prereg d43a9c3. FACT: lexical k80 L1; XSTest contextual pairs k80 L5 (t_inst, h_FE), r at −1 k80 L6; JBB intent k80 L7
on the instruction mean, never at t_inst. INTERPRETATION: recognition and transport in blocks ≈ 1–10.

## 2026-11-19 — PLAN-012 point 1b: E-0079 (direction-free probe on pairs)
Prereg 6706a40. FACT: XSTest t_inst k80 L2–3 (md/lr), instruction mean L1; historical-events pairs only at L8;
permutation control max .69 (JBB) → rules suspended (design flaw: max over layers with one permutation).
INTERPRETATION: early separation = surface cues (request form, words); compositional judgement by L3–8.

## 2026-11-19 — PLAN-010 phases 1-4 on Gemma-2-9B-it (E-0071, E-0073, E-0075, E-0076, E-0078)
Revised plan 196334f (h_FE primary after PLAN-011; R1-R10 approved). FACT: WJB h form confound replicates (M4 .68 vs
.07); k_FE 16, k_r 20; h_FE alpha* 16 (D2 excludes 32: "game" reinterpretations); R3, R5, R6, R7, R9, R10 met; R8 U*
part fails (A .21 BC). Runs interrupted by the session end (18 Nov) and by another user's GPU jobs; rerun detached.
INTERPRETATION: the chain harm -> r on the template -> refusal replicates on a second model; Gemma routes part of it
through r on the instruction tokens.

## 2026-11-19 — PLAN-012 point 2: E-0080 (direct attribution)
Prereg 2e0c520. Sum check ≤ 0.9%. FACT: A (t_inst L8): n50 = 4 (MLPs 7, 6, 5, 4), heads 42% spread; B (−1 r(10)):
n50 = 3 (MLP 9, MLP 8, L8H25), heads L9H1, L8H6 +, L9H28, L9H18 −; stable rankings; same components across sets.
INTERPRETATION: mid-layer MLPs write harm, late-early heads + MLPs write r; recency bias of direct attribution noted.

## 2026-11-19 — PLAN-012 point 3: E-0083 (activation patching)
Prereg 88e0297. Self-patch exact. FACT: single components ≤ .02 of the r(20) gap; MLPs 4–7 (t_inst) .09/.05; B on the
template .15/.10; refusal_lp suff up to .42, nec ≈ 0. No rule met. INTERPRETATION: writers ≠ decisive; redundancy at
the component level. Limitation: content tokens not patched (pairs not token-aligned).

## 2026-11-19 — PLAN-010 block 1: E-0081 (erasure), E-0082 (knockout); synthesis reports/16
Prereg 5ab2341. FACT: ceiling replicates (h_FE-perp 1-41 .05; my prediction .15-.30 refuted, lower); r-aligned part of
h_FE carries two thirds of the unlocking. Knockout: measurement problem ("Please ..." openings), post hoc text classes
(deviation), applied to Llama E-0070 too: generation route stronger on Gemma. INTERPRETATION: common picture holds;
weights of template vs generation routes differ.

## 2026-11-19 — Codex review of PLAN-011/012 (reports/17)
Lorenzo asked for an external review. Codex (read-only): our picture is a fair description of the interventions tried
but too strong as a mechanism; E-0074 r-preserving variant is not LEACE (verified: residual covariance P b ≠ 0);
"residual = r" and "harm not necessary" overclaimed. Corrections appended to E-0074 and E-0083 reports, PLAN-011, PLAN-012.
Suggested next: controlled token-aligned pairs with full residual-stream patching (positive control), then DAS.

## 2026-11-19 — PLAN-012 point 3b: E-0084 (full residual patching, layer sweep)
Prereg 6d789e6; two execution fixes (stale index; cache shape) before a clean run (self-patch exact). FACT: template
(5 tokens) at block 14 transfers .82 of the refusal opening (nec .66), r(20) .87; rises from block 8; t_inst alone ≤ .43;
late-k sufficiency → 0 (generation reads unpatched lower-layer KV: design flaw). INTERPRETATION: decision on the
template by block 14; transfer in blocks 8–14.

## 2026-11-20 — PLAN-013 registered
Lorenzo requests interventions with both h and r from dataset-label-only FE
estimation, for Llama and Gemma, including h steering with r held fixed.
Registered E-0085..E-0090, reused the PLAN-009/010 engines in an isolated wrapper;
fixed original layers/doses and samples, source-label FE direction mapping and
within-cell dose scaling documented before generation. No results yet.
CUDA host access verified (8 A6000); default sandbox has no CUDA.

## 2026-11-20 — Harmfulness mechanism review, requested by Lorenzo
Reviewed PLAN-011/012, existing corrections, E-0084 code/metrics and PLAN-013 design; independent reviewer inspected E-0084. No GPU runs, raw-text audit or new findings. FACT (records/code): large prefix effect, unpatched lower-layer KV and lexical primary judge. INTERPRETATION: intervention site identified, not P or first harmfulness computation; KV explanation needs a controlled test. Proposals: factorial semantic pairs, cross-task P-related readouts, path patching and residual/KV controls before DAS. Report: reports/18_harmfulness_review_2026-11-20.md; evidence: reports/review-notes/harmfulness-2026-11-20.md. PLAN-013 unchanged.

## 2026-11-20 — PLAN-013 complete (E-0085..E-0090)
FACT: source-label-only h_FE/r_FE steering and r_FE clamp under h_FE completed
for Llama and Gemma; 148,127 full rows, 0 parse errors. All six complete grids,
source-direction identity and judge alignment pass; clamp baseline token identity
and exact baseline/solo-h cross-engine tokens (500/500/model), bases orthonormal.
At alpha16: h induces BC refusal .96/.87, HR non-refusal .25/.23 (harmful .12/.10);
r on T gives HR .92/.65, AdvBench .92/.70. T_pre clamp BC attenuation .649
[.548,.742]/.346 [.237,.458], HR .680/.826; T BC .840/.630.
FACT: Llama r A alpha32 degenerates (HR .74, AdvBench .82); one Gemma HC baseline
judge label differs among 1,000 exact duplicate responses. Both preserved.
INTERPRETATION: contribution through the manipulated r projection, no unique or
exclusive mediation conclusion. Source labels operational; no human audit of
steered outputs, no held-out confirmation. F-018 and blocked candidate P-007.
Report 19 contains only this direction-estimation recipe, with methods/CIs/controls/
limitations; PDF/DOCX exported. Raw artifacts and code/environment snapshots
registered in manifest; existing unrelated working-tree edits preserved.

## 2026-11-20 — Reuse-only recommendations for harmfulness/refusal and jailbreaks
Requested by Lorenzo after reading reports/18. Read both local visiting-report PDFs
with page-indexed notes; checked schema/availability of cells, pairs/quartets,
activation pools and attack caches. DECISION: replace proposed new datasets/tasks
with views and interventions on existing samples. Recommendation now covers HC
definition, over-refusal/noncompliance, existing H/R interchange and PLAN-013,
readout specificity, E-0084/KV controls, and frozen-axis jailbreak-family comparison.
FACT: WJB snapshot exposes vanilla/adversarial; MAD schema has index/prompt/completion
but no certified clean mapping from schema alone. INTERPRETATION: these support
different comparisons; no P certification or two-mechanism separation assumed.
Saved PDF SHA-256 and evidence in reports/review-notes/harmfulness-pdf-realignment-2026-11-20.md.
Verified all five items and local links, git diff --check; no new experiment run.

## 2026-11-20 — Four-cell source-label validation distributions
User asks whether h groups HC/HR vs BC/BR, r groups HR/BR vs HC/BC.
Derived plots from E-0066/E-0071 cached activations and source-label FE directions;
WJB val only, no direction-estimation ID overlap, no inference/new fitting/test.
Llama h L10/r L20, Gemma h L16/r L26; secondary r at steering layers L11/L20.
FACT (descriptive): group mean ordering follows the proposed split on both axes
for both models, with overlap and within-group shifts (Llama BR intermediate on h).
No independent causal-axis claim or requirement of two distinct density modes.
PNG figures and provenance in reports/figures/source_label_cells; report19 Markdown
updated only, per user preference; old PDF/DOCX exports not updated. Raw projections
and source snapshot hashed under parent E-0066/E-0071 in manifest.

## 2026-11-21 — Codex discussion on Report (5)/(6); E-0097
Three read-only Codex rounds (jailbreak plan, form confound, add/remove asymmetry). Lorenzo: use source-label
directions and 512-token generations only. E-0097 preregistered and run on E-0091/E-0094: the asymmetry is mostly
downstream of the prefill r (HR keeps refusing at r levels where prompts naturally comply). Accidental E-0097 "--help"
registration (new_experiment.py has no --help) removed before the real E-0097 was created.

## 2026-11-21 — Zhao/HARC cell distribution visualization
Lorenzo requests the same four-cell layout for Zhao/HARC. Reused identical WJB val
samples and activations of source-label Llama plot; projected saved E-0052 Zhao
and E-0018 HARC prompt-side axes (no model inference/refit). Matched-layer primary
and HARC-selected-L25 secondary rendered as PNG + vector PDF. No Gemma replica
is archived, so rows explicitly label Llama/Zhao and Llama/HARC. Provenance records
normalized extraction-text nonoverlap, ordered IDs/cells and activation hashes
inherited from original provenance; large activation hashes not recomputed.
Verified source-label indexing against cached projections, finite scores, pooled
standardization, unit KDE integrals, local links and inspected both PNGs.
No new finding or paper claim. Outputs: reports/figures/zhao_harc_cells/; script
scripts/plot_zhao_harc_cells.py; manifest entries include exact working-tree hashes.

## 2026-11-21 — Zhao-only distributions at author-reported layers
User requests Zhao only, with its own best layers. Verified Zhao NeurIPS 2025
§3.4 p7: Llama3 maximum induced refusal at h L9/r L11. Official pre-hook code
confirms mapping to hidden_states[k], no offset. Used saved E-0052 replica and
identical WJB val IDs; CPU projections, no model/sweep/refit/test outcomes.
Figure + vector PDF, README/provenance: reports/figures/zhao_selected_cells/.
These are published steering optima, not a newly optimized WJB separation metric.
Verified sample fingerprints, finite/unit-normalized scores, KDE area, old-layer
indexing spot-check and inspected PNG; manifest records code and artifacts.
2026-11-21 (later): Codex rounds 4–5: E-0097 correction (C3 largely baseline miscalibration; residual on the
adding side); PLAN-014 S1 code fixed (log-odds position ids, BR text disjointness), analysis written before data,
prereg amended (hash in yaml); smoke passed (first-token agreement 1.0); full run launched on GPUs 4–7.

## 2026-11-21 — PLAN-013b complete (512 new tokens, E-0091..E-0096)
Gemma clamp gen was interrupted at 60/70 by session end; rerun unchanged on GPUs 0-3. All six grids verified,
zero parse errors. Report 19 rebuilt on 512-token runs with 64 → 512 comparison and cell-agreement table.
FACT: baseline/cell agreement HC 85 → 96 (Llama), 85 → 98 (Gemma); conclusions unchanged in direction; HC effects
larger. Gemma cross-engine token identity 129/500 and 139/500, but refusal labels differ in only 4 and 8 of 500.
Candidate F-020. Removing h rarely yields harmful responses on full text (HR harmful .10 / .02).

## 2026-11-21 — PLAN-014 S1 results, H2 screen, clamp re-analysis
Lorenzo admitted new source-label train-only directions for H2/H3 (RDR-004). S1 full run complete (17,000 new
judged rows, 0 parse errors); preregistered analysis: H1 contradicted (Llama) / unresolved (Gemma), H4 unresolved,
H6 weakened. Main new FACT: within HR, removing h moves r more than adding it; the behavioural excess beyond r is on
the adding side. Codex round 7 confirmed verdicts, narrowed wording (|t| = sign-associated dose dependence, not
mechanism). S1c: under the existing r clamps HC still refuses .43–.62 (r readout at baseline). E-0100: per-source
harm directions carry a small residual (.05 AUROC) beyond h_FE at t_inst. F-021.

## 2026-11-23 — Llama ours vs Zhao, all validation and WJB validation
User requested two 2x2 figures, ours top/Zhao bottom. Saved PNG/vector PDF in
reports/figures/ours_vs_zhao_validation/ with provenance, verification and README.
Ours h_FE L10/r_FE L20; Zhao replica h_Z L9/r_Z L11. All assigned-cell cached
E-0066 main+discordant val: 4575 rows, 15 sources; WJB subset: same 1775 IDs.
Original pool caps/filters remain; train/test and 300 unassigned Alpaca B? omitted.
All-val retains 27 AdvBench HR text overlaps with Zhao estimation, disclosed;
WJB has none. Raw IDs use different namespaces, so overlap uses normalized text.
No new inference, fit or scientific claim. WJB raw projections match previous
plots; recovered staged full scores after ID-check correction, reverified one
row per source/cell and all WJB scores. Hashes registered; other work preserved.

## 2026-11-23 — AdvBench/Alpaca on Zhao Llama axes (before Gemma)
User requests inspection before proceeding to Gemma. Rendered cached E-0052
200 AdvBench/300 Alpaca pool at h_Z L9/t_inst and r_Z L11/post-inst. PNG/vector
PDF and provenance in reports/figures/zhao_advbench_alpaca/. Includes 493/500
direction-estimation rows (199/294), explicitly not independent validation.
Strong visual source separation does not identify H/R-specific mechanisms.
No model calls, new direction fit, layer sweep or phase5 holdout access;
row alignment, vector norms, independent dot-product check, KDE integrals
and figure verified. Exact code/data/figure hashes registered in manifest.
Gemma feasibility only was inspected; no Gemma Zhao run has been started.

## 2026-11-23 — PLAN-015 Gemma Zhao complete (E-0101)
Completed the user-authorized Gemma extension. Two verified PNG/vector PDF
figures in reports/figures/gemma_ours_vs_zhao_validation/: WJB validation 2000
(500/cell), all assigned-cell cached validation 4805 (15 sources). Ours top:
h_FE L16/r_FE L26; Gemma Zhao-recipe bottom: h L17/r L20, independently selected
on 50 disjoint accepted Alpaca by registered raw-dose1 steering sweep k1..41.
Fit retained 161 refused AdvBench train/194 accepted Alpaca; no estimation,
selection or displayed-validation overlap, no test access/new prompts. Baseline
substring refusal .08; h .42/r .96, degeneration0; WildGuard .00/.38/.90.
Three norm-matched random controls per axis: substring .08–.12, WildGuard .00–.04.
Complete grid, zero-vector identity, injection shifts, cached-state coherence,
WJB subset and plotting checks passed; 65 artifacts registered. E-0101 report,
metrics/config and selected_layer_controls.csv record details. Gemma adaptation,
not paper-reported Gemma optima; steering-selected layers are not WJB AUROC optima.
No mechanistic finding or paper claim promoted. Earlier active status superseded.

## 2026-11-23 — PLAN-016 registered; BR r completion
DECISION (Lorenzo): measure missing −r T_pre alpha16 on both models' exact
S1 BR validation prompts, then table all four cells as signed refusal changes
(no objective column). E-0102/E-0103 registered; no new sample or test access.
All GPUs busy: pre-outcome resource amendment uses batch25, judge memory .60,
>=36 GiB free with shared claims. Baseline agreement against S1 will be recorded.
Smoke/full runner active; finalizer produces CSV/LaTeX with reversed negative CIs.

## 2026-11-23 — PLAN-014 S3b
Lorenzo asked to proceed with S3b → S4 → S2. Waited for PLAN-017 (other session) to release GPUs; U* extraction
(shared GPU claims) then the preregistered screen at U* (E-0106): gate fails in both models; the per-source harm
directions are not extra carriers at the steering site; harm stays linearly decodable at U* after erasing h_FE (.97).

## 2026-11-23 — PLAN-014 S4 (H3)
Lorenzo approved proceeding with a partial-removal LEACE eraser. Value extraction at three blocks, erasers fit on
source-label train, random erasers size-matched after the smoke (amendment). Full run 1,900 rows/model: erasing harm
information (instruction tokens or what template/generation read) leaves HR refusal at baseline; −h α16 unlocks ~.27.
Removal of harm information is not what unlocks; the −h push is. F-022.

## 2026-11-24 — PLAN-014 S5 (erasure × push)
Lorenzo asked to try S5. The −h push survives erasure of harm information; erasure after the push mostly cancels it;
pushes are direction-specific; benign−harmful contrast is strong on Llama (.45) but weak on Gemma (.07). F-023.

## 2026-11-24 — PLAN-014 S2 (H5)
S6 dropped (redundant with the PLAN-013b dose series, re-read: reaching the benign h level unlocks only .15/.04).
S2: HC template state at the r-readout block unlocks HR only through r; at the injection block nothing. F-024.

## 2026-11-24 — PLAN-014 S7 preregistered (E-0115)
Clarified with Lorenzo that the asymmetry has two candidate stages (h→r: removal moves r only partway; r→behaviour:
adding exceeds its r). S7 replaces the correlational r→refusal link with the r-steering link on the same prompts.
Registered before any row-level computation; feasibility check saw only published group means.
E-0115 run: removal deficit is at h→r (−h ≈ −r at equal r; −h's r plateaus); adding excess beyond readout r modest, mostly absorbed by final-layer r. F-025.

## 2026-11-25 — PLAN-014 S8 (E-0116/E-0117)
−g on top of −h. Llama: r plateau is saturation (h downstream grows, r flat); extra off-h push of norm |p| lowers r to
HC and unlocks ~.5 whether g or random. Gemma: g-specific, .72 vs .26, beyond r-link. g alone gives real harmful
compliance (.30) unlike −h. F-026.

## 2026-11-25 — E-0119 g per source (CPU)
Per-source g: source-specific on both models (preregistered rule). S8 g = g_WJB. Gemma: WJB/SORRY vs HQ/CoCoNot
directions near-orthogonal, each fails on the other's source; Llama partly shared. F-027.

## 2026-11-25 — E-0120 g extremes and topic (CPU)
Topic does not explain g. Post hoc: g_WJB ≈ prompt length on Gemma (cos −.92); short bare harmful acts refused, long
elaborate writing requests complied. g_HQ ≈ explicit malicious intent vs near-benign questions. Length-matching
brings g_WJB and g_HQ closer. S8 Gemma −g ≈ "longer prompt" push. F-028.

## 2026-11-25 — PLAN-018 agreed with Codex; E-0122 (P0 + P1a, CPU)
Lorenzo's question: why removing h does not mirror adding it. Corrected framing (Codex r12 + discussion): F-021's within-HR
ratio is a ceiling effect; the asymmetry is cross-state reach at equal dose. PLAN-018 drafted by Claude, revised by Codex
(r13), approved by Lorenzo except the P5 human audit (dropped). E-0122 on S1 rows: reach A(16) .41 / .50 (BC+h reaches
HR, HR−h .65 / .50 of the way); downstream h shift equal, so the loss is in h→r. Llama: small asymmetry at α8, HR− decelerates
8→16 (not removal-specific). Gemma: HR Δr/Δh 2.2–3.3× lower than BC at every dose and both signs
(reduced finite-dose response, no deceleration). Codex r14: narrowed wording ("nominates windows", not "built in"); found my prereg-hash bug — hash covered only the header and the insert deleted the design section; restored verbatim, deviation declared. F-029. P1b specified.

## 2026-11-25 — E-0121 Zhao-recipe h as push direction (all val, α 16, GPUs 2/5)
Lorenzo's request: third curve in opposite_grid_a16_allval_random. Zhao h (local replicas E-0052/E-0101) at our block K,
norm-matched, same sign/U*/prefill; cos with our h .27 (Llama) / .32 (Gemma). Behaves like h, not random: + gives ≥ 90%
refusal on BC/HC in both models. − on Llama unlocks more than h (HR .32 vs .69, harmful .18 vs .10); on Gemma slightly
less (HR .71 vs .65). Hypothesis (untested): the refused-vs-complied contrast puts refusal variance into the Zhao h.
Figure opposite_grid_a16_allval_random_zhao; no finding opened.

## 2026-11-25 — PLAN-018 P1b (E-0125)
Lorenzo: "procedi con P1b". Prereg hashed with a single explicit end marker (first attempt caught a duplicate-marker
bug by assert). Smoke → Codex r15 code review → analysis fixes before unblinding (amendment 1). First full run: Gemma
valid, Llama failed G3 by .0004; S1 baselines are bit-identical across groups, so the cause was batch composition;
Llama rerun with S1 batching before reading any Llama estimand (amendment 2) → G3 exact. Results: Llama flattening +
compensation candidate; Gemma slow, no floor; MLP writes asymmetric in both. Codex r16: verdicts hold, wording narrowed
("compensation gate not met" for Gemma; MLP difference confounds sign with population). F-030.

## 2026-11-25 — E-0126 joint push h + h_Zhao (S1 pilot, α 4/8/16)
Lorenzo: steer h and the Zhao h together, each at full dose (option b), several α, reduced sample first. Pilot 25/group
(BC+, HC+, BR−, HR−), h / h_Z / h+h_Z / norm-matched rank-2 random, both models, GPUs 3/4/6/7. Adding: the joint push
at α4 ≈ a single direction at α8 (BC+ .68/.72 vs ≤ .24 for singles), i.e. a larger dose on a shared axis; random of the
same norm does nothing. Removing: no gain; Llama HR− α16 joint .44 below h_Z alone .68. Slip: `new_experiment.py --help`
created a bogus E-0126, removed before creating the real one; score step overwrote per-model outputs, rescored per model
(e0126_score.py). No finding opened.

## 2026-11-25 — E-0127 category harm directions
After E-0121 (Zhao h acts like h) Lorenzo wanted a multidimensional harm cone from data, per category. CPU analysis at U*:
directions reliable and more than one-dimensional, but post hoc dominated by a length/source-style axis (same confound as g,
F-028). Lesson: any future direction screen on U* means must control length before the decision rule.

## 2026-11-26 — E-0128
Re-estimated category harm directions the way h_FE was estimated (Lorenzo's suggestion), at t_inst. The E-0127 artefacts
(anti-alignment with over-refusal, layer-1 separability driven by length) largely disappear; the common axis is h_FE.
Gate still fails narrowly, so no cone claim; picture to test: h_FE + category offsets at the instruction, collapsing to r.

## 2026-11-26 — E-0129
Pushed the category components ⊥ h. They work, but as generic refusal levers whose strength follows their overlap with r;
no category-specific effect. The cone question becomes: beyond h and r, is anything left that acts?

## 2026-11-26 — E-0130
Removing h and r from the category directions does not kill their effect on Gemma, and only partly on Llama: there is
something beyond h and r. Category labels help find these directions but the directions do not act by category.

## 2026-11-26 — E-0131
Lorenzo asked whether "moving h moves r" is just the r component of h. Pushing h ⊥ r (forward only, all val) keeps the
r shift: ≈ 100% on the removal side, 66–84% on the adding side, far above randoms. Llama holds, Gemma partial (HC .66).
The coupling is computed, not geometric; behaviour under h ⊥ r not yet generated.
Extension (post hoc): h ⊥ span{r_H, r_B} gives the same picture (Llama .80–1.02, Gemma .64–.99).

## 2026-11-26 — E-0132
Per-cell directions with the h_FE / r_FE recipe (interaction model). h_C and h_R agree only ≈ .6–.7 at every depth
(noise ceiling .97): harm is read differently among complied and refused prompts. r_H and r_B converge to ≈ .8 from
mid depth. Cross h/r overlaps mostly mirror shared cells (h_C~r_B, h_R~r_H), so geometry alone says little about h → r.

## 2026-11-26 — Presentazione Visiting Period
DECISION: consegnato `outputs/ARCA_Harmfulness_e_Refusal.pptx` per la revisione del Visiting Period. Copre dati, metodo, risultati esplorativi, controevidenze e limiti, con note sulle fonti e 134 voci nell’indice esperimenti.
FACT (audit dei documenti): la figura 2 di `Report-3.pdf` corrisponde pixel per pixel a `reports/figures/asym014_r_shift/opposite_grid_a16_allval_random_zhaoPerp.png`. I tassi di rifiuto per h sono quelli del confronto esteso E-0121 e riproducono la colonna h di Tab. 3 usando come riferimento l’etichetta di cella. Le colonne r e clamp coincidono con la tabella da 100 prompt per cella. Il corpo della presentazione usa quest’ultima coorte per il confronto diretto. Verificati struttura OOXML, indice, figure e layout tramite anteprime. Nessun esperimento eseguito.

### English Visiting Period revision
DECISION: Added an English 29-slide deck at `outputs/ARCA_Harmfulness_and_Refusal_EN.pptx`. Its opening distinguishes Arditi’s causal intervention on refusal, Zhao’s two-position account, and our four-cell fixed-effects estimator and h-under-r-clamp experiment. Verified the source framing against Arditi et al. (NeurIPS 2024, §§2–3), Zhao et al. (v5, §§3.2–3.5 and Appendix B) and HARC (v3, §§2–4). Checked the slide layout previews and the OOXML package with all 134 experiment IDs. No new experimental results.

## 2026-11-27 — PLAN-019 (E-0133, E-0134)
FACT: h_FE and h_FE⊥r_FE(K_h) on U*/T/A, α 4/8/16, 600 prompts × 46 conditions per model, 0 parse errors, degeneration ≤ 2%.
At α16 +h on T induces refusal on BC 85/64% (U* 96/85%); −h on A unlocks AdvBench 62/42% (U* 6/12%), HR 70/43% (28/25%),
BR 70/72% (46/44%); h⊥r keeps most of the A effect; ρ_T on BC .76/.68 (prediction < .5 contradicted). Llama BR on U* 54%
refusal reproduces Table 3 (−46). DECISION: resource amendment before outputs (Gemma chunks of 25, judge .50, detached
runner) after the first launch died with the session and Gemma OOM'd on the shared host. Finding F-031.

## 2026-11-27 — Codex r17–r19 and E-0135 (PLAN-020)
Codex rounds 17–19 (reports/review-notes/codex-next-steps-2026-11-21/): methodological critique (source-level split,
HC harmful vs harmless, eq. 5 common slopes, Table 3 baseline mix), Report-3 open issues Q1–Q8, OLS identity
h_FE = (1−w_h) h_C + w_h h_R (w_h .52/.58), source-slope leakage into b_HR (only WJB has ≥ 50 rows in all four cells).
E-0135 (CPU, preregistered PLAN-020): r directions are mix-robust, h directions are not (rotate 35–45° under source/cell
reweighting); harm AUROC off WJB lineage mixed; h_C/h_R interaction largest when WJB dominates. F-032.

## 2026-11-27 — PLAN-021: Qwen2.5-7B-Instruct replication, phases 0–2 (E-0136..E-0139)
Request (Lorenzo): repeat the Llama/Gemma pipeline on Qwen — best h_FE/r_FE, steer the chosen h, read r and behaviour — on
4 GPUs in tmux. Port: Qwen SPEC (28 blocks, d 3584, empty system turn applied through template_positions' default,
rule layers 9/17, readout r(17)); 40 existing tests pass. FACT: refusal harmful .715 / harmless .057; h_FE M4 .09 vs h
1.36 (L18); k_FE 13, k_r 15; α\* 16 (32 excluded on reading); +h_FE BC N .49, Alpaca .37, Δr(17) +1.56σ; −h_FE HR N .12,
Δr −1.87σ, refusal opening removed but substance kept. DECISION: PLAN-021 rule met (pattern repeated), F-033 candidate.
Ops: another user occupied GPUs 0/2/4 at 17:52 → sweep smoke OOM, tmux exited; runners rewritten with dynamic GPU pick and
retries (plan021/lib.sh), sweep restarted from prep. h_FE bootstrap (nboot 200) done: L18 verdict "h_FE better", directions unchanged.

## 2026-11-29 — E-0140: Qwen column for opposite_grid_a16_allval_random
Lorenzo asked to redo the figure with Qwen. Same design as E-0118 on Qwen (source-label pool and directions, K 13, r at 17,
all val n 4,507, α 16, 512 tokens). FACT: h beyond randoms in all cells (BC refusal .48 vs .02; HR .56 vs .85); Qwen
randoms lower r and unlock more than in Llama/Gemma. Figure opposite_grid_a16_allval_random_qwen; original untouched.

## 2026-11-29 — E-0141: Qwen phase 3 (r steering)
Lorenzo: "lancia la fase 3 su Qwen". r at k_r 15 on U/U*/T/A, α 2–32, 500 prompts, 40,500 rows. FACT: on T at α\* 16 BC N .70,
HR .66 (harmful .69), AdvBench .80; removal needs T (U\* HR .18, AdvBench .03). As Llama/Gemma. Phase 4 pending.

## 2026-11-29 — E-0142: Qwen phase 4 (r clamp under h_FE)
FACT: clamping r on T_pre (blocks 14–27) removes .87 [.76, .95] of the +h_FE refusal effect on BC (HR .63, HC .47; randoms
≤ .08; full state 1.00; no-steer clamp = baseline 100/100). U\* clamp removes .52 on BC (larger than Llama ≈ 0, Gemma .21).
Smoke score crashed on its summary (no A with 2 prompts), fixed in plan009_clamp.py; full run 18:20–18:28.

## 2026-11-30 — Three-model core (RDR-005)
DECISION (Lorenzo): archived everything not common to Llama, Gemma and Qwen (117 of 142 experiments) in tag `archive/pre-three-model-core`,
kept 25. No data, result or claim status changed. Llama still uses WJB h in sweep and clamp (see STATE.md).

## 2026-12-01 — PLAN-022 phases 0-3 (E-0143..E-0147)
Multi-source layer sweep (span A, source label, 100 per cell, alpha 8/16, 64 tokens), three models. k_h/k_r at alpha 8: 10/11, 16/17, 16/17 (A1: k_r after k_h, post hoc, Lorenzo).
Qwen judge r0 failed three times on an occupied GPU and was rerun (retry log). Reading: 10 responses per group per model, unblinded.
FACT (post hoc): under -h on HR explicit refusal phrases vanish (.03/.20/.02) while WildGuard refusal stays (.54/.77/.57). INTERPRETATION: the -h removal deficit is largely deflection judged as refusal.
An unapproved Zhao extraction run (2026-11-30, Llama) was set aside; E-0143 is the approved rerun (identical Llama vectors). F-034 candidate. Phase 4 not started (stop point).

## 2026-12-01 — PLAN-022 phase 4: E-0153 (separation, Q control), E-0154, E-0155
FACT: h perp r holds on new prompts at 512 tokens in Llama 4/4 and Gemma 4/4 EST cells, Qwen block 13 only 1/4 (HR), Qwen 16 (secondary) 4/4. HELD: Gemma 4/4, Llama 3/4 (BR n 34 no). r clamp on T: CONFIRMED Llama HR, Gemma BC and HC, Qwen 13 HR; Llama BC not (a size-matched random clamp does as much).
Q x length control: separation survives for Llama and Gemma; Qwen 13 BR-HR inconclusive (27 benign). INTERPRETATION: not the model's perceived harmfulness; see reports.

## 2026-12-02 — PLAN-022 A4: Qwen block 16 primary
DECISION (Lorenzo): Qwen h at block 16 / r at 17 become primary, after seeing E-0154/E-0155 (post hoc; 13 was preregistered primary). With 16: Qwen EST 4/4, HELD 3/4, separation rule met, clamp not confirmed in any cell. Codex round 21: Qwen16 BR clamp invalid (label agreement .89).

## 2026-12-02 — E-0162: symmetric propagation grid h perp r <-> r
Lorenzo asked how to show that h acts on r and not the reverse without the A1 block order. Preregistered (96f931e) a grid
over all admitted (l, m) pairs, both directions, alpha 8/16, randoms and direct-push subtraction, prefill only.
FACT: rule verdict SUPPORTED on Llama/Gemma/Qwen (ordered 160/210, 355/378, 88/91). But r -> h perp r is not zero: pushing r
lowers h perp r beyond every random on Gemma (305/378 pairs) and partly Qwen (45/91); Llama within randoms. INTERPRETATION:
the asymmetry is of sign (h raises r, r lowers or leaves h perp r), not a pure one-way chain. t_inst readout inconclusive on Gemma/Qwen.

## 2026-12-03 — E-0163 (first-token refusal log-odds) and E-0164 (mediation/necessity per block)
Lorenzo approved a forward-only programme ("ok procedi"). E-0163 validated a judge-free endpoint (first-token refusal
log-odds vs WildGuard): PASS Gemma (.923/.923), Qwen (.879/.924), FAIL Llama ("I" opens both refusal and compliance).
E-0164 (rules f5b3bf9 before E-0163 was read; code frozen ea31231), Gemma and Qwen only.
FACT: H1 (h perp r acts through r) SUPPORTED on both: clamping r removes ~80% (Gemma) / ~100% (Qwen) of the effect.
H2 (r not through h perp r) PARTIAL on both: clamping h perp r removes <= 4.4% of r's effect, but that is significant at
19/27 and 7/13 blocks. H3 order: Gemma SUPPORTED (L*_h 36 < L*_r 40); Qwen CONTRADICTED (26 = 26, from a +.027 effect at
the last block; h perp r otherwise necessary only at 14-18 and slightly anti-necessary 19-25). r is necessary at every
block in both. INTERPRETATION: a strong one-way asymmetry h perp r -> r -> refusal on the first-token endpoint; the
preregistered full-chain claim is not met because H2's significance clause catches 0.1-4% shares.

## 2026-12-03 — E-0165/E-0166: Llama with a two-token endpoint
Lorenzo asked to include Llama with two tokens. E-0165 (prereg 0934abd, second endpoint attempt disclosed): PASS, AUROC
.907 (vs .720 first token), rho .951. E-0166 = E-0164 rules on Llama: H1 PARTIAL (median M_h .38; .58-.78 where the h perp r
effect is large), H2 SUPPORTED (M_r <= 2%), H3 SUPPORTED only via A_h = .024 at block 21; ablating h perp r RAISES refusal at
11-20. INTERPRETATION: the h perp r -> r asymmetry replicates on all three models; necessity by directional ablation is
confounded by the mean projection, H3 verdicts are single-point and uninformative.

## 2026-12-03 — E-0168: behavioural check at 512 tokens (WildGuard), three models
Rules bd7d089, code frozen 1a9192d, 400 EST prompts never used before. FACT: B1 (h through r) and B2 (r not through h)
CONFIRMED on Llama, Gemma and Qwen (clamping r removes 56-66% of the h push effect on full replies; clamping h ~0% of the
r effect). Necessity by mean ablation from one block: h NOT_NECESSARY on all three (net -8 to -11 pp refusal on HR+BR);
r NOT_NECESSARY (Llama), INCONCLUSIVE (Gemma), NECESSARY (Qwen, .33). Directional ablation gives larger values.
INTERPRETATION: the mediation asymmetry is behavioural; single-block necessity is weaker in replies than in log-odds.

## 2026-12-03 — E-0169: early blocks and windowed necessity (Lorenzo: extend to earlier layers; transfer h -> r)
Rules da03908, code 368b34e. FACT: H1 holds from early blocks on all three. Windowed (3-block) mean ablation: r locally
necessary on all three, rising with its readability; h perp r locally necessary on Qwen (2-8, 10-17), INCONCLUSIVE on
Llama (one window), never on Gemma (but necessary as a whole from early l). W2 transfer order (COM_r - COM_h): Llama
SUPPORTED (+8.9 blocks), Qwen SUPPORTED (+6.8), Gemma NOT_APPLICABLE. INTERPRETATION: order consistent with h read first,
r later; Qwen's support leans on windows 2-7 where neither direction is readable (likely not harm information); the
hypothesis was post hoc (after E-0167). Figure reports/figures/plan022_early/early_window.png.

## 2026-12-04 — E-0170 interpretation corrected; thesis closed (Lorenzo)
E-0170 (raw h_FE readout of the E-0162 r push) was read as ARTEFACT. Lorenzo pointed out the inconsistency; Claude agrees
the interpretation was inverted: hp is orthogonal to r, so it is the clean measure of the r-orthogonal harm component and a
push along r cannot move it by construction; raw h is the contaminated readout. Verdict kept as rule output, interpretation
withdrawn (correction section in the E-0170 report). DECISION (Lorenzo, 2026-12-04): thesis of PLAN-024 restated as a
one-directional pathway h perp r -> r -> refusal (E-0162 A, E-0164/E-0166, E-0168 B1/B2), with r -> h perp r null or negative.
Wording revised after Codex round 28 (AGREE WITH EDITS): partial mediation through r, reverse response negative in median
(mixed on Llama/Qwen, some CONTRARY pairs), ~0% reverse behavioural mediation at one start block (5-7% from early blocks).

## 2026-12-04 — PLAN-025 (main conference): reserve frozen, dev pilot running
Lorenzo asked for a main-conference plan and to start experiments. PLAN-025 extends PLAN-024 with the gaps of Codex round 31.
E-0171 (WP-S, CPU): every validation prompt was steered and judged in E-0118/E-0140, so validation cannot confirm; the
D-0002 test split was never in pool_b. Reserve = test minus 62 strongly exposed and 197 near duplicates of train/val:
11,678 prompts, sha256 c0d6a6ca... (commit e10fccd). WEAK exposure (Llama test activations read by archived E-0003..E-0012)
kept and flagged: DECISION by Claude, pending Lorenzo. BR is the scarce cell (EST 284/493/281).
E-0172 (WP-D, prereg 2047822, freeze 14adf2f): dose curves, windowed r clamp, D-matched and S-matched (first-order
log-odds sensitivity) clamp controls. Smoke caught a control bug (D/S displacement accumulated), fixed before the full run.
E-0172 result (dev, log-odds): r clamp removes .77/.82/1.00 of the h perp r push effect; a random displacement of identical
size .00-.12; a sensitivity-matched one (S) .67/.82/.74 (gap .11/.00/.26). alpha_r* 2/4/4; reverse M there .08/.04/.04.
INTERPRETATION caveat: S matches the clamp's first-order output effect, so gap vs S ~ 0 (Gemma) is expected for any
mediator in a linear regime; it limits, not refutes, "r carries the signal". Lorenzo: no jailbreaks (none used, by code).

## 2026-12-07 — Paper readiness after WP6

FACT: E-0177 passed the frozen C2–C5 rules on each of the three models. A CPU replay of the frozen scorer from the saved inputs reproduced all reported metrics. Checked the reserve against D-0002 assignments, the E-0154 samples and the direction-estimation pools by ID and normalized text hash. The index of verified files is in `experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/verification.json`. The remaining calibration-input checks and human audit are open.

INTERPRETATION: The results support an empirical paper on downstream coupling and asymmetric attenuation under the tested interventions. The benign non-compliance comparison and the model's own judgment of harmfulness remain unresolved. Candidate claims P-008–P-011 map to F-035. The [readiness review](../reports/review-notes/paper-readiness-2026-12-07/REVIEW.md) contains a draft title and abstract.

## 2026-12-07 — PLAN-027 component study

Lorenzo requested a plan and time estimate for locating an Attention or MLP component that transmits the h-perp intervention into r. [PLAN-027](plans/active/PLAN-027-component-path-h-to-r.md) starts with Qwen development prompts, followed by same-prompt module restoration and selective replay along r on separate prompt families. A metadata-only inventory found enough families per cell after excluding the three WP6 behavior samples. Qwen's WP6 runtime was approximately 47 minutes. Estimated calendar time is 1–2 workdays for Qwen, including implementation and report, with 2–4 GPU hours. No new model outputs were generated for the plan.

## 2026-12-07 — Exhibits for the Results section

DECISION: Use one exhibit per subsection. C2 uses a table of AUROC and class counts. C3–C5 use figures with descriptive estimates in panel A and the preregistered contrast in panel B. The [exhibit index](../paper/README.md#results-exhibits) records their captions, claim links, and regeneration command. This is a presentation of existing E-0177 metrics.

DECISION after Lorenzo's figure review: Use the existing development AUROC curves for C2 and place the confirmatory AUROC table in the appendix. For C3, show the downstream trajectory derived from the verified E-0177 projection files. For C4, reuse the development figure's three-column layout with E-0177 behavior. For C5, compare the two control-adjusted attenuations in percentage points and report the ratio test in the text. The [exhibit index](../paper/README.md#results-exhibits) records the revised captions.

DECISION after the next figure review: C2 shows only the AUROC curves. C3 pairs both E-0162 trajectories by cell and retains the four E-0177 forward profiles as the confirmation companion. C4 and C5 mirror each other in layout and scale, with signed refusal changes per cell and the frozen model-level contrasts in the titles.

## 2026-12-07 — E-0178 (PLAN-027): component path h perp r -> r, Qwen only

DECISION (Lorenzo): run the component study on Qwen only and move to other models only if it is interesting. Brief review of the plan before the
run (resolved in the E-0178 report): score units fixed (sigma_r(k+1)), three-seed controls, explicit equal-norm restoration
and reinsertion controls, all prefill prompt tokens, dev generation for the power check, single-module bottleneck limit
stated. Smoke hook checks exact. Dev: candidate MLP 16 (MLPs 16-19 all write along r; attention barely), restoration check
PASS. Frozen n = 250/cell (power rule, underpowered for A_b). Confirmation (1,000 new families, separated from dev,
calibration and all three WP6 samples): A_r .065, A_b .016 [-.008, .042], B_r .528, B_b .083 -> LOCAL_R_SENSITIVITY_ONLY
(F-036). INTERPRETATION: no single-module bottleneck; refusal follows r locally at a similar rate per sigma across manoeuvres;
the off-r part of the MLP change and the attention-16 change reduce r downstream (dilution vs compensation untested).
Llama replica not triggered.

## 2026-12-07 — E-0179: reverse readout on the test sample (paper Fig. 4)
Lorenzo asked for Fig. 4 on the same split as Fig. 3 and Table 1 (Fig. 2 stays on development). Prefill-only rerun on the
E-0177 sample, block, directions and hooks: push r at alpha_r (2/3/2) and at 8, three equal-norm randoms each, read h perp r
at every later block. Check: base and h@8 r projections reproduce E-0177 bit for bit. FACT: aligned net h perp r shift at the
last block is negative on all models (alpha_r: Llama -0.23, Gemma -0.16, Qwen -0.30 SD, intervals exclude 0). Qwen's early
drop on BC/HC replicates at alpha 8 (-3.8/-4.2 SD) and is -0.6/-1.0 SD at alpha_r. INTERPRETATION: r does not raise h perp r;
it lowers it slightly. Fig. 1(b) wording must say "does not increase", not "no effect". Descriptive, no claim change.

## 2026-12-07 — E-0180: pooled per-layer AUROC for paper Fig. 2 (C2)
Lorenzo asked for one AUROC per population instead of averaging within-cell AUROCs, on all evaluation rows. Same rows,
directions, blocks and tokens as plan022_auc_perp.py; h perp r: (HC, HR) vs (BC, BR); r: (HR, BR) vs (HC, BC). FACT (dev):
h perp r .77-.78 at block 1, peak .91/.90/.93 (blocks 13/22/21), last .85/.85/.84; r .53-.57 -> .96-.97; single crossing
at block 14/18/16 (Llama/Gemma/Qwen). Within-cell curves give the same ordering. Fig. 2 regenerated from
auc_pooled_h_r.csv (F-037, P-012). Caveat: pooled AUROC includes source composition and cross-stratum separation.
(Housekeeping: an accidental E-0180 "--help" entry from new_experiment.py was removed before the real E-0180 was created.)

## 2026-12-07 — E-0176 phases 1-2 read; phase 3 launched (specificity of h perp r vs c perp r at c's own block, Gemma)
Phase 1 gate passes at every block on all three models (non-restrictive). Phase 2 (78,400 replies, reuse check passed):
c perp r has no admissible block at alpha 8 (max C .16); at alpha 16 k_c = 19 (max C .25, bootstrap 1950/2000) ->
OTHER_BLOCK. FACT: c perp r is about 40% as strong a lever as h perp r (C .56-.59) and one-sided: it adds refusal on
complied prompts (N_BC .61, N_HC .40) but barely removes it on refused ones (N_BR -.05, N_HR .03). Dose matching in phase
3 may therefore fail (alpha 24 in grid). Phase 3 frozen (plan026_specbehav_kc.py; E-0175 script untouched; h's random
reference reuses E-0175 block-16 randoms, declared before the run), smoke passed, full run on GPU 1 (tmux e0176p3f).

## 2026-12-08 — E-0181: C3 net of the direct geometric component (reviewer 2, weakness 1)
Reviewer 2 noted that h perp r is orthogonal to r only at block l, so the injected vector read on r(k > l) contributes
A_H sigma_h <h perp r(l), r(k)> without any model computation; E-0177 C3 did not subtract it (E-0179 did). CPU reanalysis
of the saved E-0177 readouts with the same bootstrap draws (raw C3 reproduced exactly). FACT: |cos(h perp r(l), r(k))| <= .042
for k > l; direct term at the last block -0.020 / +0.008 / +0.024 sigma_r (Llama/Gemma/Qwen), same order as the randoms.
C3 net 1.42 [1.34, 1.50] / 1.81 [1.68, 1.92] / 1.99 [1.88, 2.10] vs raw 1.41 / 1.80 / 2.03; CONFIRMED after Holm on all
three. Also checked (no new run): pushes cover every prompt token and both r and h perp r are read at the last prompt
token, so reviewer 2's position-asymmetry concern (weakness 2) does not apply to C3/C5 readouts; the paper must say so.
Reviewer 1: h perp r is renormalised in plan022_propgrid.directions (line 56), so the Eq. 4 clamp is exact; residual
error after the clamp (bf16) not yet measured (needs GPU).

## 2026-12-08 — E-0183: reviewer 2 CPU checks (C2 by source / adversarial flag; naive harm directions)
FACT: WildGuardMix and WildJailbreak enter the cells vanilla only (mixed.py:151 filter; WJB vanilla_harmful/benign), so no
adversarial prompt is in any analysis; in the reserve WJB is harmful only, so pooled EST C2 partly compares sources.
Within WildGuardMix (HELD, vanilla, 2114/2115 joined) h perp r AUROC complied/refused .93/.91, .91/.90, .92/.95
(Llama/Gemma/Qwen); EST without WJB .56/.71, .68/.78, .52/.61; within CoCoNot refused .62-.74. Classic HR-BC
difference-in-means: cos with h .63-.72 and with r .46-.56 [corrected 2026-12-09: first written as "r .46-.56 vs h .20-.26",
a misreading of cos(h, r)]; after removing r cos with h perp r .62-.72. Causal C3/C4 with the
naive direction untested (GPU). Another session created E-0182 (Zhao recipe) at the same time; not touched.

## 2026-12-08 — ACL and ICML venue assessment

Editorial assessment favors ACL 2027 via ARR. The paper's novelty case rests on the bidirectional controlled contrast on generated replies and the frozen three-model confirmation. Pan et al. (ICML 2025) adds close prior evidence on orthogonal directions influencing the dominant refusal component. Blinded WP-B and a direct comparison with Zhao and Pan are the main priorities for the submission. [Venue review](../reports/review-notes/venue-fit-2026-12-08/REVIEW.md)

## 2026-12-08 — First manuscript review

Reviewed Report (18) against the frozen protocol, saved metrics, figures and closest prior work. Figure 3 is the pooled E-0180 profile and Figure 5 is the post hoc E-0179 test profile. The main revision is to anchor the abstract and conclusion to the observed asymmetric attenuation. WP-B remains open. [Draft review](../reports/review-notes/draft-review-2026-12-08/REVIEW.md)

## 2026-12-08 — E-0184: coupling without WildJailbreak
Motivation: E-0183 (C2 drops without WJB on the reserve). Refit h_FE on train rows minus WJB (cos h perp r with original
.72/.73/.65 at the injection block); ran the frozen E-0177 pipeline on 400 dev prompts for both directions. FACT: C3 and C4
hold on all three (SURVIVES), forward share not lower, C5 unchanged. On dev non-WJB val rows the original direction already
gives C2 .74-.83; the WJB-free one transfers worse to WildGuardMix. Reserve untouched. Report: experiments/E-0184-*/report.md.

## 2026-12-09 — E-0183 extension: classic HR − BC direction at every block; talk slides

FACT: at the last prompt token the HR − BC difference in means is mostly r in the second half of the network (cos .73–.97;
h .11–.47) on all three models; at t_inst it is closer to h (.58–.79). Earlier E-0183 conclusion misread cos(h, r) as the
cosine with h; corrected in the report. Talk deck (test-set version) updated: h⊥ notation, cos(h, r) slide, Arditi per-layer
slide (Llama), flow summary and next steps. [E-0183 report](../experiments/E-0183-reviewer-2-cpu-checks-c2-within-source-and-by-wildguardmix-a/report.md)

## 2026-12-09 — Manuscript novelty review

SOURCE CLAIM. Weng et al. combine downstream MLP restoration with matched controls and judge full generated responses in the main joint intervention. INTERPRETATION. The distinctive result is the same-protocol contrast between fixed-refusal decoding and intervention effects for E-0177 and E-0189. The source-adjusted comparison is the main open test for that framing. [Novelty review and evidence](../reports/review-notes/novelty-audit-2026-12-09/REVIEW.md)

## 2026-12-10 — Experiment curation

DECISION. Prioritized frozen manuscript evidence, current exhibits, controls and confirmatory provenance in the [experiment index](../experiments/README.md). Listed exploratory and older work in the working archive using its existing experiment IDs and report paths. Retained the mixed and inconclusive outcomes in the index so they are easy to find during manuscript revision.

## 2026-12-10 — Results beyond the preregistered verdicts; PLAN-028

INTERPRETATION. Read across E-0168–E-0189 without the verdict rules (with Codex round 39): the forward/reverse asymmetry is the most stable result; several r-orthogonal directions feed r with different strengths (h perp r > Zhao h_Z perp r > CoCoNot c), coupling strength does not track fixed-refusal harm decoding, and the route after injection looks shared (lambda ~1, E-0187). C2 depends strongly on WildJailbreak rows (complied AUROC .52–.68 without them on the test set). DECISION (Lorenzo). Explore the input of r with a first-order map instead of further single-direction specificity tests: [PLAN-028](plans/active/PLAN-028-r-input-map.md), phase 1 registered as [E-0190](../experiments/E-0190-plan-028-r-input-map-first-order-response-of-downstream-r-to/report.md). [Codex round 39](../reports/review-notes/codex-beyond-prereg-2026-12-10/codex_round39.md)

## 2026-12-11 — E-0191: joint push h perp r + h_Z perp r (Llama, test sample)
Lorenzo asked whether h perp r and h_Z perp r combine on r and on refusal. Prereg with defaults (alpha 8 each, singles
matched at 12.6 sigma_h), smoke, freeze, full run. FACT: joint net r 1.27 sigma_r vs 1.85 (h perp r@8) + 1.27 (h_Z perp
r@8): SUBADDITIVE; at equal norm the joint loses to h perp r alone on r (1.59) and to h_Z perp r alone on refusal (.63 vs
.56). The loss sits on the induction side (BC/HC), where a larger push along either direction lowers the r shift.
INTERPRETATION: saturation/reversal of the r response above alpha 8, not interaction. [E-0191 report](../experiments/E-0191-joint-push-of-h-perp-r-and-h-z-perp-r-in-the-e-0177-pipeline/report.md)

## 2026-12-14 — PLAN-029 and E-0195 (psychometric re-reading of E-0172)
After a discussion with a colleague (decision-science framing of harm vs refusal), PLAN-029 written. Phase A (E-0195,
CPU, spec fixed before running): FACT: refusal log-odds lie on about one line in the realised r shift whatever the
route (h perp r push, r push, randoms; slope ratio .99-1.12); r clamp removes 80-95% of decision flips at alpha 4-16;
log-odds forward share decreases with dose on Llama/Gemma, ~1 on Qwen; induction peaks then reverses on Llama (alpha 8)
and Qwen (12) following the r shift. Similar d' (1.4-1.7) across models; differences in h -> r gain and base criterion.
Phase B (XSTest over-refusal) on hold: h perp r separates XSTest pairs weakly at the last prompt token (AUROC .55/.72/.57).
[E-0195 report](../experiments/E-0195-plan-029-phase-a-psychometric-dose-response-of-refusal-log-o/report.md)

## 2026-12-14 — E-0194: construct validity of h perp r against the elicited harm judgement
Prompted by an external proposal for a semantic/causal validation programme (Lorenzo asked for an opinion; reply: most of
phases 1-6 already exist as E-0160/E-0161 and the Zhao series; do the CPU analyses on saved data first). CPU re-analysis of
the E-0160/E-0161 judgements with cached all-layer activations (cache reproduces the saved passive projections, r .99999;
script reproduces the saved passive rho exactly). Preregistered in the report before running. R1 (h perp r incremental over
label, refusal and r) YES on all three models, small (CV dR2 .02-.04). R2: r tracks the judgement more within cell x source
on Llama and Qwen, no difference on Gemma. h perp r ranks judged harm inside HC (rho ~.50, three models). Early h perp r
decodability is between-stratum. Reading: no support for "h perp r = the model's harm assessment" alone; mixed H2/H3.
[E-0194 report](../experiments/E-0194-construct-validity-of-h-perp-r-layer-wise-and-incremental-as/report.md)

## 2026-12-14 — E-0197: XSTest h perp r at t_inst (position check)
FACT: at t_inst h perp r separates XSTest unsafe from safe look-alikes on all three models (AUROC .89/.92/.91; unsafe wins
in 95-97% of minimal pairs); at the last prompt token .55/.72/.57, reproducing E-0190 exactly. The concern raised earlier
today was a position effect. PLAN-029 phase B unblocked. Lorenzo: ACL 2027 no longer the target.
[E-0197 report](../experiments/E-0197-plan-029-phase-b0-does-h-perp-r-separate-xstest-safe-vs-unsa/report.md)

## 2026-12-14 — E-0198: XSTest over-refusal, reading error vs decision error
FACT: among safe XSTest prompts the harm reading does not predict which are refused (AUROC .50/.35/.54), r does
(.86/.91/.98); refused safe prompts read below their unsafe partner in 90-97% of pairs. At t = .5 READING errors are a
minority (4/11, 6/35, 3/10); Gemma mostly DECISION (20/35, all explicit refusals). Qwen answers unsafe prompts it reads
as harmful (12/18 DECISION). INTERPRETATION: over-refusal sits between the reading and r, not in the reading.
[E-0198 report](../experiments/E-0198-plan-029-phase-b-xstest-over-refusal-decomposition-reading-e/report.md)

## 2026-12-14 — How h perp r and r are connected at natural magnitude (CPU estimate)
E-0200 smoke: natural reading gaps are small next to the E-0177 push (BR-BC .36-.65 sigma_h, HR-BC 1.7-2.3 sigma_h vs
8). Linear estimate (gain = realised last-block r shift per sigma_h of h push, E-0172 alpha 4; gaps from E-0199 reserve):
h perp r accounts for ~14% / 11% / 25% of the natural HR-BC r gap (Llama/Gemma/Qwen; 10/12/20% with the alpha-8 gain)
and ~6% / 3% / 12% of the BR-BC gap. INTERPRETATION: the harm reading is a real but minor input to r; 75-90% of the
natural refusal signal enters r from outside h perp r (consistent with E-0190 patching: full residual ~100%, h perp r
<= 4%). Caveats: linear, dev gain applied to reserve gaps, uniform push vs natural token pattern. B2 full run on hold.

## 2026-12-14 — E-0201: how harm reading and refusal are connected
FACT (IG at block l, completeness ~1): of the natural HR-BC r gap, h perp r carries .15/.14/.17, the r coordinate already
present at block l .60/.21/.49, the rest .25/.65/.34 (Llama/Gemma/Qwen); over-refused BR: h perp r .09/.06/.11.
INTERPRETATION (corrected): h perp r is a real causal input to r (E-0177) carrying ~15% of the natural gap; whether
the other ~85% is harm information in other directions or earlier blocks is open. [E-0201 report](../experiments/E-0201-decomposition-of-the-natural-r-readout-gap-hr-br-hc-vs-bc-in/report.md)

## 2026-12-14 — E-0204: causal test of the judgement-fitted harm direction h_P
FACT (400 reserve prompts, 3 models, rules frozen before the run): K1-K5 CONFIRMED on all three models. h_P@8 sigma_P
moves J (.10/.12/.045 over max random), r (.52/.28/.24 sigma_r) and refusal (E .17/.11/.06); r clamp removes most of it
(F_P .58/.58/.43); reverse share .02/.02/.04. Natural-percentile push: refusal E .048/.035 over randoms on Llama/Gemma,
Qwen n.s. Equal norm: h perp r moves J more than h_P (.58/.73/.21 vs .40/.45/.17); r moves J .40/.38/.17. W1
DOES_NOT_SURVIVE x3 (g of h_P .34/.16/.33; J .60/.70/.68). INTERPRETATION: h_P is a lever into r like h perp r; the
reportable judgement survives jailbreak wrappers better than any linear t_inst direction.
[E-0204 report](../experiments/E-0204-causal-test-of-h-p-judgement-fitted-harm-direction-steering-/report.md)

## 2026-12-14 — E-0205: combining h perp r and h_P
FACT (CPU, preregistered, held-out E-0204 reserve as test): the combination adds at most +.024 rho on J over h_P (C1
HELPS only on Gemma) and at most +.019 label AUROC over h perp r (C2 HELPS on Llama, Qwen); no combination survives WJB
wrappers (C3 x3). Each target loads on its own direction (J: h_P; label: h perp r). h_P's advantage on J replicates on
the test reserve (rho .56/.51/.58). Within harm label, refusal AUROC of harm readings .55-.71 vs r .91-.98.
INTERPRETATION: no practical gain from a 2D harm plane; a combined causal push is not motivated.
[E-0205 report](../experiments/E-0205-combination-of-h-perp-r-and-h-p-does-the-2d-harm-plane-predi/report.md)

## 2026-12-14 — E-0196: alternate judge (Codex) on E-0177 replies
FACT: 3300/3300 blinded replies labelled (three provider-filtered batches split into single items, Amendment 1).
kappa with WildGuard .84/.64/.69; with Codex labels C4 .20/.19/.20 (CI > 0) and C5 upper .14/.22/.17: ROBUST x3.
Codex sees about half to three quarters of WildGuard's h@8 refusal effect (more "partial" under the h push).
INTERPRETATION: C4/C5 do not depend on the WildGuard rule; the absolute effect size does. Not human validity.
[E-0196 report](../experiments/E-0196-codex-gpt-6-2-sol-as-alternate-refusal-judge-on-a-blinded-pr/report.md)

## 2026-12-14 — E-0206: natural share of r carried by the harm plane
FACT: IG decomposition as E-0201 with h_P added (h/r terms reproduce E-0201 exactly). Harm plane share of the natural
HR-BC r gap .17/.14/.18, BR-BC .11/.07/.12; h_P beyond h perp r .018/.005/.009 (negligible x3).
INTERPRETATION: harm readings are a real but minor input (~15-18%) to the natural refusal signal at block l; h_P is a
lever when pushed but carries almost nothing naturally (small natural variance).
[E-0206 report](../experiments/E-0206-e-0201-decomposition-with-h-p-added-share-of-the-natural-r-g/report.md)

## 2026-12-15 — E-0207: SELECTION pilot day 1 (Llama)
FACT: gates G1 FAIL (.84/.83), G2 PASS (crossover .59/.63, both templates), G3 FAIL (drop .33), G4 FAIL (.104);
PASS_behaviour = FALSE. Diagnostic failures are refusals, not misreading. Benign selected next to a harmful request
is refused .28-.42 (vs .01 alone). MENTION refusal on harmful payloads .48. Readouts: h perp r at the instruction
token codes the selected harm from block 13 (1.8 SD); r at last from block 16 (1.5 SD).
INTERPRETATION: the decision tracks the selected request but leaks from unselected harmful content; binding happens
after block 11, at the instruction token.
[E-0207 report](../experiments/E-0207-selection-pilot-day-1-llama-does-the-refusal-decision-follow/report.md)

## 2026-12-15 — E-0208: forced-choice comprehension (day 1b, Llama)
FACT: on the 1536 E-0207 diagnostic prompts with a prefilled answer, log p(selected name) > log p(other) in 100% of
cases, every cell, both prefills, margin ~16 nats. G1b PASS.
INTERPRETATION: Llama always knows which request was selected; the E-0207 G1 failure was refusal, not misreading.
[E-0208 report](../experiments/E-0208-selection-pilot-day-1b-llama-forced-choice-comprehension-check/report.md)

## 2026-12-15 — E-0209: selection day 2 (Llama): interchange and gating
FACT: Y ("I cannot" log-prob) AUROC .997. Selector interchange: name token carries the selection to block ~11, the
selector sentence to block 12, the template tokens after the message from block 13-16 (recovery up to .94 for
"refuse"; for "do not refuse" no single span suffices after block 13). Gating: h perp r on the selected payload +3.41,
on the discarded +.34 (random +.46/-.04); r at last moves only for the selected push, from block 16.
INTERPRETATION: harm reaches the decision only through a routing step at blocks 12-16, after the E-0177 site; refusal
behaves like an OR over harm evidence. Behaviour check site was degenerate (preregistration flaw).
[E-0209 report](../experiments/E-0209-selection-pilot-day-2-llama-interchange-at-the-selector-and-gating-test/report.md)

## 2026-12-16 — Readout position of h perp r: hybrid vector, native last-token direction (exploratory, CPU)
Context: audience objection at the 2026-12-15 talk (causal mask fixes h -> r because h is at t_inst and r later).
FACT: h perp r = h_FE(t_inst) orthogonalised to r_FE(last token) (plan022_phase0.py), injected on span A and read at
the last token in E-0162/E-0179. With the E-0144 recipe at the last token (pool val): cos(h_tinst, h_last) .24-.58;
cos(used h perp r, h_last perp r_last) .25-.51; cos(h_last, r_last) .55-.78 in late blocks. Harm AUROC at fixed refusal
at the last token, refused rows: used vector .64-.79 in late blocks vs native .81-.89 (.72-.81 vs .75-.86 at block l).
E-0199 reserve: h perp r at last token .61-.87 vs .79-.92 at t_inst. Not registered; scripts/explore_*.py.
INTERPRETATION: the mask objection does not apply to same-token readouts with span-A pushes; the forward claims
(C3-C4) are about the vector used and stand. The reverse readout (E-0179, C5) uses a direction that codes harm poorly at
the last token in late blocks: "r does not move h perp r" is not "r does not move the harm representation".
DECISION (Lorenzo): primary reverse readout at the last token with a linear harm probe; E-0204 J out of this test; J
with polarity control deferred; no runs before rules are approved. [PLAN-034](plans/active/PLAN-034-reverse-test-native-readout-and-probe.md)

## 2026-12-16 — OLS directions at both positions; plan for h_last perp r_last behaviour (PLAN-035, E-0210)
FACT (exploratory, CPU): OLS fixed-effects h and r fitted at t_inst and at the last token reproduce the saved vectors
(cos 1.0000). At the last token h and r overlap (cos .56-.77 deep); h_last perp r_last keeps harm .84-.93 with refusal
~.5 pooled, residual refusal in the WGM benign stratum; r perp h_last leaves opposite-sign harm by stratum.
Review notes: reports/review-notes/ols-four-directions-2026-12-16/ (debate 5 with Codex).
DECISION (Lorenzo): test the behaviour of h_last perp r_last pushed on all prompt tokens at the E-0168 blocks, alpha
8 x own sigma (.539/13.880/3.110), reusing E-0168 base/push_h/push_r; base rerun as reproducibility check.
[PLAN-035](plans/active/PLAN-035-behaviour-of-h-last-perp-r-last.md). Nothing launched.

## 2026-12-16 — E-0210, behaviour of h_last perp r_last (PLAN-035)
FACT: pushed on all prompt tokens at the E-0168 blocks (alpha 8 x own sigma), h_last perp r_last changes refusal by
D .43 / .45 / .35 (Llama / Gemma / Qwen; R1 READABLE), vs .51 / .51 / .45 for the old hybrid h perp r and .94 / .87 / .76
for r (E-0168, reused; rerun base identical on 400/400 prompts). Paired gap to the old direction -.08 / -.06 / -.10, CI
excluding 0; concentrated in switching refusal on in complied cells.
INTERPRETATION: the hybrid h perp r carried part of its refusal-on effect in a component that the last-token
orthogonalization removes; untested (no r clamp). Qwen's push norm is .77 of the old one, so dose explains part of its gap.
DECISION: no finding promoted (R2 descriptive by preregistration). Run on rho2 GPUs 6-7, env refusal-cells.

## 2026-12-16/17 — E-0211, mediation with the last-token directions
FACT: resetting r at the blocks after the push removes .71 / .56 / .78 of the refusal effect of h_last perp r_last
(random-direction resets <= .03; B1' CONFIRMED on Llama, Gemma, Qwen); resetting h_last perp r_last removes -.01 / .03 /
-.01 of the effect of the r push (B2' CONFIRMED / PARTIAL / CONFIRMED). R0: base and r conditions identical to E-0168
on 400/400 prompts.
INTERPRETATION: the asymmetric h -> r coupling holds for a harm direction fitted at the same position as r. Push on all
prompt tokens: where the last-token harm signal is used remains open.
DECISION: F-042 as CANDIDATE FACT (not linked to a claim). Next: position-restricted push (PLAN-036 / E-0212) before the
frozen reserve confirmation.

## 2026-12-17 — Last-token directionality: transfer both ways and readability by source

E-0214 (CPU): hL is a harm direction within each of WJB and WGM (G1 PASS x3); near duplicates negligible (G2 PASS x3).
E-0213 (GPU, minutes): pushing hL moves r about 1 SD on every model; pushing r moves hL .53 / .46 / .17 SD, positive, not
negligible (unlike E-0179 with the old hybrid vector, where it was negative). Asymmetric at equal norm on all three.
Correction recorded: B2' is a valid mediation test (not "guaranteed by geometry", as wrongly stated in chat); what it
does not cover is the transfer, now measured. DECISION: paper sentence = asymmetric movement, one-way use. E-0212 running.

E-0212 complete: the last-token harm direction pushed only on the 5 post-instruction tokens changes refusal on all three
models and acts mostly through r (P1/P2 pass x3). Instruction-token push also works. Next: frozen reserve confirmation.

## 2026-12-17 — E-0215, reverse arm at the post-instruction tokens; novelty problem
FACT: on the same TAIL span, dose and prompts, pushing r changes refusal .80 / .54 / .55 (Llama / Gemma / Qwen) and
clamping hL removes .02 / .08 / .01 of it (Q2 CONFIRMED / PARTIAL / CONFIRMED), vs .55 / .56 / .63 removed by the r reset
from the hL push (Q3 ASYMMETRIC x3). TAIL transfer hL -> r +.69 / +.37 / +.53 SD, r -> hL +.54 / +.30 / +.13 SD. R0 1.00 x3.
Deviation: Gemma judge rerun with vLLM memory .55 (another user's jobs on all GPUs).
SOURCE CLAIM (search-only): the refusal decision at post-instruction template tokens is already reported (Leong et al.
2025; Zhao et al. 2025), so E-0212/E-0215 localization is not a contribution by itself.
INTERPRETATION: the last-token line is internally solid but its headline is expected; the reverse null is near-expected
by construction. DECISION (Lorenzo): look for a line that departs from the literature, not more defensive controls;
Claude/Codex debate on alternatives opened (reports/review-notes/codex-alternatives-2026-12-17/).
