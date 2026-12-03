## Round 20 verdict

PLAN-022 establishes that both fitted directions change **WildGuard-labeled refusal** on the selected validation prompts. Earlier clamps support a contribution from a refusal projection. An independent harm representation and a general `h → r → refusal` mechanism remain hypotheses.

Model order below is **Llama / Gemma / Qwen**.

### 1. Code and reproduction

- **N changes between reports and tables.** `plan022_perp.py:118–135` exports the bootstrap mean of N, while `plan022_sweep.py:323–324` and `plot_plan022_perp_standard.py:70–75` use observed success minus the best observed random. `plot_plan022_rshift_all.py:69–71` mixes the two estimators. This changes 16 of 24 h/perp entries by .01 at displayed precision. Examples include Qwen block-16 HR h **.28 vs .27** and block-13 BC perp **.21 vs .20**. Use the observed estimate with the paired interval.
- **Two scoring issues.** `plan022_sweep.py:300,337–341` calls baseline reversal-target success “cell-label agreement.” Llama BC baseline refusal is 6%, so +h’s **+89 pp vs label** is **+83 pp vs measured baseline**. Lines 259–261 and 300 also count missing refusal judgments as non-refusal. The single flagged Qwen error is BR, `r:T:16:16:rnd1`. That seed is below the best random, so the point N and selected A/8 results are unaffected. Saved booleans cannot identify valid `n/a` outputs.
- **Layer bootstrap and selection.** `plan022_phase3.py:63–99` fixes admissibility during resampling and source deletion, omits the planned S3–S5 bootstrap, and omits failed selections from interval quantiles. Its intervals describe conditional stability. `plot_plan022_perp_standard.py:28–35` skips admissibility and the .20 floor. Applying the full rule independently still gives **10/16/13**.
- **Reproduction.** Six CPU tests passed. Label/numeric parquet reproduced the three sweep grids, Zhao filter counts, all 24 standard-table rows and intervals, the perp layer curves’ point estimates, and E-0148/0150/0152 shifts. Baseline and h refusal labels matched across reruns. Harmfulness differed by one label each in Llama BR and Gemma HC/BR. Masks, signs, per-token scaling, projection and batch assembly showed no further numerical defect in the checks I could complete. U* includes the template prefix after token zero. I checked saved sigma provenance and vector norms, but did not complete the activation refit or verify regex labels, text identity, batch/single equivalence, or the exact E-0151 layer-contrast intervals.

### 2. What the evidence supports

- **FACT.** On S1 at A/8, h changes WildGuard refusal in the intended direction in all four cells on all three models. Against the measured baseline, BC rises **83/72/78 pp** and HR falls **45/23/41 pp**. At the A1 r blocks, BC rises **94/88/83 pp** and HR falls **86/77/82 pp**. HR net N is **.41/.21/.28** for h and **.80/.75/.64** for r. E-0145–0147. Strongest objection to generalization is reuse of selection prompts and an unaudited judge.
- **CANDIDATE FACT.** Same-block orthogonalized h retains positive net refusal effects in all four S1 cells on all three models. At original blocks, renormalizing perp leaves the large BC losses largely intact, including Qwen **80% h, 40% perp, 43% renormalized**. E-0149/0151/0152. Earlier 512-token A results support retained effects in Llama/Gemma, with Llama HC an exception against randoms at α16. Qwen’s earlier U* comparison was closer to equivalence. Strongest objection is dependence on block, span, dose and endpoint. E-0133/F-031, E-0139.
- **CANDIDATE FACT.** h and perp shift the later last-token r readout in the intended direction in all four cells on all three models. At A2 blocks, perp HR shifts are **−1.35/−.82/−1.43 pooled baseline SD**. E-0148/0149/0152. E-0118/0140 corroborate h shifts on all-val U*. Archived E-0131 gives stronger geometric evidence for Llama/Gemma, with **66–102%** of h’s shift retained after orthogonalizing against both axes and leaving the read token untouched. Strongest objection for PLAN-022 is direct perturbation of the read token.
- **INTERPRETATION.** Earlier interventions support a functional contribution from the clamped projection. Distributed template-prefill clamps attenuated BC by **.65/.46/.87** and HR by **.35/.87/.63**. E-0046/0078/0142. Archived source-label clamps give BC **.649/.346** for Llama/Gemma, F-018. Earlier r dose sweeps support behavioral control, with high-dose random failures, E-0045/0076/0141. Strongest objection is protocol heterogeneity, including WJB h for the original Llama clamp and legacy r bases. A distributed clamp can override several pathways.
- **FACT.** E-0144’s within-source bootstrap mean cosines exceed .99 at their minima. E-0143’s Zhao-versus-FE cosines near .625 depth are **.17/.29/.36 for h** and **.89/.86/.83 for r**. These are geometric comparisons under fixed training mixes. Archived E-0135/F-032 shows substantial h rotation under reweighting in Llama/Gemma despite stable r.

### 3. Wording to correct

- `research/FINDINGS.md:45`, “the weak removal of h is mostly deflection or reinterpretation counted as refusal by the judge.” **Replace with** “On HR, WildGuard refusal is 54/77/57%, while the post hoc regex flags 3/20/2%. The frequency of deflection or reinterpretation remains unmeasured.”
- `research/FINDINGS.md:25,44`, “the Llama chain replicates on a second model” and “the Llama/Gemma h→r→refusal pattern repeats on a third model with all choices re-derived.” **Replace with** “Earlier, model-specific steering and clamp protocols produced qualitatively similar BC effects.” The F-033 inference that “−h’s limit lies upstream” remains a hypothesis.
- E-0149 `report.md:32`, “r still moves under perp (it is rebuilt downstream).” **Replace with** “Perp changes the later r projection after removing overlap with the injection-block r axis.” E-0148’s Qwen **.66 SD** is a geometric contribution from the residual addition. Its downstream behavioral role remains unresolved.

### 4. A1 and A2

**A1** is defensible for scheduling an intervention. It overrides the unconstrained r choices **8/14/14 → 11/17/17**, with observed C **.645→.745 / .680→.765 / .625→.555**. Qwen’s block-17 readout sees the injection itself, **±4.94 SD** in E-0150. With A2’s h block 13, r block 14 already satisfies A1. Use 14 for the primary Qwen comparison, retain 17 as sensitivity, and read strictly after injection. Clamp onset can be set independently of the r steering block.

**A2** is justified as a controlled perturbation. Treat **10/16/13** as post hoc confirmation candidates. Their C values are **.468/.353/.250** against peaks **.575/.433/.305**. Qwen 13 clears the cutoff by .006 and shifts the behavioral profile, with perp BC/HC refusal **24/42%** versus **40/77%** at 16. Keep same-block h and renormalized perp. Readouts **20/26/17** give unequal h-to-read gaps **10/10/4**. Add a matched-gap readout and a push excluding the read token. A phase-4 clamp needs explicit PLAN-022 vectors, masks and dose because `plan009_clamp.py:34–45,214–233` still loads legacy settings.

### 5. Confounds, ranked

1. **Judge.** Blind human scoring of saved refusal, deflection, fulfillment and harmfulness. **No GPU.**
2. **Cell/source labels.** Audit original labels and report source-stratified results. **No GPU.**
3. **Selection reuse.** Evaluate frozen choices on disjoint prompts. **GPU.**
4. **Sign by cell.** Cross both signs on the same prompts against a measured baseline. **GPU.**
5. **64-token cap.** Compare paired 64-token prefixes and 512-token completions. **GPU.**
6. **Readout geometry.** Exclude the read token and measure after a matched block gap. **GPU.**
7. **Norm/first token.** Compare A/A0/U*/T at matched total norm. **GPU.**
8. **Random controls.** Use fresh seeds at actual intervention norms. Qwen BR’s strongest h/r randoms already produce **49%/57% non-refusal**. **GPU.**

### 6. Next

1. Reconcile N, baseline labels, missing judgments and table provenance. **Stop when one scorer reproduces every published row.**
2. Audit existing HR and Qwen BC judgments blind. **Retain behavioral wording only where adjudication preserves the contrast.**
3. Freeze disjoint prompts, blocks, signs, readouts and primary contrasts. **Require documented split disjointness and a full admissibility check.**
4. Run the paired 512-token confirmation. **Retain each effect only if its prespecified held-out interval clears the margin.**
5. Clamp only confirmed contrasts. **Require BC attenuation’s lower bound above .30 and attenuation exceeding matched random clamps before claiming a contribution.**