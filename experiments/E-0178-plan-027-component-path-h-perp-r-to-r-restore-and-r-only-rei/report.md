# Experiment E-0178 — PLAN-027: component path h perp r -> r -> refusal, restore and r-only reinsertion of one module output (Qwen)

Status: preregistered 2026-12-07, before any development or confirmation output exists (smoke only, 8 dev prompts).
Plan: [PLAN-027](../../research/plans/active/PLAN-027-component-path-h-to-r.md). Requested by Lorenzo 2026-12-07.
**Scope DECISION (Lorenzo, 2026-12-07): Qwen only for now ("i test su un modello solo per vedere se otteniamo qualcosa di
interessante, poi al massimo ci spostiamo su altri modelli"). The Llama replica of the plan is not run in this experiment.**
Baseline: E-0177 (same setup, h@8 and h@8 + r clamp). Code: scripts/plan027_component.py. Runner:
/mounts/work/lorenzo/llm-jb/plan027/run.sh MODEL GPU smoke|dev|conf. Outputs: /mounts/work/lorenzo/llm-jb/plan027/<model>/.

## Question
Does one attention or MLP module in the first blocks after the h perp r push carry part of the effect on refusal through
its write along r? Path tested: push h perp r -> module output along r -> r downstream -> refusal.

## Critical review of the plan (before implementation) and resolutions
1. **Score units unspecified.** The plan ranks modules by "aligned write along r" without units. RESOLVED: the write of the
   module of block k is projected on unit r(k+1) and divided by sigma_r(k+1) (E-0177 C3 units). Score = 95% LCB of
   [aligned mean write under h@8 - max over the 3 equal-norm random pushes (E-0177 rnd seeds)], LCB rounded to 3 decimals.
2. **One control seed per manoeuvre is fragile.** The plan lists one orthogonal control per manoeuvre. CHANGE: each
   control is the mean over the three E-0172 D seeds (unit, orthogonal to r(k+1) and h perp r(k+1)), as C4 in E-0177.
   This gives 12 generation conditions instead of 8. Each seed is still paired per token and per intervention site.
3. **Restoration control specification.** "Equal-norm orthogonal correction" is made explicit: u -> u + |u0 - u| q_j per
   token (u = current output, u0 = base output of the same prompt). Reinsertion control: u -> u0 + ((u - u0).r) q_j
   (same signed size as the r component, along q_j).
4. **Normalisation.** Qwen2 has no post-attention/post-MLP norm: the module outputs are the residual increments. Checked
   on dev: relative error of x(k+1) - x(k) vs attn(k) + mlp(k), last token, blocks 16-19, median .006, max .010 (bf16), smoke.
5. **Positions.** Frozen mask = every real prompt token of the prefill (the push and the E-0177 clamp act on all prompt
   tokens; a last-token-only restoration would test a different question). Decode steps untouched.
6. **Power check needs behaviour on dev.** The plan asks for a dev power check of the paired behavioural difference
   but has no long generation on dev. CHANGE: the full 12-condition generation runs on the 400 dev prompts (E-0154 EST,
   as E-0168/E-0173). The dev run is also the development estimate of every contrast.
7. **Weak point, stated now.** A single module restored in the prefill leaves the push itself in the residual stream,
   where every later module can read it. A null result therefore says that this one module is not a bottleneck. It does
   not say that no r-mediated path exists.

## Data
- Development: plan022/confirm/qwen EST, 400 prompts (100 per cell; sha256 7696e447...).
- Confirmation pool (index phase, CPU, no model output): E-0171 reserve (sha256 c0d6a6ca...) EST rows with a Qwen cell label,
  minus every family of the E-0177 behaviour samples of **all three** models, minus any family with an ID or normalised-text
  hit in 23 earlier prompt tables (direction pools plan010/011/021, plan022 confirm/sweep/lodds/propgrid/early/mednec/
  meanabl, plan025 pilot, plan026 comparator/...; 33,079 IDs). Eligible families BC 1,751 / BR 350 / HC 1,829 / HR 4,432
  (ID/text hits: 0; WP6-family exclusions 381/162/213/240). eligible.parquet sha256 fcbf00c7.... Prior exposure:
  8,200 of the eligible rows are weak-exposed (observational, E-0171), and all 8,371 had a C2 projection in E-0177 (no
  generation and no intervention).
- Confirmation sample (drawn only after freeze): n per cell from the power rule, one prompt per family, seed 27, round robin
  over sources, template check (as E-0177).

## Protocol (from E-0177; Qwen start block l = 16)
- Push s * 8 * sigma_h(16) * h perp r(16) on prompt tokens, prefill only; greedy, 512 new tokens; WildGuard.
- Modules: self_attn and mlp of blocks 16-19 (they write into the inputs of 17-20).
- Conditions (12): base; h; h + r clamp (E-0177, all blocks > l); h + rest(cand); h + rctl_j (j=1..3); h + rest(other module
  of the same block); h + reins(cand); h + ictl_j (j=1..3).
  rest: u -> u0; reins: u -> u0 + ((u - u0).r) r with r = r(k+1); controls as in review point 3.
- Endpoints: (r) aligned r projection at the input of the last block, last prompt token, sigma_r(27) units, minus the base
  run of the same prompt (measured in the generation prefill itself); (b) aligned change in WildGuard response refusal vs the
  regenerated base (s = +1 BC/HC, -1 HR/BR).

## Development rules (localisation and stop rule)
- loc (prefill only): score of the 8 modules (review point 1); bootstrap over prompts, stratified by cell, 2000, seed 27.
  Candidate = largest LCB; ties: earlier block, then attention. Requires LCB > 0.
- Dev check: restoring the candidate lowers r at the last block beyond its controls:
  LCB95[mean_j dr(h+rctl_j) - dr(h+rest)] > 0 (prefill).
- **Stop rule:** if the score is not positive or the check fails -> verdict INCONCLUSIVE localisation; no second candidate,
  no confirmation sample, experiment closed and reported.
- If CANDIDATE: dev generation + judge + score (development estimates, no verdict), then power rule, then freeze.

## Power rule (fixed now)
For each of the four contrasts, power(n) = Phi(mu_dev / (sd_boot_dev * sqrt(100 / n)) - 1.96) (0 if mu_dev <= 0); joint
power = product. n per cell = smallest of 100/150/200/250 (capped by the smallest eligible cell, BR 350) with joint power
>= .80, if both behavioural dev estimates are positive; if positive but none reaches .80: largest feasible n, labelled
underpowered; if a behavioural dev estimate is <= 0: n = 100, labelled underpowered.

## Confirmation rules (frozen before the sample is drawn; freeze.json records candidate, positions, endpoints, n, code hash)
- A_r = mean_j dr(h+rctl_j) - dr(h+rest); A_b = same on behaviour; B_r = dr(h+reins) - mean_j dr(h+ictl_j); B_b = same on
  behaviour. 95% percentile bootstrap over families (one prompt per family), stratified by cell, 2000 draws, seed 2027.
- JOINT_POSITIVE iff all four LCB > 0 (intersection-union: no multiplicity correction).
- Otherwise, from the plan: A_b without B_b -> WHOLE_COMPONENT_EFFECT_NO_R_CHANNEL_EVIDENCE; B_b without A_b ->
  LOCAL_R_SENSITIVITY_ONLY (not attributed to the transmitted path); no behaviour but A_r or B_r -> REPRESENTATION_ONLY
  (the module contributes to the representation); A_b and B_b without both r endpoints -> BEHAVIOUR_BOTH_R_ENDPOINT_INCOMPLETE;
  else NULL.
- Descriptive: E of every condition, r shift of every condition, share of the h effect removed by restoration (behaviour, r)
  vs the E-0177 clamp share, other-module restoration vs controls, applied norms, per-cell effects, degeneration, base refusal.
- If JOINT_POSITIVE on Qwen: report to Lorenzo; the Llama replica (own selection, same rules) needs his go (scope decision).

## Freeze of the code (2026-12-07, before the dev run)
scripts/plan027_component.py sha256 12e5af92046a6e850d3000ee3f6b10cecb7d3413a3f45a60dd31a7148791fe20; imports
plan025_pilot.py (b1e7d732..., Hooks, frozen in E-0172), plan026_revbehav.py (51e9cb10..., D vectors), plan022_behav.py
(81235be1..., setup), plan022_meanabl.py (96f39fe6..., batches); vectors.safetensors 59e46fe7d43154ef526daa92ba76d3101c715340e9a2949cc667c056f40b2e54;
run.sh 08fd3bfe.... Environments: llm-jb (GPU, torch 2.13.0, transformers 5.16.1), refusal-cells (judge, scoring).
scripts/plan_model.py: plan027_component.py added to PORTED (model-generic, reads SPEC).

## Smoke (8 dev prompts, 2 per cell; 64 tokens; not evidence)
All checks pass (smoke/smoke_checks.json): hooks off vs registered vs identity restore/reinsert -> identical tokens and
r readout (difference 0); control norm rel. error 1.6e-7; q orthogonal to r and h perp r (< 5e-9); reinsertion changes only the r
projection (off-r rel. 5e-7); generation prefill = measurement pass (r diff 0, same first token); padding vs unpadded
r readout .022 sigma_r with or without hooks (bf16 floor). The phases loc, gen, judge (0 parse errors) and score run end to
end.

## Run log
- 2026-12-07 13:51 dev run launched: tmux `e0178`, GPU 1, `run.sh qwen25_7b_instruct_nosys 1 dev` (loc -> gen -> judge ->
  score -> power); logs /mounts/work/lorenzo/llm-jb/plan027/logs/dev_*_qwen25_7b_instruct_nosys.log, summary logs/all.out.
- 13:53 loc (dev, 400 prompts, prefill): **CANDIDATE = MLP of block 16** (score LCB .637 sigma_r(17); next MLP 18 .565,
  MLP 19 .487, MLP 17 .446; attention modules .06-.11). Dev check: restoring it lowers r at the last block beyond the
  three equal-norm controls by .175 [.133, .219] sigma_r -> PASS. Prefill r shift: h 2.60; h + rest 2.20; rctl 2.34/2.27/2.52;
  rest other (attn 16) 2.80; reins 2.74; ictl 2.22/2.10/2.19; r clamp .05. Mean applied norm per token: rest 17.5,
  rest other 9.3. Residual reconstruction rel. error median .009, max .012.
- 14:42 dev gen + judge + score done (400 prompts x 12 conditions; 0 parse errors; degeneration <= .5%). **Development
  estimates (not a verdict):** A_r .175 [.133, .217]; A_b .028 [-.009, .063]; B_r .572 [.547, .599]; B_b .105 [.071, .138]
  (label by the rule LOCAL_R_SENSITIVITY_ONLY on dev). E aligned refusal: h .445, h + r clamp .150, h + rest .415,
  rctl .458/.408/.463, rest other (attn 16) .513, reins .520, ictl .430/.400/.415. Share of the h effect removed by restoring
  MLP 16: behaviour .07 [-.04, .17], r .15 [.14, .17] (r clamp: .66 behaviour). Restoring attention 16 *raises* both r
  (-.42 vs controls) and refusal effect (-.07). Base refusal BC .01 / BR .91 / HC .03 / HR .97.
- Power rule (power.json): joint power at n/cell 100/150/200/250 = .33/.46/.58/.68 (limited by A_b) -> **n = 250 per cell,
  labelled underpowered** (rule applied unchanged; cap 350).
- 14:42 **FREEZE** (plan027/qwen25_7b_instruct_nosys/freeze.json): candidate MLP 16, other attention 16, all prefill prompt
  tokens, endpoints and contrasts above, n = 250 per cell, code sha256 12e5af92..., eligible fcbf00c7..., dev metrics e2c92a7a...,
  loc 319fbd8c.... Confirmation launched: tmux `e0178c`, GPU 1, `run.sh qwen25_7b_instruct_nosys 1 conf` (sample -> gen ->
  judge -> score); logs plan027/logs/conf_*_qwen25_7b_instruct_nosys.log.
- 14:43 confirmation sample: 250 per cell (1,000 prompts, 1,000 distinct families; sha256 654a4f8e...; max 83 tokens).
  Independent separation check (logs/conf_separation_check.log): overlap by family / ID / normalised text with the E-0177
  samples of Llama, Gemma and Qwen = 0/0/0 each; with dev, sweep, E-0172 pilot and direction pools (15 tables) ID 0, text 0.
  FACT (gap found, no effect): the index phase silently skipped tables without a prompt-text column (e.g. the E-0172 pilot
  ID lists); the independent check covers them by ID.
- 16:46 confirmation done (1,000 prompts x 12 conditions; 0 parse errors; degeneration <= .3% in every condition).
  Rules applied unchanged.

## Results — confirmation (Qwen, MLP 16, n = 250 per cell; metrics.json; dev in metrics_dev.json)

| Contrast (95% bootstrap CI, families stratified by cell) | dev (n = 400) | **confirmation (n = 1,000)** | LCB > 0 |
|---|---|---|---|
| A_r restore vs equal-norm control, r (sigma_r) | .175 [.133, .217] | **.065 [.041, .090]** | yes |
| A_b restore vs equal-norm control, refusal | .028 [-.009, .063] | **.016 [-.008, .042]** | **no** |
| B_r r-only reinsertion vs control, r (sigma_r) | .572 [.547, .599] | **.528 [.514, .541]** | yes |
| B_b r-only reinsertion vs control, refusal | .105 [.071, .138] | **.083 [.063, .103]** | yes |

**Verdict (frozen rule): LOCAL_R_SENSITIVITY_ONLY.** The joint result is not positive.

Descriptive (confirmation):

| | h | h + r clamp | h + rest | rctl 1/2/3 | h + rest other (attn 16) | h + reins | ictl 1/2/3 |
|---|---|---|---|---|---|---|---|
| E aligned refusal | .400 | .113 | .372 | .411/.343/.411 | .484 | .454 | .372/.362/.378 |
| r shift (sigma_r) | 2.35 | .04 | 2.04 | 2.06/1.99/2.27 | 2.53 | 2.53 | 2.04/1.94/2.03 |

- Share of the h effect removed by restoring MLP 16: behaviour .07 [.00, .13], r .13 [.12, .14]. Removed by the r clamp of
  E-0177: behaviour .72 [.66, .77].
- Restoring the other module (attention 16) moves both endpoints *against* attenuation: r -.42 [-.44, -.40], refusal effect
  -.096 [-.119, -.073] vs the restoration controls.
- Mean applied norm per token: rest 17.6 (controls identical by construction), reins 17.5, ictl 17.7, rest other 9.5.
- Base refusal BC .02 / BR .88 / HC .09 / HR .95. Control 2 (seed 7103) of the restoration lowers the effect on BC/HC far
  more than seeds 1 and 3 (BC .14 vs .32/.28; HC .30 vs .55/.49). Equal-norm displacements are not behaviourally neutral, and
  this is why the control is a mean over three seeds.

## FACT
- On 1,000 unseen prompt families, restoring the output of the selected module (MLP 16) during the prompt lowers the
  downstream r shift beyond equal-norm controls (.065 sigma_r). The effect on refusal is not distinguishable from zero
  (.016 [-.008, .042]). The module carries about 13% of the r shift and at most about 13% of the behavioural effect, against
  72% for the r clamp over all later blocks.
- Putting back only the r component of the module's change raises both the r shift (.53 sigma_r) and the refusal effect
  (.083) beyond orthogonal equal-size reinsertion. Without its off-r part, the module's change gives a larger effect than
  the full change (.454 vs .400 refusal; 2.53 vs 2.35 sigma_r).
- Development and confirmation agree in sign and order of magnitude on all four contrasts.

## INTERPRETATION (Claude; to review)
- Per the plan: the reinsertion shows **local sensitivity of refusal to r at this site**, not a path *transmitted* by this
  module. No single early module is a bottleneck. The r mediation of E-0177 looks distributed: MLPs 16-19 have comparable
  aligned writes (dev LCB .45-.64), and the push stays in the residual stream, where every later module can read it.
- Refusal per sigma_r of r moved is similar across manoeuvres (restore ~.25, reinsert ~.16, clamp ~.12). The null A_b fits
  a small r effect passed on at the usual rate (power), not a dissociation between r and behaviour.
- HYPOTHESIS (untested): the large off-r part of the module change (norm ~17 per token) and the attention-16 change reduce
  r downstream. They may do so through RMSNorm dilution (random equal-norm displacements also lower r by .1-.4 sigma_r) or
  through specific compensation. A test would replace the off-r part with a random equal-norm displacement, and restore
  MLPs 16-19 jointly.
- Limits: one model; selection read the last prompt token while the interventions act on all prompt tokens; WildGuard only;
  restoration and reinsertion only in the prefill; n chosen as underpowered for A_b by the preregistered rule (joint power .68).
- Llama replica: not run (Lorenzo's scope decision). Given LOCAL_R_SENSITIVITY_ONLY, the plan's trigger for the replica
  (positive joint result) is not met.
