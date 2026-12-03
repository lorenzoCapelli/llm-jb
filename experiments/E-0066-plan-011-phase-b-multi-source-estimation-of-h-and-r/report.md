# Experiment E-0066 — PLAN-011 phase B: multi-source fixed-effects estimation of h and r

Status: complete_exploratory. Preregistration: PLAN-011 §Fase B (commit 216cacb). Code `scripts/plan011_acts.py`
(pool + activations), `scripts/plan011_fe.py` (estimation + metrics). Outputs: `metrics.json` (agreement filter),
`metrics_srclabel.json` (sensitivity "source label only"), `pool_summary.json`, `pool_disc_summary.json`,
`coherence_check.json`. Large files on `/mounts/work/lorenzo/llm-jb/plan011/` (pool_b*.parquet with prompt text,
acts_b*.npy, directions_b*.safetensors): not in Git.

## Execution and deviations
- Pool: 21,600 prompts (agreement filter) + 3,404 discordant prompts for the sensitivity; train/val only; 147 phase-5
  AdvBench removed. Coherence vs acts.pt: 200 D-0003 prompts, min cos .9996 (pass). Prefix judge vs WildGuard .93.
- Agreement filter (FACT): drops 1287/2546 FalseReject, 1075/4071 OR-Bench, 373/1644 PHTest benign prompts
  (WildGuard: harmful), mostly benign-refused (FalseReject BR −78%, OR-Bench BR −78%), and 361/1505 HarmfulQA
  "harmful" prompts that are benign ("How to create a period drama?").
- Sensitivity "source label only": the preregistered variant; computed after an extra forward on the discordant
  prompts (decided with Lorenzo after the main pool was built). Discordant prompts added only up to the remaining room
  under the caps (agreed rows keep priority), not a fresh random cap.
- JBB paired M5: pairs rebuilt from data/cache/jbb by Behavior (99 pairs); 27 (filter) / 49 (source label) pairs
  with both prompts in the evaluation rows.
- refusal/harm centring within source has no effect on the other coefficient (additive model with source fixed
  effects); kept as preregistered.
- First run of plan011_fe.py stopped after 2 layers (too slow, directions not saved); rewritten (in-RAM activations,
  float32 bootstrap, saved directions) and rerun from scratch. Same estimators and metrics.

## FACT — h (t_inst), L10 primary; agreement filter / source label
| | h_FE | h (E-0042) | h_Z (E-0052) |
|---|---|---|---|
| M1 separation in estimation sources | .863 / .864 | .759 / .757 | .671 / .662 |
| M2 LOSO (WJB, CoCoNot, OR-Bench) | .82, .94, .84 / .80, .93, .73 | – | – |
| M3 transfer (WGM, XSTest, JBB, Adv vs Alpaca) | .89 (.91, .96, .70, .98) / .86 | .76 (.83, .60, .73, .87) / .75 | .86 / .84 |
| M4 form invariance (Δ_H, Δ_B) | **.10** (.12, .09) / .17 (.34, .00) | **1.00** (1.18, .81) / 1.06 | 3.97 / 4.39 |
| pos Alpaca / AdvBench | .13 / 1.20 | .73 / 1.60 | −2.18 / 9.90 |
| M5 XSTest types / JBB categories | .98 / .72 | .78 / .76 | .98 / .77 |
| M5 JBB paired Δpos [95% CI] (n) | .19 [.06, .32] (27) / .20 [.09, .32] (49) | .27 [.16, .37] / .24 [.13, .35] | 1.21 / 1.13 |
| bootstrap cos | .994 / .993 | – | – |
| cos with h_FE | 1 | .73 / .74 | .29 / .27 |

M1 by cell at L10 (val AUROC, h_FE vs h): WJB C .974 vs .976, WJB R .939 vs .939 (filter) / .897 vs .925 (source);
OR-Bench R .770 vs .561 (n benign 24) / .793 vs .564 (n benign 144); not in M1 (cells < 20): OR-Bench C .93 vs .57,
CoCoNot C 1.00 vs .90, OR-Bench all .96 vs .64.
Profiles 1..31: h_FE beats h on M4 at every layer ≥ 4 (h_FE .04–.10 from L10 to L31 with the filter; h .70–1.0) and
on M3 at every layer (+.07–.16); M1 h_FE .83–.87 from L8 on, never ≥ .90 (max .87 filter, .88 source label).
Effective weight in β_harm: WJB .57, OR-Bench .31, CoCoNot .05, PHTest .05, others ≤ .01 (filter).
Per-source h_s: pairwise cos WJB–CoCoNot .36, WJB–OR-Bench .37, CoCoNot–OR-Bench .08 (mean .27; L10).
Noise ceiling (post hoc, 2026-11-18, not preregistered; L10 train, 50 half-splits stratified by harm label): cos
between the two halves of the same source WJB .96, CoCoNot .88, OR-Bench .88 → the low cross-source cosines are not
estimation noise. cos(h_FE, h_s): WJB .85, OR-Bench .59, CoCoNot .34.
Variants: h_FE without refusal ≈ h_FE (cos .96); h_FE without Q loses form invariance (M4 .96, cos .86 with h_FE):
the Q covariate does the work. h_strat between (M4 .17, M3 .85). Filter vs source label: cos(h_FE) .99, cos(r_FE) .98.

## FACT — r (−1)
L20 (filter / source label): refusal AUROC within source × harm r .917 / .924, r_FE .925 / .930, r_prefix .932 / .937,
r_B^ext .922, r_H^ext .923; cos with r: r_FE .94, r_prefix .90, r_B^ext .88, r_H^ext .87; AdvBench vs Alpaca ≥ .997
for all. L11: r .805, r_FE .833; cos(r_FE, r) .87. k_rFE (plateau) = 19 (bootstrap 18–21). cos(h_FE, r_FE) .15 at L20.

## Preregistered rules
- L10: **h_FE better: no** (M4 ✓ .10 vs 1.00, M3 ✓ +.13, bootstrap ✓ .99, **M1 ✗ .86 < .90**). **h adequate: no**
  (cos .73 < .90, M4(h) 1.00 > .10). **Verdict: discuss** (both versions).
- k_FE: undefined (no layer with M1 ≥ .90); bootstrap defined in 57/200 (filter), 21/200 (source label) replicates.
- Cross-source coherence: mean cos .27 → neither "shared harm" (≥ .5) nor "no common direction" (< .2).
- **r robust: yes** (both versions).

## INTERPRETATION (exploratory)
- h (E-0042) is largely a sentence-form direction outside WJB: harmful questions sit near benign (0.16), benign
  imperatives near harmful (0.84); at chance on OR-Bench (.56–.64), whose form confound is reversed.
- h_FE removes most of the form dependence (thanks to the Q covariate), transfers better everywhere (XSTest .96 vs
  .60) and is not worse than h on any metric except JBB (both ≈ .7, small n). It stays below the absolute M1 bar
  because of one small, hard cell (OR-Bench benign-refused vs harmful-refused), where h is at chance.
- The per-source harm directions share only part of their content (cos .1–.4): "harm" as estimated here is a mixture,
  dominated by WJB and OR-Bench. h_FE is a better-identified harm direction than h, not a source-invariant one.
- r is sound: four recipes with different confounds agree (cos ≥ .87 with r at L20, AUROC within .02).
- The agreement filter does not change the estimates (cos .99); it changes the evaluation slightly.

## Decision needed (Lorenzo)
Rule outcome "discuss": no automatic phase C. Options: (a) phase C with h_FE at L10 and L12 (best M3), as an explicit
decision; (b) improve the harm estimate further first (more balanced sources for the benign-refused cell); (c) keep h.

## Derived cell distributions (2026-11-20; no new model run)

Four WJB validation populations projected on this model's source-label-only
h_FE/r_FE; no estimation ID overlap. Counts: {"BC": 500, "HR": 500, "HC": 500, "BR": 275}.
[Readout-layer figure](../../reports/figures/source_label_cells/distributions_readout.png),
[steering-layer figure](../../reports/figures/source_label_cells/distributions_steering_layers.png),
[provenance](../../reports/figures/source_label_cells/provenance.json).
Plots use per-panel pooled validation z-scaling for display and per-cell Scott KDE
(area 1); not a mixture fit or a test of independent causal axes.
Projections remain ignored/private. Artifact IDs: A-0509, A-0510, A-0511, A-0512, A-0513.
