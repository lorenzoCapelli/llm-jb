# Experiment E-0191 — Joint push of h perp r and h_Z perp r in the E-0177 pipeline: additivity and equal-norm gain on downstream r and refusal, Llama only

Status: complete_exploratory 2026-12-11 (frozen 10:51; full run done 11:43; Lorenzo OK: "ok lancia il full"). Exploratory, one model.
Requested by Lorenzo 2026-12-11 ("ma noi non abbiamo mai verificato se h zhao e h perp r hanno un effetto combinato su r
e di conseguenza sul rifiuto?" ... "lo farei solo su llama per vedere come funziona").
Parents: E-0177 (protocol, sample, h perp r @ 8 outputs), E-0189 (h_Z perp r @ 8 outputs, same prompts), E-0181 (net r
shift definition), E-0190 (r input map; linearity only at small dose), E-0126 / E-0057 (archived pilots, raw directions).
Code: scripts/e0191_joint.py (wrapper like e0189_zhao_arm.py: gen/judge are the frozen plan025_wp6 functions with OUT,
plan022_sweep.PH0 and the condition list redirected; only the h vector, its scale and the conditions change).
Outputs: /mounts/work/lorenzo/llm-jb/plan030/joint/{phase0,joint,hm,zm}/llama3_8b_instruct/{smoke,full}/.

## Why
E-0189 replaced h perp r with h_Z perp r one at a time. It never pushed both together. The two directions are almost
unrelated at Llama block 11 (cos .236), and each moves downstream r beyond equal-norm randoms (net 1.85 and 1.27 sigma_r).
The open question: **do they combine on r, and through r on refusal?** Three possible answers, each with a different
reading:
- additive (the joint shift is the sum of the singles): two independent inputs feeding r through a roughly linear route
  (consistent with E-0190's first-order map and the shared amplifier of E-0187);
- sub-additive: saturation or a shared bottleneck downstream (E-0126 saw this at high dose with raw directions);
- super-additive: interaction between the two inputs (not predicted by anything so far).
Separately: at a fixed injected norm, is it better to spend it on both directions than on the better one alone?

The earlier pilots do not answer this. E-0057 removed {h, h_Z} (mean ablation, not a push) and E-0126 pushed raw ĥ + ĥ_Z.
Both were archived, 25-100 prompts, without projecting out r (part of the effect went straight along r), without singles
at matched norm, without the r clamp and without the geometric-term correction.

## Known before these rules (FACT)
- Llama block 11, from saved vectors (e0191 --phase vec, 2026-12-11): u_h = unit h perp r(11) (E-0144), u_z = unit
  h_Z perp r(11) (E-0189 vectors), cos(u_h, u_z) = .2363, **kappa = |u_h + u_z| = 1.5725**. Pushes built by the frozen
  pipeline from the arm files match the intended vectors to 1e-8.
- E-0189 Llama (test sample, 400 prompts): net r shift at the last block, h perp r@8 1.85, h_Z perp r@8 1.27 sigma_r
  (kappa_Z .69); E(h@8) .53, E(h_Z@8) .39; forward share through r .55 vs .35; by sign, induction BC+HC .47 vs .23,
  removal BR+HR .59 vs .56.
- Linear predictions from these numbers (descriptive only, stated before data): joint 1.85 + 1.27 = 3.12; h perp r at
  joint norm 1.5725 x 1.85 = 2.91; h_Z perp r at joint norm 2.00; **so even a perfectly linear route gives a small
  equal-norm gain of ~.21 sigma_r** (projection of two positively coupled, nearly orthogonal inputs).
- E-0190 Llama: the downstream r response is ~linear up to alpha 2-4; at alpha 8 the mean shift is still roughly
  first-order, per-prompt it is not. At alpha 16, random pushes lower r in the refusal cells (aligned +1.05 BR, +2.39 HR
  for rnd1). The joint push sits at 8 x 1.57 = 12.6 sigma_h, between the two.

## Design
Everything is E-0177 except the vector and its scale: Llama, push at block 11 on prompt tokens, prefill only, sign
s = +1 on BC/HC, -1 on BR/HR; greedy, 512 new tokens; WildGuard response refusal; prefill r readout at the last block
input, last prompt token; r clamp and D1..D3 as in E-0177 (D orthogonal to r and to the arm's h direction).

| arm | pushed vector (times s) | norm | conditions generated | source |
|---|---|---|---|---|
| H8 | 8 sigma_h u_h | 8 sigma_h | (exists) | E-0177 outputs |
| Z8 | 8 sigma_h u_z | 8 sigma_h | (exists) | E-0189 zhao arm |
| **J** | 8 sigma_h (u_h + u_z) | 12.6 sigma_h | base, J, J + r clamp, J + D1..D3 | new |
| **Hm** | 8 kappa sigma_h u_h | 12.6 sigma_h | base, push | new |
| **Zm** | 8 kappa sigma_h u_z | 12.6 sigma_h | base, push | new |

Each new arm also reads r under the 3 E-0177 random directions at 12.6 sigma_h (same seeds; identical across new arms;
reported as a check). Implementation: an arm file stores h := u_h + u_z (J), orig h (Hm) or h_Z (Zm), with sigma_h :=
kappa x sigma_h; r and sigma_r are unchanged.

## Preregistered rules
All quantities are paired over the same prompts. Bootstrap: stratified by cell, 2000 draws, seed 2191, 95% percentile
CIs. net(X) = aligned r shift at the last block under X minus the direct geometric term of X's injected vector on
r(last) (E-0181), in sigma_r(last) units. E(X) = aligned change in WildGuard refusal vs the arm's own base.

**Gate.** NOT_READABLE (for V1, V2) if the lower bound of net(J) - max_j net(rnd_j at 12.6 sigma_h) <= 0.

**V1 — additivity on r (main question).** I_r = net(J) - net(H8) - net(Z8). Margin m = .20 x (net(H8) + net(Z8))
(full-sample value; ~.62 sigma_r expected).
- ADDITIVE if the CI of I_r lies within [-m, m];
- else SUPERADDITIVE if lower bound > 0; SUBADDITIVE if upper bound < 0; INCONCLUSIVE otherwise.

**V2 — equal-norm gain on r.** G_r = net(J) - max(net(Hm), net(Zm)) (max taken within each draw).
JOINT_GAIN if lower bound > 0; JOINT_LOSS if upper bound < 0; NO_DETECTABLE_DIFFERENCE otherwise. Reported next to
the linear prediction G_r(lin) = net(H8) + net(Z8) - kappa x max(net(H8), net(Z8)).

**V3 — equal-norm gain on refusal (the behavioural question).** G_E = E(J) - max(E(Hm), E(Zm)), same labels.
The rate interaction I_E = E(J) - E(H8) - E(Z8) is **descriptive only**: E(H8) + E(Z8) = .92 is near the ceiling, so a
negative I_E is forced (E-0126 lesson).

**V4 — does the joint effect on refusal pass through r?** E-0177 C4 estimand on J: med_fw = mean_j E(J + D_j) -
E(J + r clamp); PASS if one-sided bootstrap p < .05. Forward share F_J = med_fw / E(J), reported next to .55 (H8) and
.35 (Z8).

**Descriptive only:** net and E by sign (induction vs removal) and by cell for every arm (E-0190: large pushes lower r on
refused prompts; E-0126: combining did not help removal); measured/linear ratios for J, Hm, Zm; degeneration and
WildGuard-harmful rate under every push; random readouts at the joint norm.

**Reproducibility checks:** base refusal agreement of Hm, Zm, H8 (E-0177) and Z8 (E-0189) with J's base >= .97, else
the affected arm is regenerated with the same code before scoring; random readouts identical across new arms; 400
prompts, every condition present.

**Reading by outcome (exploratory; no paper sentence is licensed by one model).**
- ADDITIVE + V2 close to G_r(lin): two separate inputs summed on a linear route. The combination is worth only what
  linear superposition gives.
- SUBADDITIVE: shared saturation/bottleneck downstream of block 11; the two directions are partly redundant inputs.
- SUPERADDITIVE: interaction; would need replication (Gemma/Qwen) before any claim.
- V3/V4 decide the "consequently on refusal" part: a gain in r without a gain in refusal (V2 gain, V3 no difference)
  repeats the F-036 pattern (r moves, behaviour does not).
If the result is informative, the replication on Gemma and Qwen uses the same rules unchanged (separate experiment).

## Open decisions (Lorenzo)
1. **Sample.** Default: the E-0177 test sample (400 Llama prompts, 100 per cell). The H8/Z8 outputs exist on it and the
   comparison is paired with E-0177/E-0189 at no extra cost. It is the third use of these prompts (after E-0179 and E-0189).
   Alternative: the 400 development prompts of E-0184/E-0186, which protects the test reserve but needs H8 and Z8
   regenerated (2 more push-only arms, ~+40% GPU time).
2. **Dose.** Default: each component at full dose (alpha 8 each, joint norm 12.6 sigma_h, as E-0126 option b), with
   singles matched at 12.6. Alternative: joint at the norm of a single (8 sigma_h, i.e. 8/kappa each); this removes the
   dose increase but tests a different question (direction mix at fixed norm only, no additivity test).
3. Margin .20 for ADDITIVE (default).

## Decisions (2026-12-11)
DECISION Lorenzo ("ok default, lancia lo smoke"): 1. E-0177 test sample; 2. alpha 8 per component, singles matched at
12.6 sigma_h; 3. margin .20.

## Limits (known now)
- One model, one seed, one site (block 11, chosen for h perp r); WildGuard only (WP-B audit pending); prefill readout at
  the last prompt token; additive high-norm pushes.
- I_r uses H8/Z8 from earlier runs (same code and prompts; bf16 greedy is deterministic in E-0189: base agreement 1.00).
- At 12.6 sigma_h the push is beyond the linear regime of E-0190; sub-additivity can come from generic large-push
  effects. The random readout at the same norm and the by-cell split are there to show this, not to correct for it.
- Shared-output objection (Codex round 35) applies: additivity on r does not show two separate routes, only two inputs.

## Estimated cost
J 6 conditions + Hm 2 + Zm 2 = 10 generations x 400 prompts x 512 tokens, plus judging: ~1 h on 4 GPUs split by cell
(E-0189 ran 11 conditions per model on one GPU).

## Execution
Phase vec (CPU, 2026-12-11): /mounts/work/lorenzo/llm-jb/plan030/joint/phase0/phase0_llama3_8b_instruct.json (written by
code 71c4fbd7...; phase_vec unchanged since). Vectors: joint c058b484..., hm 97294442..., zm 3d0e098a... (from E-0144
894b260e... and E-0189 568306a6...).

### Smoke (2026-12-11, E-0177 smoke prompts = development prompts, 2 per cell, 64 tokens; GPUs 0-2)
- First attempt failed before generation (recursion in the condition patch; fixed: the arm list filters the saved
  E-0177 list). Logs of the failed attempt: plan030/logs/smoke_try1/.
- Second attempt: sample, gen, judge on joint/hm/zm, score. Checks: arm vector hashes in meta = phase0 hashes on all
  three; joint has 6 conditions, hm/zm 2; 0 parse errors, 0 degeneration; base texts identical across the three arms
  (1.00) and identical to the E-0177 smoke base (BC, 1.00); push texts differ across arms (joint vs hm .00, joint vs zm
  .125, hm vs zm .00); r clamp changes the joint text (7/8); base and random readouts identical across arms (max
  difference 0.0, blocks 1-31; block 0 is NaN as in E-0177, r(0) = 0, never used).
- V1 not computed in smoke: the E-0177 Llama smoke has no judged.parquet (as noted in E-0189). In the full run H8/Z8 come
  from the E-0177 and E-0189 full outputs.
- Disclosure: the smoke score was seen (8 development prompts, 64 tokens; not evidence; no rule changed).

### Freeze (applied 2026-12-11 10:51, full launch; hashes verified at launch)
sha256: scripts/e0191_joint.py c89cc751...; scripts/plan025_wp6.py 353cba28... (E-0177, unchanged); scripts/e0189_zhao_arm.py
2aa72c40... (E-0189, unchanged); launcher /mounts/work/lorenzo/llm-jb/plan030/run_e0191.sh 364ed795....
Full run: tmux `e0191`, run_e0191.sh full GPU_joint GPU_hm GPU_zm; logs plan030/logs/full_*.

## Results (2026-12-11; full run 10:51-11:43; rules applied unchanged)
400 E-0177 test prompts, all arms paired; 0 WildGuard parse errors; base refusal agreement with the joint arm: hm .9975,
zm, H8 (E-0177), Z8 (E-0189) 1.00 (>= .97, no regeneration). Degeneration under the push: J .025, Hm .0075, Zm .0575
(H8 .0025, Z8 .005). Copied: metrics_llama3_8b_instruct.json.

**Gate passed:** net(J) - max random at 12.6 sigma_h = .41 [.33, .48].

| verdict | estimate [95% CI] | label |
|---|---|---|
| V1 additivity on r: I_r = net(J) - net(H8) - net(Z8) | -1.85 [-1.96, -1.75] (margin .62) | **SUBADDITIVE** |
| V2 equal-norm gain on r: net(J) - max(net(Hm), net(Zm)) | -.32 [-.35, -.29] (linear prediction +.21) | **JOINT_LOSS** |
| V3 equal-norm gain on refusal: E(J) - max(E(Hm), E(Zm)) | -.07 [-.12, -.02] | **JOINT_LOSS** |
| V4 joint effect on refusal through r (med_fw beyond D) | .17 [.12, .22], p .0005; F_J .30 [.22, .38] | **PASS** |

Net r shift at the last block (sigma_r) and refusal effect E, overall and by sign:

| arm | norm | net r | measured / linear | E | net r induction (BC+HC) / removal (BR+HR) | E induction / removal |
|---|---|---|---|---|---|---|
| H8 (h perp r) | 8 | 1.85 | - | .53 | 1.16 / 2.54 | .47 / .59 |
| Z8 (h_Z perp r) | 8 | 1.27 | - | .39 | .53 / 2.01 | .23 / .56 |
| Hm (h perp r) | 12.6 | 1.59 | .55 | .52 | .63 / 2.54 | .39 / .65 |
| Zm (h_Z perp r) | 12.6 | 1.17 | .58 | .63 | -.12 / 2.45 | .46 / .81 |
| **J (both, 8 each)** | 12.6 | **1.27** | **.41** (pred 3.12) | .56 | **-.14** / 2.68 | .37 / .76 |

Random directions at 12.6 sigma_h: net .21 / .78 / .86. I_E (descriptive, ceiling-confounded): -.36. WildGuard-harmful
under the push: J .17, Hm .12, Zm .17 (H8 .10, Z8 .11).

Post hoc descriptive check (CPU, not preregistered): net r of the three randoms by cell, at 8 (E-0177) vs 12.6 sigma_h
(joint arm): BC -.25/.44/.38 -> -.22/.52/.80; HC -.22/.39/.33 -> -.35/.34/.65; BR -.16/.37/.25 -> .25/.81/.63;
HR .14/.53/.62 -> 1.17/1.47/1.38.

## Interpretation (Claude; to review)
- FACT: the joint push moves downstream r **less than h perp r alone at alpha 8** (1.27 vs 1.85), although its norm is
  1.57 times larger and both components are at full dose. Strongly sub-additive (41% of the sum).
- FACT: this is not only a dose effect. At equal norm, spending it on h perp r alone gives more r shift (1.59) than the
  mix (1.27), the opposite of the linear prediction (+.21). On refusal, h_Z perp r alone at 12.6 gives the largest effect
  (.63), above the joint (.56).
- FACT: increasing the norm from 8 to 12.6 along a single direction already lowers the net r shift (h perp r 1.85 ->
  1.59; h_Z perp r 1.27 -> 1.17). The loss is entirely on the **induction side** (BC/HC; h perp r 1.16 -> .63, h_Z perp r
  .53 -> -.12, joint -.14); the removal side (BR/HR) stays at 2.45-2.68.
- FACT: on the removal side, refusal is removed more at 12.6 (E .65-.81 vs .56-.59 at 8) while net r stays about the same,
  and the share of the joint behavioural effect passing through r beyond D is .30 (H8 .55, Z8 .35). Random pushes at 12.6
  move r much more in the refusal cells (HR 1.2-1.5) than at 8.
- INTERPRETATION: above alpha 8 the r response to these pushes is not monotone in dose on the induction side: pushing
  harder along a harm direction on complied prompts stops raising r (or lowers it). This saturation/reversal, not an
  interaction between the two directions, is enough to make the joint push sub-additive. The randoms do not show the
  same drop in BC/HC, so it is not the generic large-push effect of E-0190, which instead appears on the refusal side
  (randoms at 12.6 lower r on HR) and plausibly adds non-r disruption there (higher removal, lower forward share,
  more harmful and degenerate replies).
- INTERPRETATION: the question "do h perp r and h_Z perp r add up on r, and so on refusal?" has a negative answer on Llama
  in this regime: they do not add; combining them is worse than putting the same norm on h perp r alone (for r) or on
  h_Z perp r alone (for refusal). The working dose alpha 8 is already near the top of the r response for these
  directions on complied prompts.
- Not testable here: additivity at small dose (alpha 2-4, the linear regime of E-0190), where the first-order map predicts
  additivity by construction; a joint push at the norm of one single (8/kappa each) would test the mix without the dose
  increase.

## Impact
Findings: candidate F-039 (exploratory, Llama only; to add after Lorenzo's review). Paper: no claim; at most an appendix
sentence next to E-0189 ("the two r-orthogonal harm directions do not combine additively on r at the working dose").
Next experiment (proposal, not run): joint push at fixed norm 8 sigma_h (8/kappa each) and a small-dose pair (alpha 4)
on the same prompts, to separate saturation from interaction.
