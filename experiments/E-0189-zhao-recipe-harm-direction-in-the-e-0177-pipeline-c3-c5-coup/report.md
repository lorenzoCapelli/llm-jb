# Experiment E-0189 — Zhao-recipe harm direction in the E-0177 pipeline: coupling (C3) and mediation (C4, C5) of h_Z perp r vs h perp r at equal norm, three models

Status: preregistered 2026-12-09; decisions taken (below); freeze section filled before any full-run output. Requested by Lorenzo 2026-12-09
("ok prepara la preregistrazione del confronto con Zhao"), after the novelty discussion: the paper must distinguish
itself from Zhao et al. (2025) not only in readout (E-0182/E-0183) but causally.
Parents: E-0177 (protocol and, by default, sample and orig-arm outputs), E-0184 (arm-swap template: only h changes),
E-0143/E-0182 (Zhao-recipe directions), E-0185 (Llama sweep with h_Z perp r_Z), E-0186 (equal-norm coupling estimand).
Code (planned): scripts/e0189_zhao_arm.py, a wrapper like plan028_nowjb.py: gen/judge/score are the frozen
plan025_wp6 functions with OUT and plan022_sweep.PH0 redirected; only the h vector changes.

## Why
Zhao et al. show that a harmfulness direction (AdvBench vs Alpaca at t_inst) is distinct from the refusal direction
and that steering along it can elicit refusal. Our claim (E-0177, F-035) is narrower and quantitative: the harm signal
orthogonal to r, estimated with the four-cell multi-source design, moves the downstream r projection beyond equal-norm
randoms (C3), its refusal effect is attenuated by an r clamp beyond displacement-matched controls (C4), and the reverse
branch is small (C5). A reviewer can ask: **would Zhao's own harm direction give the same result?** If yes, our
contribution is a better readout only (E-0182: pooled AUROC .73-.76 for h_Z vs .90-.93 for h perp r). If no, the
four-cell design matters causally.

## Known before these rules (FACT)
- E-0177 (test sample): every number of the orig arm (C3 1.41/1.80/2.03 sigma_r; C4 .289/.245/.348; C5 ratio
  .054/.003/.114; E(h@8) per cell). E-0181: direct geometric term <= .024 sigma_r.
- E-0184 (development): an h refit without WildJailbreak keeps C3/C4 (cos with orig h perp r .65-.73).
- E-0182: h_Z pooled AUROC peak .73-.76, last block .52-.62; r_Z .96-.97. E-0185 (Llama, dev, 50 per cell, own sigma,
  h_Z perp **r_Z**, 64 tokens): removal side (- on BR/HR) N .40-.76 at blocks 5-15; induction side (+ on BC/HC) ~0 or
  negative except block 6 (near degeneration). At block 11, sigma_hZ .51 vs sigma_h .49.
- Computed 2026-12-09 for this draft (CPU, saved vectors; scratchpad cos.py), at the injection block l (11/16/16):

| model | cos(h_Z perp r, h perp r) | cos(h_Z, r) | cos(h_Z, h) | cos(r_Z, r) at l | cos(r_Z, r) last block |
|---|---|---|---|---|---|
| Llama | .236 | .278 | .291 | .664 | .895 |
| Gemma | .285 | .243 | .325 | .599 | .899 |
| Qwen  | .333 | .205 | .361 | .775 | .892 |

  The two r-orthogonal harm directions are close to unrelated (cos .24-.33); the two refusal directions agree at the
  readout (.89-.90).

## Design
- **Arm zhao:** h := unit h_Z(k) (E-0143 `directions_zhao22.safetensors`, index 0, U) at every block; the pipeline takes
  h perp r(k) as in E-0177 (our r_FE, E-0144). **sigma_h := E-0144 sigma_h** (equal injected Euclidean norm
  alpha * sigma_h(l), the E-0186 estimand); r, sigma_r unchanged. Only h changes.
- **Arm orig:** E-0144 vectors. Default: the E-0177 outputs themselves (same code, same prompts), not regenerated;
  base is regenerated in the zhao arm and its refusal labels are compared with E-0177 base (agreement reported; rule
  below).
- Everything else exactly E-0177: block 11/16/16; push s * 8 * sigma_h(l) * u on prompt tokens, prefill only, s = +1
  BC/HC, -1 BR/HR; greedy, 512 new tokens; WildGuard response refusal; 11 conditions (base; h@8 push, + r clamp,
  + D1..D3; r@alpha_r 2/3/2 push, + h clamp, + D1..D3; in the zhao arm "h clamp" and the D vectors are defined from
  h_Z perp r); prefill r readout at the last block input, last prompt token, under base, h@8 and the 3 E-0177 random
  directions (identical vectors and norms in both arms); bootstrap stratified by cell, 2000 draws, seed 2027.
- **Sample (default, see Open decisions):** the E-0177 test sample, 400 prompts per model (100 per cell), copied from
  plan025/wp6/<model>/full/prompts.parquet (sha256 asserted).
- Outputs: /mounts/work/lorenzo/llm-jb/plan029/zhao/<arm>/<model>/{smoke,full}/.

## Preregistered rules

**Estimand (primary).** Equal-norm coupling ratio at h's selected block:
net(X) = aligned r shift at the last block under X@8 minus the direct geometric term of X's injected vector on
r(last) (E-0181 definition), in sigma_r(last) units. kappa_Z = net(h_Z@8) / net(h@8); Delta_Z = net(h_Z@8) - .5 net(h@8),
paired bootstrap over the same prompts.

**Z1 — primary, per model:**
- NOT_READABLE if the lower bound of net(h@8) - max_j net(rnd_j@8) <= 0.
- **Z_BELOW_HALF_H** if the upper bound of Delta_Z < 0.
- **Z_ABOVE_HALF_H** if the lower bound of Delta_Z > 0.
- INCONCLUSIVE otherwise.
Claim family: the paper sentence requires Z_BELOW_HALF_H on **all three** models (conjunction; no Holm). Each model
is reported separately whatever the outcome.

**Z2 — secondary, per model: does the Zhao arm show the E-0177 structure?** The E-0177 scorer applied unchanged to the
zhao arm: C3_Z (h_Z@8 shift minus max random > 0), C4_Z (med_fw > 0), C5_Z (reverse/forward < .25), each by its
one-sided bootstrap p < .05 (no Holm; descriptive verdict PASS / FAIL). Reported next to E-0177 orig.

**Descriptive only:** E(h_Z@8) and E(h@8) overall and **by sign** (induction BC/HC vs removal BR/HR: does E-0185's
asymmetry hold with h_Z perp r on three models at 512 tokens?); forward share F; per-cell net shifts; direct terms;
realised displacements; degeneration; C2 of h_Z perp r(l) on the E-0177 C2 table (complied / refused strata, same
rows as E-0177, CPU, read from the saved c2_proj inputs if the activations are stored, else recomputed).

**Reproducibility check:** zhao-arm base refusal vs E-0177 base refusal, same prompts: agreement >= .97 required;
otherwise the orig arm is regenerated with the same code before scoring (no other change).

**Paper wording by outcome.**
- Z_BELOW_HALF_H on all three: "At the same block and injected norm, the r-orthogonal component of the Zhao et al.
  harmfulness direction produced less than half the downstream r shift of our h perp r (kappa ..), so the coupling to
  refusal is a property of the multi-source harm estimate, not of any harm-correlated direction." Plus Z2 as reported.
- Z_ABOVE_HALF_H on any model: Zhao's direction couples to r comparably on that model; our contribution there is the
  readout and the quantification of mediation, not a different causal direction. Reported as such.
- Mixed / INCONCLUSIVE / NOT_READABLE: per-model estimates, intervals and the failed gate.
P-008..P-011 keep their E-0177 scope under every outcome.

**Data completeness:** scoring asserts 400 prompts with every condition present in both arms.

## Decisions (2026-12-09)
1. **Sample: E-0177 test sample** (DECISION Lorenzo: "ok campione di test procedi"). Orig arm = E-0177 outputs, not
   regenerated. Second use of the test prompts (as E-0179); orig numbers known.
2. Arm naive: **not run** (default; can be added later as a separate experiment).
3. Dose: **equal injected Euclidean norm** (E-0144 sigma_h), default.
4. kappa threshold **.5**, default (as E-0186).
Lorenzo answered only decision 1 explicitly; 2-4 are the defaults proposed in the draft, applied by Claude.

## Implementation details fixed before data
- Zhao vectors: `directions_zhao22.safetensors` U[0, :NL] (index k = input of block k, the same acts_b arrays as E-0144;
  E-0185 convention). Code check: cos(h_Z perp r, h perp r) at l reproduces the table above.
- Z1 bootstrap: its own draws (seed 2189, stratified by cell, 2000), paired over prompt_id across arms. The E-0177
  scorer (Z2) keeps its seed 2027.
- Sanity: the three random-direction readouts are the same vectors in both arms; their mean absolute difference at the
  last block is reported (expected ~0, numerical noise only).
- Z2 verdicts: from the E-0177 scorer output for the zhao arm (one-sided p < .05 per contrast, no Holm); C2 of h_Z perp r
  is computed by the frozen phase_c2 on the E-0177 C2 rows (GPU).

## Limits (known now)
- **Site selected for h**: block 11/16/16 was chosen for h perp r; h_Z perp r may act best elsewhere (E-0185 Llama:
  removal side peaks at blocks 10-13, so block 11 is not unfavourable on Llama). A crossed-site design is a new
  experiment.
- The push uses h_Z perp **r** (our r), not h_Z perp r_Z (E-0185): the comparison isolates the harm direction with the
  refusal axis held fixed. cos(r_Z, r) is .60-.78 at the injection block, so this is not exactly Zhao's own pair.
- Zhao's h_Z is estimated from ~160 AdvBench refused vs ~196 Alpaca complied prompts: a weaker estimate is part of the
  recipe being compared, not a flaw of this test, but a reviewer may call it unfair; arm naive (decision 2) addresses
  this.
- Shared-output objection (Codex round 35) applies unchanged: a lower kappa_Z shows a weaker input to r, not a
  different route.
- WildGuard only (WP-B audit pending); one seed; additive high-norm pushes; prefill readout at the last prompt token.

## Freeze (2026-12-09 ~11:15, before any full-run output)
- sha256: scripts/e0189_zhao_arm.py 2aa72c4018da889abb051de92a24f3c5cb5f73e09351a53377e7b152922503d0; scripts/plan025_wp6.py 353cba2809482697591017d25e3ed0c9bdbf046cc056bb1f5a00ae7c322c6bf8 (E-0177, unchanged; E-0184 freeze 353cba28...);
  launcher /mounts/work/lorenzo/llm-jb/plan029/run_e0189.sh 91b5f75d72703bf3cbbc928123666bce247fd4a8705866daa0061b6b1af53d75; scripts/plan_model.py 69138f8ad556fa0238413722a9c4efa39dd869d44879f387f689ee8c95008b8d (e0189_zhao_arm.py added to PORTED).
- Zhao-arm vectors (plan029/zhao/phase0/<model>/vectors.safetensors): Llama 568306a6..., Gemma 868c6140..., Qwen 1f342926...;
  source directions_zhao22 Llama 5f590f0e..., Gemma c901fc62..., Qwen 31ac0e1a.... cos(h_Z perp r, h perp r) at l reproduces
  the table (.236/.285/.333).
- Smoke (E-0177 smoke prompts = development prompts, 2 per cell, 64 tokens; GPUs 0-2): sample, c2, gen, judge, score ran on
  all three; z1 ran on Gemma only (E-0177 smoke left no judged.parquet for Llama/Qwen; the full E-0177 outputs exist).
  Checks on Gemma smoke: meta vectors hash = zhao hash on all three; base texts identical across arms (1.00), every h
  condition differs (0.00 identical), r@3 push identical, r@3 + clamp differs (clamp on h_Z perp r): as designed.
  Disclosure: the Gemma smoke Z1 output was seen (8 development prompts, 64 tokens; kappa .78); not evidence, no rule changed.
- Not done: Codex review of this preregistration (E-0186 had one).
- Full run: tmux `e0189`, run_e0189.sh full 0 1 2 (Llama GPU 0, Gemma 1, Qwen 2); logs plan029/logs/full_*.

## Results (2026-12-09; full run finished 12:33; rules applied unchanged)
400 E-0177 test prompts per model, both arms paired; 0 WildGuard parse errors; degeneration under h_Z@8 <= .005; base
refusal agreement with E-0177 1.00 on all three; random-direction readouts identical across arms (difference 0.0).
Copied: z1_<model>.json (Z1), metrics_zhao_<model>.json (E-0177 scorer on the zhao arm).

**Z1 (primary): conjunction NOT met.** Llama Z_ABOVE_HALF_H, Gemma Z_ABOVE_HALF_H, Qwen Z_BELOW_HALF_H.

| | Llama (11) | Gemma (16) | Qwen (16) |
|---|---|---|---|
| net r shift, last block: h perp r / h_Z perp r (sigma_r) | 1.85 / 1.27 | 1.77 / 1.37 | 2.60 / 1.15 |
| **kappa_Z** | **.69 [.65, .72]** | **.78 [.73, .83]** | **.44 [.42, .46]** |
| Delta_Z = net(h_Z) - .5 net(h) | .35 [.28, .41] | .49 [.40, .59] | -.15 [-.21, -.09] |
| verdict | Z_ABOVE_HALF_H | Z_ABOVE_HALF_H | Z_BELOW_HALF_H |
| gate: h minus max random | 1.42 [1.34, 1.50] | 1.81 [1.68, 1.93] | 1.99 [1.88, 2.10] |

**Z2 (secondary, E-0177 scorer on the zhao arm; E-0177 orig in brackets).**

| | Llama | Gemma | Qwen |
|---|---|---|---|
| C2 AUROC h_Z perp r, complied / refused | .52 / .66 (orig .85 / .85) | .55 / .68 (.87 / .85) | .54 / .60 (.84 / .89) |
| C3 r shift beyond max random | .84 [.75, .92] PASS (1.41) | 1.40 [1.28, 1.52] PASS (1.80) | .60 [.53, .67] PASS (2.03) |
| C4 attenuation beyond D | .138 [.098, .177] PASS (.289) | .282 [.240, .323] PASS (.245) | .131 [.101, .163] PASS (.348) |
| C5 reverse / forward | .07 [.00, .16] PASS (.054) | .06 [-.01, .14] PASS (.003) | -.04 [-.15, .05] PASS (.114) |
| forward share F through r | .35 [.27, .44] (.55) | .51 [.44, .58] (.50) | .45 [.36, .56] (.75) |
| E(h@8) behavioural effect | .39 (.53) | .56 (.50) | .29 (.47) |
| E induction BC+HC / removal BR+HR | .23 / .56 (.47 / .59) | .75 / .37 (.60 / .40) | .17 / .42 (.43 / .50) |

C2 fails on all three for h_Z perp r (threshold .70 in both strata).

## Interpretation (Claude; to review)
- FACT: the r-orthogonal part of Zhao's harmfulness direction, which reads harm at fixed refusal near chance (.52-.68),
  reproduces the qualitative E-0177 pattern on all three models: it moves downstream r beyond equal-norm randoms, its
  refusal effect is attenuated by the r clamp beyond displacement-matched controls, and the reverse branch is small.
- FACT: it does so more weakly on Llama and Qwen (kappa .69 / .44; C4 about half; forward share .35 / .45 vs .55 / .75)
  and about as strongly on Gemma (kappa .78; C4 .28 vs .25; forward share .51 vs .50; larger behavioural effect).
- FACT: the E-0185 sign asymmetry (h_Z removes refusal but barely induces it) recurs on Llama and Qwen with h_Z perp r,
  not on Gemma (induction .75 > ours .60).
- Preregistered consequence: the sentence "coupling to r is a property of the multi-source harm estimate" is NOT
  licensed. The paper may say: a harm direction from an independent recipe (Zhao) reproduces C3-C5 on all three models,
  with weaker coupling on two of three, and near-chance harm readout at fixed refusal.
- INTERPRETATION (untested): the E-0177 pattern is not specific to our estimate of harm; it is a property of directions
  that are orthogonal to r but correlated with refusal-relevant input. Because h_Z (AdvBench refused vs Alpaca complied)
  mixes harm and refusal, and cos(r_Z, r) is only .60-.78 at the injection block, h_Z perp r may carry a refusal
  component not aligned with our r. Test: h_Z perp {r, r_Z} (same pipeline). The ordering CoCoNot (.07-.24) < Zhao
  (.44-.78) < h perp r (1) is descriptive and comes from different experiments (E-0186 development, block-matched; E-0189 test).
- What this weakens: "harm information drives r" (already narrowed after Codex round 37). The main E-0177 claims are not
  weakened: P-008..P-011 keep their scope; E-0189 adds a robustness statement to an independent direction estimate.

## Impact
Findings: candidate F-038 (to add after Lorenzo's review). Paper: C3 specificity paragraph must state the Zhao result
next to CoCoNot; no claim of harm-estimate specificity. Next experiment (proposal): h_Z perp {r, r_Z}.
