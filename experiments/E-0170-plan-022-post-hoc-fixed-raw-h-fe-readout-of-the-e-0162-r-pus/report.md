# Experiment E-0170 — PLAN-022 post hoc fixed raw h_FE readout of the E-0162 r push, three models

Status: rules written 2026-12-04 10:31 before computing; sha256 at that time: report c0637f20..., script 3d570329... (not committed: Lorenzo did not ask for a commit)
Requested by Lorenzo 2026-12-04 ("allora falla"), after the discussion of why "h -> r and not vice versa" was dropped.
Parent experiment: E-0162 (no new GPU run; reanalysis of its saved proj.npy).
Plan: PLAN-024 (Codex round 27 "fixed independent harm readout" check; zero-GPU go/no-go for the signed-coupling hypothesis).
Code: scripts/plan022_propgrid_rawh.py. Inputs: plan022/propgrid/<model>/full/{proj.npy, prompts.parquet, meta.json}
(artifacts A-0846..A-0860), plan022/phase0/<model>/vectors.safetensors.

## Why
E-0162 found B < 0: pushing r lowers the readout on hp(m) = unit(h_FE(m) - c_m r(m)), c_m = <unit h_FE(m), r(m)> (~.2).
Because hp is defined by subtracting r, its readout is, exactly,
  <x, h(m)> = c_m <x, r(m)> + s_m <x, hp(m)>,  s_m = sqrt(1 - c_m^2),  h(m) = unit h_FE(m).
So a push that raises r downstream lowers the hp readout by c_m/s_m * dr even when the raw harm readout does not move.
B < 0 on hp can therefore be basis arithmetic. The raw readout on h(m) has no subtraction of r and separates the cases:
- raw h falls under the r push (beyond randoms): r lowers the harm representation (signed coupling is real);
- raw h does not fall: the E-0162 negative B is (at least mostly) produced by the hp readout.

## Design (all fixed before computing)
- Same conditions, prompts, alignment sign, SD standardisation, direct (geometric) component subtraction, random
  directions and bootstrap (1000 draws stratified by cell, seed 22) as the E-0162 score phase. Only the readout changes:
  raw_h(m) = c_m * proj_r(m) + s_m * proj_hp(m), reconstructed exactly from proj.npy.
- B_h(l, m): src r push, read raw h; direct component alpha * sigma_r(l) * <r(l), h(m)> / SD removed.
- Sanity: the same code reading hp must reproduce E-0162 grid.csv N for src r read hp (|diff| < 1e-4).
- Two random conventions (as in E-0162 post hoc): N_max = dir - max(randoms) (conservative for a positive effect),
  N_min = dir - min(randoms) (conservative for a negative effect).
- Primary: alpha 8, last token, admitted pairs (l, m), m > l, as E-0162.

## Rule (per model)
- A pair is NEG if the bootstrap CI upper bound of N_min(B_h) < 0 (raw h falls below every random).
- A pair is POS if the CI lower bound of N_max(B_h) > 0.
- REAL_NEGATIVE: NEG pairs > 50%. ARTEFACT: NEG pairs < 20% AND NEG pairs on raw h < half the NEG pairs on hp under the
  same convention. Otherwise MIXED. Reported per model, no pooling.
- Descriptive: mean over pairs of the decomposition of the dir shift (direct component removed, not net of randoms):
  d raw_h = c * d r + s * d hp, in raw projection units, to show which term dominates; alpha 16 and t_inst secondary.

## Limits
Post hoc reanalysis of a preregistered run; the raw h_FE readout is itself one choice (it contains the r component by
construction, c ~ .2), so neither readout is "the" harm representation: the check tests only whether the E-0162 sign
survives removing the subtraction. Validation prompts (S1), representation-level only, no behaviour.

## Execution
2026-12-04, CPU, ~/.conda/envs/llm-jb. One code fix after the first launch, before any number was produced: unit h_FE at
block 0 is a zero vector (block 0 is never read), the span assertion now skips it. Rules unchanged.
Sanity: reading hp with this code reproduces E-0162 grid.csv (max |diff| 1.1e-7 / 1.9e-7 / 1.4e-7, Qwen / Llama / Gemma).
Outputs: runs/<model>/{grid_rawh.csv, metrics.json}; summary metrics.json. c_m on admitted blocks: Llama .06-.28,
Gemma .13-.29, Qwen .10-.39.

## Results (FACT)

### Primary (alpha 8, last token, preregistered-before-computing rule)
| model | pairs | NEG raw h (below every random) | POS raw h (above every random) | NEG hp, same convention | verdict | median N_max raw h | median N_max hp |
|---|---|---|---|---|---|---|---|
| Llama | 210 | 4 | 147 | 76 | **ARTEFACT** | +.16 | -.43 |
| Gemma | 378 | 10 | 332 | 305 | **ARTEFACT** | +.37 | -.54 |
| Qwen | 91 | 3 | 83 | 45 | **ARTEFACT** | +1.05 | -.45 |

### Decomposition of the dir shift (mean over admitted pairs, raw projection units, direct component removed)
d raw_h = c * d r + s * d hp:
| model | d raw h | c * d r | s * d hp | raw h / (c * d r) |
|---|---|---|---|---|
| Llama | +.48 | +.68 | -.20 | .71 |
| Gemma | +19.3 | +30.2 | -11.0 | .64 |
| Qwen | +25.5 | +26.9 | -1.4 | .95 |

### Secondary
alpha 16 last: ARTEFACT on all three (NEG raw h 31/210, 52/378, 12/91). t_inst alpha 8: ARTEFACT Llama/Qwen, MIXED Gemma
(39/378 NEG, but hp itself is not negative there: 24/378). alpha 16 t_inst: ARTEFACT Llama/Qwen, MIXED Gemma (91/378).

## Interpretation
INTERPRETATION: Read on the raw h_FE direction, the r push RAISES the harm readout beyond every random in most pairs and
lowers it in <= 5% (primary). The E-0162 negative B does not survive the change of readout: "r lowers the harm
representation" is not supported. What the two readouts jointly say: the r push moves the state mainly along r, and
the raw harm readout rises by about its shared r component (c * d r): almost fully on Qwen (.95), partly on Llama (.71)
and Gemma (.64). The remainder is a small fall of the r-orthogonal part (hp), clear only on Gemma (-11 vs +30 raw units).
Caveat (important for wording): the two readouts are linear combinations of the same two numbers, so this check does
not remove an artefact in a strict sense; it shows that the sign of the reverse effect depends on which harm readout is
called "harm". A claim that r suppresses harm information is therefore not defensible; a claim that r leaves the
r-orthogonal harm component unchanged is not defensible on Gemma either.

## Conclusion
ARTEFACT on all three by the rule (primary and alpha 16). The signed-coupling hypothesis of Codex round 27 ("r pushes h
perp r down") loses its main support: the negative sign is a property of the hp readout. Suggested wording: "pushing r
moves harm readouts essentially through the component they share with r; we find no reverse effect that lowers the raw
harm direction", with the Gemma hp residual reported.

## Counterevidence / anomalies
- Gemma: s * d hp = -11 raw units (about a third of the shared component); hp falls beyond randoms in 305/378 pairs (E-0162).
- Gemma t_inst MIXED (NEG raw h 39/378 at alpha 8, 91/378 at alpha 16).

## Impact
E-0162 interpretation section should cite this reanalysis; PLAN-024: the main-conference "signed coupling" line is not
supported by the fixed-readout check (kill criterion of Codex round 27, first item, met for Llama/Qwen, mostly for Gemma).
Candidate addition to F-034 with E-0162 (Lorenzo decides).

## Correction (2026-12-04, Claude, after discussion with Lorenzo) — the interpretation above is inverted
The verdict ARTEFACT stands as the output of the preregistered rule, but the rule compared the wrong readout, and the
"Why", "Interpretation", "Conclusion" and "Impact" sections above are WITHDRAWN.
- hp(m) = unit(h(m) - c_m r(m)) is orthogonal to r(m) (checked in the script: h(m) = c_m r(m) + s_m hp(m)). A shift of the
  state along r therefore leaves the hp readout unchanged BY CONSTRUCTION. hp is exactly "the part of the harm direction
  that does not belong to r", which is the quantity of interest.
- The correct null for "the r push moves only r" is: hp unchanged, raw h up by c_m * d r. The "Why" section took instead
  "raw h unchanged" as the null, which is not neutral: raw h contains c_m r and rises whenever r rises.
- Observed: raw h rises LESS than c_m * d r (.71 / .64 / .95 of it) because hp falls. E-0170 decomposes the same
  direct-subtracted shifts and shows why raw h can rise while h perp r falls; it does not refute the E-0162 negative B,
  and the raw h readout is the one that contains r. (The decomposition holds in raw units before the max/min-random
  comparison, which is nonlinear across readouts; Codex round 28.)
- Size (E-0162, alpha 8, last token): median B -.43 / -.54 / -.45 SD (Llama / Gemma / Qwen); B below all three randoms in
  76/210, 305/378, 45/91 pairs; CONTRARY pairs (B lower bound > 0 and B >= A) 12/210, 16/378, 1/91. Llama mean -.18 SD is
  within the range of the random means.
- Corrected conclusion (INTERPRETATION, wording revised after Codex round 28): in the primary last-token grid, steering
  along h perp r typically increased downstream r; the reverse response had a negative median on all three models, with
  decreases beyond all controls most frequent on Gemma and mixed on Llama and Qwen. In the 512-token behavioural test at one
  prefill start block per model (E-0168), clamping r attenuated the h perp r effect by 56-66%, while clamping h perp r
  changed the r effect by about 0%: partial mediation through r and little reverse behavioural mediation under the tested
  interventions (from early blocks, reverse mediation 5-7%, E-0169 H2 PARTIAL).
  The Codex round-27 signed-coupling observation is therefore NOT refuted by this check.
