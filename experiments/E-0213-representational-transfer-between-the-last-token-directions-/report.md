# Experiment E-0213 — Representational transfer between the last-token directions, both ways: push hL read r, push r read hL, three models

Status: complete (2026-12-17, full run 07:38-07:41, GPUs 0/1/2). Rules written before the full run; an 8-prompt smoke
(Qwen) tested the pipeline (verdicts not used). Rules applied unchanged.
Date: 2026-12-17
Requested by: Lorenzo ("le tre cose possono andare in parallelo"), after agreeing that B1'/B2' (E-0211) measure
mediation and that the transfer between the two directions was not measured with the last-token vectors.
Parent experiments: E-0211 (directions, dose, sign, hooks, prompts), E-0179 / E-0181 (shift construction). Plan: PLAN-037.
Dataset(s): the 400 E-0154 EST prompts per model, as E-0210/E-0211 (sha256 prefix Llama 61d9e4a0c95e, Gemma 7dd996708fff,
Qwen 7696e447ea8b). Development only; the E-0171 reserve is not read.
Code: scripts/e0213_hlast_transfer.py. Outputs: /mounts/work/lorenzo/llm-jb/e0213/<model>/{smoke,full}/.

## Why this experiment exists

E-0211 shows that the behavioural effect of hL passes through r (B1') and that the effect of r does not pass through hL
(B2'). B2' does not say whether pushing r moves the hL reading: r could move hL without that movement mattering for
refusal. Together with B1'/B2', the transfer both ways answers "who moves whom", with the last-token directions. With
the old vectors this was C3 of E-0177 (forward) and E-0179 (reverse: r push slightly lowers h perp r).

## Design

- Prompts, block l (Llama 11, Gemma 16, Qwen 16), sign s (+1 BC/HC, -1 BR/HR), push span (every real prompt token,
  prefill only), hooks (plan022_mednec2.Hooks2): as E-0211. No generation, no judge.
- Directions: hL_k = unit(h_last perp r_last) at block k, r_k = r_FE = r_last (E-0211 directions(), all its checks).
- Conditions (prefill forward passes): base; push of hL, r and three random unit vectors (plan022_propgrid seeds) at
  norm nh = 8 sigma_hL(l) and at norm nr = 8 sigma_r(l) (11 passes). Own dose: hL@nh, r@nr (as E-0211); equal-norm
  comparison: both at nh and both at nr. Norms (prep): Llama 4.31 / 4.22, Gemma 111.0 / 115.5, Qwen 24.9 / 40.6.
- Readout: projection on r_m and hL_m at the input of every block m, last prompt token.
- Shift (per prompt, block m > l): aligned(src -> tgt) = [s * (proj_tgt(m) - base proj_tgt(m)) - norm * <v_src(l), u_tgt(m)>]
  / SD_tgt(m), SD = pooled within-cell SD of the base projection (E-0179/E-0181 construction; direct geometric term
  removed; prep: |<v(l), u_tgt(m)>| <= .07 for the cross pairs).
- excess = mean aligned(src) - mean over the 3 randoms of aligned(rnd) at the same norm; rnd_band = largest |random -
  mean random|; both averaged over m > l (primary) and at the last block. Bootstrap 2000 draws, stratified by cell,
  seed 2213. Also reported: net vs the largest random (E-0177/E-0179 construction), self-persistence of each push,
  per-cell curves, means by source.

## Rules (fixed before the full run; per model, no pooling, no multiplicity correction)

- T1 forward (hL@nh -> r, mean over m > l): PRESENT if the lower bound of excess > 0 and the point estimate > rnd_band;
  else NOT_DETECTED.
- T2 reverse (r@nr -> hL, mean over m > l): POSITIVE if lower bound > 0 and point > rnd_band; NEGATIVE if upper bound < 0
  and -point > rnd_band; NEGLIGIBLE if the 95% interval lies within [-0.25, +0.25] SD; else UNRESOLVED.
  (0.25 SD fixed now; the E-0179 reverse values with the old vector were -.17 to -1.21 SD.)
- T3 asymmetry at equal norm: diff = excess(hL -> r) - |excess(r -> hL)|, at nh and at nr; ASYMMETRIC if the lower bound
  of diff > 0 at both norms; REVERSED if the upper bound < 0 at both; else MIXED.

Reading planned in advance: T1 PRESENT + T2 NEGLIGIBLE + T3 ASYMMETRIC is the representational counterpart of B1'/B2'
(h moves r, r does not move h). T2 NEGATIVE (as E-0179) means r lowers the harm reading: the claim must then be "r does
not raise h", not "r does not affect h". Units differ (SD of r vs SD of hL): T3 compares standardized shifts.

## Limits (known now)

Development rows; one block and one dose pair per model; readout is a projection on the same directions that are pushed
(hL_m reads refusal near chance in deep last-token blocks but residual refusal in the WGM benign stratum, exploratory,
see E-0214); last prompt token only; transfer is not behaviour (E-0211 covers behaviour).

## Execution (plan)

prep (CPU, done: checks of E-0211 pass on all models) -> smoke (Qwen, 2 prompts per cell, done) -> gen on GPU 0/1/2 (one
model each) -> score (CPU) -> report, manifest, registry.

## Results

FACT (400 prompts per model; SD units of the target projection; direct geometric term removed; mean over m > l; 95%
bootstrap intervals; artifacts A-1072..A-1080).

| Model (l) | forward hL@nh -> r: excess | reverse r@nr -> hL: excess (band) | rev / fwd | T1 | T2 | T3 diff at nh / nr |
|---|---|---|---|---|---|---|
| Llama (11) | +1.09 [1.04, 1.15] | +.53 [.48, .59] (.05) | .49 | PRESENT | POSITIVE | +.56 [.51, .62] / +.56 [.50, .61] ASYMMETRIC |
| Gemma (16) | +1.07 [1.00, 1.15] | +.46 [.40, .53] (.04) | .43 | PRESENT | POSITIVE | +.61 [.54, .68] / +.64 [.57, .71] ASYMMETRIC |
| Qwen (16) | +1.03 [.99, 1.08] | +.17 [.13, .21] (.14) | .16 | PRESENT | POSITIVE | +1.01 [.95, 1.06] / +1.15 [1.10, 1.20] ASYMMETRIC |

- Last block: forward +1.61 / +1.59 / +1.02, reverse +.84 / +.64 / +.25. Both grow with depth after l.
- Equal norm: on Qwen (nr = 1.6 nh) the reverse at nh is +.02 [-.02, .07]; forward at nr +1.32.
- Reverse by cell (own dose, mean over m > l): Llama BC 1.19, HC .52, HR .36, BR -.22; Gemma BC .93, HR .48, HC .29,
  BR -.08; Qwen HR .77, BR .26, BC .14, HC -.47. On Llama/Gemma the reverse is carried by benign complied prompts in every
  source (WJB BC 1.11 / .86); on Qwen by refused prompts. WJB rows only: reverse .19 / .20 / -.22, forward .94 / .80 / 1.20.
- Self-persistence of the pushes: hL 1.28 / .44 / 1.09, r 2.75 / 2.53 / 2.73.
- Contrast with E-0179 (old hybrid h perp r, test reserve): there the r push lowered h perp r (-.30 / -.41 / -1.21 at
  alpha 8); with the last-token hL it raises it.

## Checks

- [x] no obvious data leakage: development prompts only, nothing chosen on outcomes; E-0171 reserve not read
- [x] protocol comparable to baseline: E-0211 directions() checks pass (hashes, r_last = r_FE, hL perp r, E-0210 vector)
- [x] artifacts exist (A-1072..A-1080)
- [ ] metrics reproduced from saved outputs (score is a CPU replay of the saved projections; not rerun independently)
- [x] seed/variance policy respected (prefill deterministic; bootstrap seed 2213)
- [x] failure modes inspected (by cell, by source, by block)

## Interpretation

INTERPRETATION. With the last-token directions the transfer is asymmetric but not one-way: pushing hL moves r by about
1 SD on every model, and pushing r moves hL by about half of that on Llama and Gemma and a sixth on Qwen. Together with
B2' (E-0211: resetting hL removes none of the r push's behavioural effect), the reverse movement is representational and
not used for refusal. The asymmetric part is therefore the use, not only the movement.
Readout caveat (E-0214): at these blocks r ranks harm among refused prompts at .64-.91, more than u ranks refusal, so
neither projection is a pure readout; standardized transfers are not a clean "pure harm -> pure refusal" measure.
HYPOTHESIS: on Llama/Gemma the reverse on benign complied prompts reflects features shared by "about to refuse" and
"looks harmful" states (u reads refusal among benign prompts at .57-.73 in WGM).

## Conclusion

T1 PRESENT x3, T2 POSITIVE x3 (not NEGLIGIBLE), T3 ASYMMETRIC x3. The claim "r does not move h" is not supported with
these directions; "h moves r more than r moves h, and only h's movement is used for refusal" is supported on development rows.

## Impact

F-042 qualification: add the representational reverse (POSITIVE, .16-.49 of forward). Paper wording for this line:
asymmetric transfer, one-way use. Next: include T1-T3 in the frozen reserve confirmation design.
