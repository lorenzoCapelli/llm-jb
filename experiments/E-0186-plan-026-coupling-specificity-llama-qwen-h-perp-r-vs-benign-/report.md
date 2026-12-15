# Experiment E-0186 — PLAN-026: coupling specificity of h perp r vs the benign non-compliance comparator c perp r on Llama and Qwen (E-0175 protocol, same block and norm)

Status: preregistered 2026-12-08, before any data of this experiment. Requested by Lorenzo 2026-12-08 ("si proviamo a
fare la stessa cosa per LLama e qwen"), after the E-0176 phase-3 discussion.
Plan: [PLAN-026](../../research/plans/active/PLAN-026-specificity-and-reverse-behaviour.md) experiment B.
Parents: E-0174 (c on all three models, B0 PASS), E-0175 (Gemma pilot, same code), E-0176 (Gemma, c at its own block).
Code: scripts/plan026_specbehav.py (E-0175, **unchanged**, sha256 2fc69c9e...), scripts/e0186_gen.py (gen wrapper, see
Freeze), scripts/e0186_coupling.py (new, CPU scorer of the primary contrast). Outputs: /mounts/work/lorenzo/llm-jb/plan026/specbehav/<model>/full/.
**Development only (E-0154 EST validation prompts); the test split and the E-0171 reserve are never read.**

## Why
On Gemma, the r clamp attenuates the refusal effect of c perp r by about .4-.5 beyond D at moderate dose, against about
.6 for h perp r (E-0176 phase 3, descriptive): r looks like a shared refusal funnel, so mediation share is not where
h perp r is special. What looked special is the **coupling**: at the same block and norm, h perp r moves the downstream
r projection far more than c perp r (Gemma E-0175: 2.15 vs .15 sigma_r). Question: does this coupling specificity hold
on Llama and Qwen? It upgrades the C3 comparison from random directions to a semantically meaningful, refusal-related,
r-orthogonal direction.

## Design
- E-0175 setup unchanged, per model: Llama-3-8B-Instruct (start block 11), Qwen2.5-7B-Instruct no system prompt
  (block 16); 400 E-0154 EST validation prompts (100 per cell), prefill-only interventions, greedy, 512 new tokens,
  WildGuard response refusal, degeneration flag.
- Directions at block l (unit): h = h perp r (E-0144); c = c perp r, cc = c perp {r, h perp r} (E-0174
  comparator.safetensors). Push s * alpha * sigma_h(l) * u on prompt tokens, the same norm scale for every direction.
- Conditions (52): base; h@8: push, + r clamp, + D1..D3; c and cc at alpha 4, 8, 12, 16: push, + r clamp, + D1..D3;
  rnd1..3 at alpha 8 and 16: push only.
- r readout: projection on r at the input of the last block, last prompt token, push-only prefill, aligned
  (s = +1 BC/HC, -1 BR/HR), units of sigma_r(last). rsh(X) = mean aligned readout change vs base.
- Bootstrap over prompts stratified by cell, 2000 draws, seed 2026, 95% percentile intervals.

## Preregistered rules (revised 2026-12-08 after Codex round 35, before any full-run data)
Review: [codex_round35.md](../../reports/review-notes/codex-e0186-2026-12-08/codex_round35.md), verdict PROCEED WITH EDITS.
The first version (kappa raw, lambda with adaptive dose) is superseded; no full-run data existed when it was revised.

**Estimand.** The signed downstream r-projection shift produced by a fixed intervention: push at **h's selected block**
(Llama 11, Qwen 16), **equal injected Euclidean norm** alpha * sigma_h(l), prefill readout at the input of the last block,
last prompt token, aligned, in sigma_r(last) units, **net of the direct geometric term** (projection of the injected vector
itself on r(last), bf16 as applied, as E-0181). This is a projection contrast at a fixed setting, not a test of
harm-specific recruitment or of the shared-output objection (see Limits).

**Primary, per model:** Delta = net(c@8) - .5 * net(h@8), paired bootstrap; kappa = net(c@8) / net(h@8) reported as the
effect size.
- **NOT_READABLE** if the lower bound of net(h@8) <= 0 or of net(h@8) - max_j net(rnd_j@8) <= 0.
- **C_BELOW_HALF_H** if the upper bound of Delta < 0.
- **C_ABOVE_HALF_H** if the lower bound of Delta > 0.
- **INCONCLUSIVE** otherwise.
**Claim family:** the paper sentence below requires C_BELOW_HALF_H on **both** Llama and Qwen (conjunction; no Holm).
Each model is reported separately whatever the outcome. Gemma (E-0175) is descriptive only.

**Secondary (E-0175 rules 1-5, from the frozen plan026_specbehav.py --phase score)** are reported unchanged, with one
interpretation restriction fixed now: a SPECIFIC_TO_HARM verdict reached only through the second branch of rule 4 (c's r
shift not above randoms) is reported as "not interpretable as specificity" (absence of significance); only the rho branch
(upper bound of rho < .5) is interpreted.

**Descriptive only (no verdict):** raw shifts and kappa_raw; direct terms; kappa for cc@8 and c@16 vs h@8; lambda at every
fixed alpha (net shift per unit of aligned behavioural effect, c over h@8); behavioural overlap of each c/cc dose with
h@8 (upper bound of E(c) >= lower bound of E(h@8)); c net shift beyond randoms; net shift and E by cell. A per-effect
coupling statement is **not** licensed by this experiment: doses were not chosen on separate calibration prompts, and on
Gemma no c dose overlapped h@8 behaviourally.

**Paper wording by outcome.**
- C_BELOW_HALF_H on both: "At h's selected block and equal injected norm, the fitted CoCoNot non-compliance direction
  produced less than half the net downstream r shift of h perp r on development prompts (Llama kappa .., Qwen ..)."
- C_ABOVE_HALF_H on either: c moves r by more than half of h at that setting; with clamp attenuation of c beyond D
  (secondary), report evidence that the manipulated r projection contributes to both behavioural effects (shared funnel).
- Mixed / INCONCLUSIVE / NOT_READABLE: per-model estimates, intervals and the failed gate.
P-009..P-011 keep their E-0177 scope under every outcome.

**Data completeness:** scoring asserts 400 prompts with every condition present.

## Known before these rules
- Gemma (E-0175, block 16): every number. With the revised scorer on E-0175 outputs (post hoc, reference only):
  net kappa .069 [.039, .096], Delta -.92 [-.99, -.86] (C_BELOW_HALF_H); direct term of h@8 +.008 sigma_r; lambda at
  fixed alpha c@8 .30 [.18, .44], c@16 .56 [.41, .77]; no c dose overlaps h@8 behaviourally. Smoke outputs of Llama and
  Qwen (64 tokens, 8 prompts) were scored to test the code; their values are not evidence.
- Gemma E-0176 phase 3 (block 19), all numbers; there rsh/E of c perp r (3.9-5.2 at alpha 8-16) is not below h's
  (4.3), i.e. per unit of behavioural effect c is as coupled to r as h at c's own block.
- E-0174 Llama/Qwen: B0 PASS; cos(c perp r, h perp r) .36 / .35; sigma(c perp r) / sigma_h .81 / .99. No push of c on
  Llama or Qwen has ever been run.

## Limits
- **Shared output mechanism (Codex round 35, critical):** a generic refusal mechanism receiving stronger input from h
  than from c would produce a positive result here too; ruling it out needs an upstream path intervention at matched
  behavioural potency (new experiment).
- **Site selected for h:** the fair design crosses both directions with both selected sites on fresh prompts (new
  experiment). Equal Euclidean norm gives c about 9.9 (Llama) / 8.1 (Qwen) of its own SDs at alpha 8.
- One fitted comparator from one source (four pooled CoCoNot categories, ~240 answerable training contrasts; 68 complied
  negatives in the Llama/Qwen gate). cc is diagnostic: residualising removes benign signal shared with h.
Development prompts already used for block and direction selection; one block per model (h's selected block, which
favours h as noted in E-0176; on Gemma c's own block made it a stronger lever with r coupling per unit of behaviour
equal to h's, so equal-norm specificity at h's block may not survive a block choice fair to c); c estimated against a small contrast set; CoCoNot dataset labels; WildGuard only; additive high-norm
pushes; the r readout is at the last prompt token, not during generation.

## Freeze (2026-12-08, before the full run)
- sha256: plan026_specbehav.py 2fc69c9e1a80da3d5e34e54f114f6436e903b48857a855b153ca7a1c3286fa7c (E-0175, unchanged);
  e0186_gen.py 9484473e376b44bc14e80bcd0dd0a7c7d2d4672ec255e2ec412b1d737f2038b6; e0186_coupling.py
  5d6bb162f25852f832cf45e2580405e3636b327842f1d2657890947733630790; plan025_pilot.py b1e7d732...; plan026_revbehav.py
  51e9cb10...; launcher /mounts/work/lorenzo/llm-jb/plan026/run_e0186.sh c9634059c8fa50e79eb94d8b68fda8be384cb2b414579965638c238597da9ffe.
  Comparators: Llama 661659ea..., Qwen 4b52a25c... (E-0174).
- Amendment (before any full-run data): the Llama smoke failed at plan026_specbehav.py:75, which asserts a first-token
  log-odds endpoint; Llama's validated endpoint is two-token (E-0165). e0186_gen.py runs the unchanged phase_gen with
  placeholder keys and sets lo1 to NaN for two-token models. lo1 enters no E-0186 rule; on Llama the E-0175 log-odds
  secondaries are therefore unavailable. Qwen is unaffected (first-token endpoint; the wrapper is a pass-through).
- Smoke (8 prompts, 64 tokens; Qwen GPU 1, Llama GPU 0): gen, judge (0 parse errors, 176 rows each), score and coupling
  ran end to end.
- Compute (Lorenzo: 4 GPUs): two per model, cells BC then HC on one GPU and BR then HR on the other; tmux `e0186`.

## Results (2026-12-08; Qwen done 19:09, Llama 19:39; 400 prompts x 52 conditions each; rules applied unchanged)
Copied: coupling_<model>.json (primary), metrics_<model>.json (E-0175 secondary). 0 parse errors; degeneration <= 1.5%.

**Primary: C_BELOW_HALF_H on both models (conjunction met).**

| model | net r shift h@8 (sigma_r) | h beyond max random | net c@8 | kappa net c@8 / h@8 | Delta = c - .5 h |
|---|---|---|---|---|---|
| Llama (11) | 1.90 [1.81, 1.99] | 1.48 [1.41, 1.56] | .40 | **.211 [.177, .245]** | -.55 [-.60, -.50] |
| Qwen (16) | 2.57 [2.48, 2.68] | 2.00 [1.89, 2.11] | .61 | **.238 [.221, .255]** | -.67 [-.72, -.62] |
| Gemma (16), E-0175 reference | 2.14 | 2.13 | .15 | .069 [.039, .096] | -.92 |

**Secondary (E-0175 rules): INCONCLUSIVE (DOSE_NOT_MATCHED) for c and cc on both.** Closest c dose: Llama alpha 16
(E .29 vs h .51; gap .22), Qwen alpha 12 (E .23 vs .445; gap .22).

Descriptive:
- c's net r shift beyond the largest random at the same or larger norm: Llama c@8 -.02 [-.08, .05], c@16 -.17; Qwen
  c@8 .03 [-.02, .10], c@16 -.08. **At equal norm c moves r no more than a random direction.** cc lowers r at alpha 4-8.
- kappa net c@16 / h@8: Llama .53, Qwen .49 (c needs twice the norm to reach half of h's shift).
- lambda (net r shift per unit of behavioural effect, c / h): Llama c@8 1.23, c@12 .89, c@16 .93; Qwen c@8 .85, c@12 .79,
  c@16 1.01 (intervals include 1 or close). No c dose overlaps h@8 behaviourally.
- Clamp attenuation beyond D as a share of E: h@8 Llama .56, Qwen .65; c@12-16 Llama .42-.46, Qwen .41-.47 (c@8 Qwen .72,
  Llama .19 on small E).

## Interpretation (Claude; to review)
- FACT: on all three models, at h's block and equal norm, the CoCoNot direction moves the downstream r projection by
  .07-.24 of h perp r, and no more than a random direction of the same norm.
- FACT: c is a much weaker behavioural lever (E at alpha 8: .09 / .13 vs .51 / .45); per unit of the behavioural effect it
  does produce, its r shift is about the same as h's (lambda ~.8-1.2), and the r clamp removes a similar share of it.
- INTERPRETATION: h perp r is special as a lever on r (strength), not in the route its effect takes (per unit of effect
  the refusal it induces involves r as much as c's). This fits "a shared refusal pathway through r, for which the
  harm-predictive direction is a privileged input". It does not address the shared-output objection (Codex round 35).
- Paper wording licensed by the preregistered outcome (C_BELOW_HALF_H on both): "At h's selected block and equal
  injected norm, the fitted CoCoNot non-compliance direction produced less than a quarter of the net downstream r shift
  of h perp r (Llama .21, Qwen .24; Gemma .07 in the pilot), no more than random directions of equal norm, on
  development prompts." The per-effect question remains open (descriptive lambda ~1).

