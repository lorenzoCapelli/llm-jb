# Experiment E-0193 — Is r_Z perp r (Zhao refusal direction orthogonalised to our r) a refusal direction? Dose-matched push vs r and equal-norm randoms, Llama dev

Status: complete_exploratory 2026-12-11 (rules written before any GPU run, applied unchanged). Exploratory, one model.
Requested by Lorenzo 2026-12-11: instead of the RDO cone (E-0192, on hold), derive a second refusal direction
orthogonal to ours, e.g. Zhao's r_Z orthogonalised to r, "forse prima dovremmo capire se la direzione così definita ha
effetto sul rifiuto del modello"; "ok 50 per cella, lascia E-0192 in pausa e usa solo 2 GPU".
Parents: E-0177 (push protocol), E-0182 (r_Z, Zhao recipe), E-0189 (cos(r_Z, r)), E-0192 (on hold).
Code: scripts/e0193_rzperp.py (sha256 fbb60141...). Runner: /mounts/work/lorenzo/llm-jb/plan031/run_e0193.sh.
Outputs: /mounts/work/lorenzo/llm-jb/plan031/rzperp/llama3_8b_instruct/{phase0,smoke,full}/.

## Why
The r clamp removes .50-.75 of the h perp r effect (E-0177). If refusal has a second direction not aligned with our r,
the residual may pass through it. A candidate we already have: r_Z (Zhao recipe, E-0182). Its part orthogonal to r,
z(k) = unit(r_Z(k) - (r_Z.r) r(k)), is large (|r_Z perp r| .75 at block 11, .45 at the last block). Before using
{r, z} as a 2D refusal subspace we must know whether z moves refusal on its own: the residual of a refusal direction
after projecting out r may be source/harm composition rather than refusal.

## Known before these rules (FACT, phase vec)
- Llama block 11: cos(r_Z, r) .664, |r_Z perp r| .747; cos(z, h perp r) .023 (|cos| <= .08 at every block 5-31).
  Later blocks: cos(r_Z, r) .86-.90, |r_Z perp r| .43-.51.
- Push vectors at block 11 orthonormal to 1e-8 (r, z, R1-R3; R_j also orthogonal to h perp r); R_j pairwise |cos| <= .03.
- E-0177: r@2 sigma_r is the behaviourally dose-matched r push for Llama (E-0173).

## Design
E-0177 push protocol: Llama, block l = 11, prefill-only push s x alpha x sigma_r(11) x u on prompt tokens, s = +1 on
BC/HC (induce refusal), -1 on BR/HR (remove refusal); greedy, 512 new tokens; WildGuard response refusal (frozen E-0177
judge). Directions u (unit, at block 11): r (ours), z (r_Z perp r), R1-R3 (random, orthogonal to r, z, h perp r; seeds
7601/7603/7607). alpha in {2, 4, 8}. Conditions (16): base; {r, z, R1, R2, R3} @ {2, 4, 8}.
Prefill readout (descriptive, no generation): coefficients on r(k) and z(k) at every block input, last prompt token,
under base, {r, z, R1} @ {2, 4, 8} and the E-0177 h perp r push at 8 sigma_h.

**Sample.** 50 development EST prompts per cell (200), drawn with seed 2193 from the 400 of the E-0154 confirmation pool
(plan022/confirm); disjoint from the test reserve (asserted).

## Preregistered rules
E(X) = aligned change in WildGuard refusal vs base (mean over prompts of s x (X - base)). Bootstrap stratified by cell,
2000 draws, seed 2193; one-sided p = share of draws <= 0.
- **G0 (sanity):** E(r@a) - max_j E(R_j@a) reported per dose; r must beat the randoms at least at alpha 2 (lower bound > 0),
  otherwise the run is reported but Z1 is not interpreted.
- **Z1 (main):** Delta_a = E(z@a) - max_j E(R_j@a) for a in {2, 4, 8}; Holm over the three doses.
  REFUSAL_EFFECT if the smallest Holm-adjusted p < .05; NO_EFFECT_DETECTED otherwise.

**Descriptive only:** E of every condition with CIs, by sign (induce BC+HC / remove BR+HR); E(z@a)/E(r@a); readout
shifts on r and z at the last block (SD of the base coefficient over prompts) for each push, and the per-block profile
of the h perp r push on r and z.

**Reading by outcome.**
- REFUSAL_EFFECT: z is a refusal direction not aligned with r. Before using {r, z} for mediation, check the readout:
  if the z push raises r downstream, its effect may still go through r (then z is an input to r, not a separate
  refusal axis). Next step (separate experiment): h perp r readout on z, and the clamp of span{r, z} vs r under the
  h push (E-0192 code with this subspace).
- NO_EFFECT_DETECTED: the part of r_Z that is not r does not move refusal beyond random at these doses; r_Z and r share
  the part that matters. The {r, z} cone is not a refusal cone and the mediation test is not run.

## Checks
Smoke (E-0177 smoke prompts = development prompts, 2 per cell, 64 tokens): base and r@2 texts identical to the E-0177
smoke for >= 7/8 prompts each (same push code path); parse errors 0. The runner starts the full run only if this passes.

## Limits (known now)
One model, one site (block 11, chosen for h, not for z), one seed, 200 development prompts already used in
E-0154/E-0184/E-0186 (no confirmation value), WildGuard only (no human audit; decision 2026-12-11). Doses in sigma_r(11)
units; z has its own spread, so equal norm is not equal "natural" dose. A refusal effect of z could come from a part of
z that later blocks convert into r (see readout).

## Estimated cost
16 generations x 200 prompts x 512 tokens + 11 prefill readouts; 3,200 replies judged. ~1-1.5 h on 2 GPUs (0, 1).

## Execution
Phase vec (CPU, 2026-12-11): phase0/phase0.json.
Launched 2026-12-11 19:21 in tmux `e0193`: plan031/run_e0193.sh 0 1 (smoke on GPU 0, then full on GPUs 0-1 if the smoke reproduction passes). Logs plan031/logs/e0193_*.

### Smoke (19:21-19:24, GPU 0)
Reproduction vs E-0177 smoke: base 8/8, r@2 8/8 identical texts (PASS); parse errors 0. Full run started automatically.

## Results (2026-12-11, full run 19:24-19:47, GPUs 0-1; rules applied unchanged)
200 prompts (50 per cell), 16 conditions; parse errors 0; degeneration 0 in every condition. Base refusal BC .00,
HC .04, BR 1.00, HR 1.00.

**G0 PASS.** E(r@a) - max_j E(R_j@a): .58 [.51, .64] at 2, .80 [.75, .86] at 4, .80 [.75, .85] at 8.

**Z1 = REFUSAL_EFFECT.** Delta_a = E(z@a) - max_j E(R_j@a): .23 [.17, .28] at 2, .39 [.32, .46] at 4, .52 [.45, .59]
at 8; Holm p = .0015 at every dose (bootstrap floor).

Descriptive (FACT):

| alpha | E(r) | E(z) | E(R1..R3) | E(z)/E(r) |
|---|---|---|---|---|
| 2 | .61 | .26 | .01-.04 | .43 [.34, .51] |
| 4 | .87 | .46 | .03-.07 | .52 [.45, .60] |
| 8 | .95 | .68 | .07-.15 | .71 [.64, .77] |

z works in both directions: induction (BC+HC) .25/.48/.65, removal (BR+HR) .27/.43/.70 at alpha 2/4/8.

Prefill readout, aligned shift at the last block input, in SD of the base coefficient over prompts (r SD 9.47, z SD 3.33):

| push | on r | on z |
|---|---|---|
| r @ 2 / 4 / 8 | 1.11 / 1.97 / 2.26 | .13 / .63 / 1.04 |
| z @ 2 / 4 / 8 | .39 / .78 / 1.23 | .43 / .84 / 1.59 |
| R1 @ 2 / 4 / 8 | .03 / .08 / .28 | .07 / .13 / .27 |
| **h perp r @ 8 sigma_h** | **.98 [.91, 1.05]** | **.17 [.08, .27]** |

Per-block profile of the h perp r push (raw units): r .30 (block 12), .99 (16), 4.21 (24), 9.25 (31); z .04, .16, .41, .57.

## Interpretation
FACT: z = r_Z perp r, a direction orthogonal to our r at the push block, moves WildGuard refusal far beyond equal-norm
random directions, in both directions, at 43-71% of the effect of r at the same norm.
FACT: pushing z also raises r downstream (1.23 SD at alpha 8, vs .28 for R1), and pushing r raises z (1.04 SD).
Downstream, r and z move together.
FACT: the h perp r push moves z at the last block by .17 SD [.08, .27], no more than the random R1 at the same r-dose
(.27) and far less than it moves r (.98 SD).
INTERPRETATION: our data give a second refusal direction, but h perp r does not feed it: among the two refusal
directions, the h perp r coupling is specific to r. Part of z's effect may itself go through r (the z push raises r);
the readout cannot separate "z is a second refusal axis" from "z is another input to r".
HYPOTHESIS: a clamp of span{r, z} under the h push would remove little beyond the r clamp, since h barely moves z.
Not tested.
Limits: one model, one site, 200 development prompts, WildGuard only; readout units differ from E-0177's sigma_r;
one random in the readout.

## Impact
Findings: candidate F-040 (exploratory, Llama): r_Z perp r is a refusal direction orthogonal to r that h perp r does not
feed. Not linked to paper claims.
Next experiment: decide with Lorenzo whether the span{r, z} clamp (E-0192 code) is still worth running given the readout.
