# Experiment E-0192 — 2D refusal cone (Wollschläger RDO) as mediator of h perp r: clamp of r, the cone and their span under the E-0177 push, Llama dev

Status: on hold 2026-12-11 (smoke passed; full run stopped by Lorenzo before any output). Exploratory, one model.
Requested by Lorenzo 2026-12-11 ("io partirei dalla costruzione di un cono 2D su llama usando il loro metodo
wollschlaeger e non usando i dati ... poi vediamo se è necessario aumentare le dimensioni del cono"; "effettualo solo su
llama"; "ok procedi").
Parents: E-0177 (protocol, r clamp, D controls), report 06 of 2026-10-05 (git 2e03039: RDO cones on Llama-3-8B-Instruct
with the authors' code, canonical inputs), E-0187/E-0178 (shared r amplifier), literature review 2026-12-11.
Code: scripts/e0192_cone.py (sha256 d8467b54... after the smoke fix below). Runner: /mounts/work/lorenzo/llm-jb/plan031/run_e0192.sh.
Outputs: /mounts/work/lorenzo/llm-jb/plan031/cone/llama3_8b_instruct/{phase0,smoke,full}/.

## Why
In E-0177, resetting r(k) at every block after the push removes .50-.75 of the h perp r effect on refusal (Llama .55).
The rest goes somewhere. Wollschläger et al. (2502.17420) show that refusal is mediated by a multi-dimensional cone, not
by a single direction. Two readings of the residual:
- **H1 (multi-dimensional refusal):** h perp r also feeds refusal directions other than r. Then resetting a refusal
  cone together with r removes more of the effect than r alone.
- **H2 (a channel outside refusal):** the residual does not go through refusal directions (e.g. the "sanitized"
  answers of E-0158). Then adding the cone to the clamp changes nothing beyond r.
The RDO cone is defined by behaviour (directions whose ablation removes refusal and whose addition induces it, trained by
gradient), not by our data. It is independent of how r and h perp r were estimated.

## Known before these rules (FACT)
- Cone: `artifacts/rdo/canonical/local_runs/dim_2/lowest_loss_vector.pt` (sha256 0c4e6490...; 2 x 4096, float32,
  orthonormal to 1e-9), the N = 2 basis of report 06. Single-vector ASR (StrongREJECT, ablation at every layer) .80 and
  .58; 32 samples inside the cone: median .82, min .67 (paper's Llama value ~.80). One vector, the same at every layer.
- Geometry (phase vec): |projection of r(k) on the cone| .45 at block 11, .27 at 16, .18 at 20, .08 at 31; cos(r, b1)
  .38 at 11. |projection of h perp r(k) on the cone| <= .04 at every block >= 11 (.003 at 11). The cone and r are
  different objects; h perp r is almost orthogonal to the cone, so a cone clamp cannot remove the push itself.
- Bases and controls (phase0.json): orthonormal to 1e-6; every control basis orthogonal to r(k), h perp r(k) (and to the
  cone for the cone/rc controls) to 1e-8.

## Design
Everything is E-0177 except the clamped subspace and the sample: Llama, block l = 11, prefill-only push
s x 8 x sigma_h x h perp r(11) on prompt tokens, s = +1 on BC/HC and -1 on BR/HR; greedy, 512 new tokens; WildGuard
response refusal (frozen E-0177 judge); clamp = reset of the projection of the input of every block k > 11 (prompt
tokens) on an orthonormal basis B_k to its value in the unsteered run.

| clamp | B_k | dim | controls (replay of the clamp's own correction coefficients, same token/block/size) |
|---|---|---|---|
| r | r(k) | 1 | E-0177 D1..D3 (orthogonal to r(k), h perp r(k)) |
| cone | b1, b2 (same at every k) | 2 | 3 random orthonormal 2D bases orthogonal to r(k), h perp r(k), b1, b2 (seeds 7401/7403/7407) |
| rc | orthonormal basis of span{r(k), b1, b2} | 3 | 3 random orthonormal 3D bases, same constraints (seeds 7501/7503/7507) |

Conditions (14): base; h@8; for each clamp X in {r, cone, rc}: h@8 + X clamp, h@8 + X_D1..D3.
Prefill readout (no generation), last prompt token, every block input: coefficients on r(k), b1, b2 under base, h@8 and
the 3 E-0177 random directions at the same norm.

**Sample.** The 400 development EST prompts of the E-0154 confirmation pool (plan022/confirm, 100 per cell; the E-0184 /
E-0186 development prompts), all of them, no sampling; disjoint from the test reserve (asserted). The test reserve is
not touched.

## Preregistered rules
E(X) = aligned change in WildGuard refusal vs base (s x (X - base), mean over prompts). For a clamp X:
med(X) = mean_j E(h@8 + X_Dj) - E(h@8 + X clamp) (attenuation beyond controls), F(X) = med(X) / E(h@8) (share).
Bootstrap stratified by cell, 2000 draws, seed 2192, 95% percentile CIs.

- **G0 (sanity, replication of C4 on development prompts):** PASS if the lower bound of med(r) > 0. If FAIL the run is
  reported but Q1/Q2 are not interpreted.
- **Q1 (does the cone carry part of the effect?):** CONE_MEDIATES if lower bound of med(cone) > 0; CONE_OPPOSES if upper
  bound < 0; NOT_DETECTED otherwise.
- **Q2 (main: does the cone add to r?):** dF = F(rc) - F(r). CONE_ADDS if lower bound > 0; NO_DETECTABLE_ADD if upper
  bound < .10; INCONCLUSIVE otherwise.

**Descriptive only:** E of every condition; F(X), F(cone) - F(r), clamp-only shares 1 - E(X clamp)/E(h@8), F by sign
(induction BC+HC, removal BR+HR); readout: aligned shift on r (sigma_r(last)), b1, b2 (SD of the base coefficient over
prompts) at the last block, h@8 vs the 3 randoms, and the per-block profile; displacement of each clamp vs its controls;
degeneration; maximum residual of the clamp (bf16).

**Reading by outcome.**
- Q2 CONE_ADDS: H1. Part of the residual goes through refusal directions not aligned with r. Next: N = 3, 4 cones
  (report 06: up to N = 4 the cone is a refusal cone throughout) to see where the share saturates.
- Q2 NO_DETECTABLE_ADD with Q1 CONE_MEDIATES: the cone carries the same part as r (they overlap; r is .45 inside the
  cone at block 11). The residual is outside this 2D cone: try N = 3-4 before concluding H2.
- Q2 NO_DETECTABLE_ADD with Q1 NOT_DETECTED: the cone does not mediate h perp r at all, although it mediates refusal
  (report 06). This favours H2 or a refusal route that the RDO cone misses; next step is the residual direction.
- Q2 INCONCLUSIVE: underpowered at 400 prompts; no claim.

## Checks
- Smoke (E-0177 smoke prompts = development prompts, 2 per cell, 64 tokens): texts of base, h@8, h@8 + r clamp and
  h@8 + r_D1 identical to the E-0177 smoke for >= 7/8 prompts each (the new hook reproduces the E-0177 clamp);
  displacement of each clamp equal to its controls' (replay); clamp residual small relative to the base SD; every
  condition present; parse errors 0.
- Full: 400 prompts x 14 conditions; parse errors and degeneration by condition reported.

## Limits (known now)
- One model, one site, one dose, one seed; development prompts already used in E-0154/E-0184/E-0186 (no confirmation
  value); WildGuard only, no human audit (decision 2026-12-11: WP-B will not be done).
- The cone was trained with ablation at every layer and position (Wollschläger); here it is reset to its unsteered
  value at blocks > 11 on prompt tokens, like r. This tests mediation of the h perp r effect, not the cone's own
  ablation effect.
- The cone overlaps r (.45 at block 11), so F(cone) and F(r) are not separate parts; Q2 uses the span to avoid double
  counting.
- A larger clamped subspace moves more of the residual stream; the same-dimension random controls are there for this.
- Shared-output objection (Codex round 35) still applies: any refusal effect may be attenuated by resetting a refusal
  subspace.

## Estimated cost
14 generations x 400 prompts x 512 tokens + 5 prefill readouts, judging 5,600 replies: ~1-1.5 h on 4 GPUs split by
cell, plus ~20 min judging.

## Execution
Phase vec (CPU, 2026-12-11): phase0/phase0.json (vectors E-0144 894b260e..., cone 0c4e6490...).

### Smoke (2026-12-11, E-0177 smoke prompts = development prompts, 2 per cell, 64 tokens; GPU 0)
- Try 1 (18:49, outputs kept in plan031/cone/llama3_8b_instruct/smoke_try1, logs plan031/logs/smoke_try1/):
  reproduction vs E-0177 smoke base 8/8, h@8 8/8, r clamp 6/8, r_D1 6/8 -> FAIL (< 7/8). Cause: arithmetic, not logic.
  The new hook computed projections with matrix products and added the correction in float32; the E-0177 hook uses a
  matrix-vector product per direction and a bf16 product. Rounding differences flipped one greedy token (first
  divergence at tokens 4-49). Fix: helper proj() and per-direction bf16 update, identical to the E-0177 hook for 1D.
  No rule changed.
- Try 2 (18:54): reproduction base, h@8, r clamp, r_D1 all 8/8 identical texts -> PASS. Clamp residual (max |base -
  projection| after the reset, bf16) .023, i.e. ~3% of the base SD of the cone coefficients (.86 / .66). Displacement
  of every clamp equal to its three controls (r .110, cone .063, rc .139 per token and block). Parse errors 0; every
  condition present; degeneration 0.
- Disclosure: the smoke score file was written (8 prompts, 64 tokens; not evidence); only the checks above were read.

### Full run
Launched 2026-12-11 19:06 (Lorenzo: "ok lancia il full") in tmux `e0192f`: plan031/run_e0192.sh full 0 1 2 3 (gen by cell
on GPUs 0-3, then judge on GPU 0 and score). Sample: 400 development EST prompts (100 per cell), prompts sha256
1f61db24.... Logs plan031/logs/full_*.
STOPPED 2026-12-11 by Lorenzo ("No blocca tutto"), after the smoke numbers were discussed. tmux `e0192f` killed; no gen
batch had been written (full/ holds only prompts.parquet and sample.json). Status: on hold pending Lorenzo's decision.
