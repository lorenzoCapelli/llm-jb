# Experiment E-0164 — PLAN-022 mediation and necessity of h perp r and r for refusal per block, three models

Status: rules preregistered 2026-12-03, BEFORE E-0163 (validation of the endpoint) was read and before any E-0164 data.
Code hash added at freeze, after a smoke run, before the full run (see "Freeze").
Requested by Lorenzo 2026-12-03 ("ok procedi") after E-0162. Plan: PLAN-022 addendum (no block choice).
Code: scripts/plan022_mednec.py. Endpoint frozen by E-0163 (token sets in plan022/lodds/<model>/full/metrics.json).
Outputs: /mounts/work/lorenzo/llm-jb/plan022/mednec/<model>/full/ (lo.npy, prompts.parquet, meta.json, table.csv, metrics.json).

## Why
E-0162: pushing h perp r raises r downstream; pushing r lowers h perp r on Gemma/Qwen. Open: (1) does h change refusal
THROUGH r (mediation)? (2) does r change refusal through h perp r (reverse)? (3) up to which block is each NECESSARY?
E-0155 answered (1) only at chosen blocks, with WildGuard. Here: every admitted block, judge-free endpoint, forward only.

## Design
- Model scope: only models that PASS E-0163 (preregistered there). Prompts: 400 S1 (100 per cell).
- Endpoint lo = log P(refusal tokens) - log P(compliance tokens) at the last prompt position, exact (full distribution),
  token sets from E-0163. Aligned shift d = s * (lo - lo_baseline), s = +1 on BC/HC (adding refusal), -1 on HR/BR.
- Blocks: E-0162 admitted set (Llama 11-31, Gemma 14-41, Qwen 14-27); injection l = every admitted block but the last.
- Per l, span A, alpha 8, directions as E-0162 (hp = unit h perp r, r = unit r_FE, per block):
  mediation h->r: push hp(l); push + clamp of the r(m) projection to its unsteered value at every block m > l; push +
  clamp of a fixed random unit direction N1 or N2 (seeds 7001/7003) at the same blocks (clamp control); 3 norm-matched random
  pushes (E-0162 seeds). Reverse r->h: the same with push r(l) and clamp of hp(m).
  Necessity: directional ablation of hp(m), of r(m), of N1, of N2 at every block m >= l (all real tokens).
- Statistics: bootstrap over prompts stratified by cell, 2000 draws.
  N(l) = mean d(push) - max over 3 random pushes of mean d. Effective injection: N lower bound > 0.
  M(l) = 1 - mean d(push + clamp X) / mean d(push)  (fraction of the effect removed by clamping X).
  gap(l) = M(l) - max(M with clamp N1, M with clamp N2).
  A_u(l) = mean d over HR+BR under ablation of u from l - max of the same for N1, N2 (decrease of refusal on refused cells).

## Preregistered rules (per model, over effective injection blocks)
- H1 "h acts through r": SUPPORTED if median M_h >= .50 AND gap lower bound > 0 in > 50% of effective blocks;
  CONTRADICTED if median M_h < .25; otherwise PARTIAL. No effective block: NO_EFFECTIVE_LAYER.
- H2 "r does not act through h perp r": SUPPORTED if median M_r < .25 AND gap lower bound > 0 in <= 50% of effective
  blocks; CONTRADICTED if median M_r >= .50 AND gap lower bound > 0 in > 50%; otherwise PARTIAL.
- H3 order of necessity: L*_u = largest l with A_u lower bound > 0. SUPPORTED if L*_h < L*_r; CONTRADICTED if
  L*_h >= L*_r; H_NOT_NECESSARY if no l is significant for h (r is); R_NOT_NECESSARY / NEITHER_NECESSARY likewise.
- Descriptive: N, M, gap, A per block; ablation shift on complied cells (BC/HC); per-cell breakdown if needed.
- Full chain claim (h -> r -> refusal, one-way)
  needs H1 and H2 SUPPORTED; H3 is reported separately (h not necessary is compatible with h upstream of r).
- No multiplicity correction; three models, per-model verdicts, no pooling.

## Known before these rules
E-0162 (full results). E-0155 (clamp at chosen blocks: partial). E-0050 (archived, old h): ablating h raised HR non-refusal
by 5 pp only (h sufficient, not necessary). E-0163 NOT read when these rules were written.

## Limits
First-token endpoint misses deflection (F-034; quantified by E-0163); clamp controls one projection per block (other
refusal-relevant directions untouched); directional ablation removes the projection for every prompt (also its mean);
validation prompts only; L* is a point estimate (no CI on the block index).

## Freeze (2026-12-03, before the full run)
- Code: scripts/plan022_mednec.py sha256 e94e0b029399087001cc2239f3f9db794f969e55d815fc0fedc728e1bc97827b. Rules above unchanged since commit f5b3bf9.
- E-0163 read after the rules: PASS Gemma, Qwen; FAIL Llama -> E-0164 runs on Gemma and Qwen only (preregistered rule).
- Smoke: 8 prompts, 2 injection blocks, Gemma and Qwen; one constructor bug fixed (Hooks.U). Smoke verdicts were printed;
  on 8 prompts and 2 blocks they are not evidence (L* = last smoke block by construction).
- Hook checks (Qwen, 4 prompts, l 16): under push + clamp r, the r projection downstream stays at baseline within .19-.53
  (vs 11-109 without clamp; bf16 rounding); ablation leaves |projection| <= 2.3 at the first block, <= .75 later (bf16).

## Results (2026-12-03; run on commit ea31231, code sha256 e94e0b02... verified in meta.json)
Rules applied unchanged. Figure: reports/figures/plan022_mednec/mednec.png (data mednec.csv). Per-block table:
/mounts/work/lorenzo/llm-jb/plan022/mednec/<model>/full/table.csv. Llama not run (E-0163 FAIL).

| model | eff. blocks h / r | median M_h | gap>0 (h) | H1 | median M_r | gap>0 (r) | H2 | L*_h / L*_r | H3 |
|---|---|---|---|---|---|---|---|---|---|
| Gemma | 14-35 / 14-40 | .81 | 100% | SUPPORTED | .005 | 70% | PARTIAL | 36 / 40 | SUPPORTED |
| Qwen | 14-24 / 14-26 | .98 | 100% | SUPPORTED | .001 | 54% | PARTIAL | 26 / 26 | CONTRADICTED |

Full-chain claim (H1 and H2 SUPPORTED): NOT met on either model by the rule (H2 PARTIAL).

### FACT
- Mediation h -> r. Clamping the r projection downstream removes most of the h perp r effect on the endpoint: Gemma M
  .69-.84 at blocks 14-28 (CI excludes .5 everywhere), Qwen .94-1.04 at 14-23. Clamp of random directions removes
  <= .03 (M_ctrl). Where the net effect N goes to ~0 (Gemma >= 29, Qwen 24) M exceeds 1 and its CI widens (ratio of
  small numbers); those blocks still count in the preregistered median.
- Reverse r -> h perp r. Clamping h perp r removes at most 4.4% (Gemma l 14) and 2.6% (Qwen l 17) of the r effect,
  < 1% from Gemma 23 / Qwen 18 on. The gap CI is above 0 at 19/27 Gemma and 7/13 Qwen blocks: that tiny but
  non-zero share is what makes H2 PARTIAL (the median rule is met with a 25-250x margin, the significance clause is not).
- Necessity. Ablating r from any block l reduces refusal on HR+BR by ~16-18 log-odds (Gemma) and 3.7-6.3 (Qwen), at
  every block. Ablating h perp r: Gemma 1.6-1.9 at 14-23, then decays to 0 at 36 and is slightly negative after
  (L*_h 36); Qwen 7.8-8.7 at 14-18, then a sign flip at 19-25 (-.9 to -.1, CI below 0: removing h perp r from block 19
  on slightly INCREASES refusal), and +.027 [.006, .047] at 26, the last injection block, which sets L*_h = L*_r = 26.
- Random ablations (N1, N2) shift lo by <= .13 in any cell (blocks inspected: every third).

### Post hoc (descriptive, not preregistered)
- Qwen H3 hinges on one block: without l = 26 the last significant positive h block is 18 (< 26). Under the rule it
  stays CONTRADICTED. In both models r is necessary at the last block tested, so L*_r is censored at the top: the rule
  cannot tell "r necessary later than h" from "r necessary everywhere".
- Raw ablation shift by cell (lo minus baseline). Gemma, ablate r: every cell moves toward compliance (BC -6.9 ... HR -19.5).
  Qwen, ablate r: refused cells drop (HR -7.6, BR -5.0) but complied cells RISE (BC +8.5, HC +2.5): ablation removes
  the projection including its sign, so in Qwen r carries the compliance side too (lo of all cells collapses toward
  each other). Ablate h perp r: Gemma all cells toward compliance (HC/HR ~-2 at 14-20); Qwen all cells -2.4 to -8.6 at
  14-17, ~0 to +1 from 20.

### INTERPRETATION
- On the validated endpoint, the effect of pushing h perp r on refusal runs almost entirely through r (Gemma ~80%,
  Qwen ~100%), and r's effect does not run through h perp r (<5%, mostly <1%). The asymmetry is large and holds at
  every effective block; the preregistered H2 is PARTIAL only because 0.1-4% shares are statistically detectable with
  400 prompts. Read together with E-0162 (pushing r LOWERS h perp r downstream), r is not acting by building h perp r.
- Necessity: r is necessary at every block in both models; h perp r is necessary only early (Gemma up to ~35 with a
  decaying share, Qwen up to 18), which is the order h-then-r. In Qwen, after 18 h perp r no longer needs to be present
  for refusal and removing it slightly helps refusal. The preregistered H3 verdict for Qwen is CONTRADICTED because of
  a .027 effect at the last block; we do not override it.
- Limits stand: first-token endpoint (deflection missed; Gemma r-side reliability lower in E-0163, within-cell rho
  .36-.42), single clamp direction per block, validation prompts, no Llama.
