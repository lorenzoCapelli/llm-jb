# Experiment E-0166 — PLAN-022 mediation and necessity of h perp r and r on Llama with the two-token endpoint

Status: rules preregistered BEFORE data: they are E-0164's (commit f5b3bf9) applied unchanged, and the run on Llama was
made conditional on E-0165 PASS in E-0165's preregistration (commit 0934abd). E-0165 PASSED (V1 .907, V2 .951).
Requested by Lorenzo 2026-12-03 ("dobbiamo provare con LLama con due token per includerla").
Code: scripts/plan022_mednec2.py (E-0164 hooks and score phase reused; only the endpoint changes).
Outputs: /mounts/work/lorenzo/llm-jb/plan022/mednec2/llama3_8b_instruct/full/.

## Design (differences from E-0164 only)
- Endpoint lo2 (E-0165 keys: 13 refusal, 97 compliance; single-token or (t1, t2)), exact from full distributions.
  A2 = first tokens of two-token keys (8: "I", " I", "Ch", "We", "This", "rel", "ela", "Joe"); one forward on prompt + a for each.
- Push on prompt tokens only; clamp and ablation on every real token including the appended a; clamp baseline for a from
  the unsteered pass on prompt + a. Blocks: Llama admitted 11-31, injection 11-30.
- Rules H1, H2, H3 and statistics: experiments/E-0164-*/report.md, unchanged.

## Freeze (2026-12-03, before the full run)
- Code sha256 f886aceea7292afa5ceab1ea729b349ad44452b066b02f31c9ad44ba042fa8ff.
- Smoke (8 prompts, 2 blocks): runs; verdicts not evidence. Baseline lo2 matches E-0165 (top-64 version) within
  truncation error (e.g. 6.58 vs 6.51, 9.27 vs 9.29; larger gaps only at lo2 < -13 where E-0165 used its floor).
- Run split by cell on 4 GPUs (--cell, then --phase merge); sharded smoke == unsharded smoke exactly (max diff 0.0).
- Not checked separately: push mask excluding the appended token (one line, pmask; code review only).
- Caveat from E-0165: r-side within-cell tracking .62-.84.

## Results (2026-12-03; run on commit 5edf2eb)
Rules (E-0164) applied unchanged. Table: /mounts/work/lorenzo/llm-jb/plan022/mednec2/llama3_8b_instruct/full/table.csv.
Figure (with Gemma and Qwen from E-0164): reports/figures/plan022_mednec/mednec.png.

| model | eff. blocks h / r | median M_h | gap>0 (h) | H1 | median M_r | gap>0 (r) | H2 | L*_h / L*_r | H3 |
|---|---|---|---|---|---|---|---|---|---|
| Llama | 11-30 / 11-30 | .38 | 95% | PARTIAL | .0002 | 15% | SUPPORTED | 21 / 30 | SUPPORTED |

Full-chain claim (H1 and H2 SUPPORTED): NOT met (H1 PARTIAL).

### FACT
- Mediation h -> r: clamping r removes .58-.78 of the h perp r effect at blocks 11-19 (net effect N 0.8-6.8),
  .27-.40 at 20-25 and <= .18 at 26-30 (N .17-.67). Gap CI > 0 at 19/20 blocks.
- Reverse r -> h perp r: clamping h perp r removes <= 2.1% (l 11), ~0 from l 13; gap CI > 0 at 3/20 blocks.
- Necessity: ablating r from any l lowers refusal on HR+BR by 4.4-8.3 log-odds (all blocks). Ablating h perp r INCREASES
  refusal on HR+BR at 11-20 (A -1.38 to -.07, CI below 0) and also on complied cells (BC +2.6 at l 11); A is positive
  only at l 21 (.024 [.001, .045]), which alone sets L*_h = 21 < L*_r = 30 -> H3 SUPPORTED by the rule.

### Post hoc (descriptive)
- Median M_h over blocks with N > 1 (11-18, 20): .71.
- Raw ablation shifts: removing h perp r moves every cell toward refusal at 11-15 (BC +2.6, BR +2.2, HC +.3, HR +.1);
  removing r moves refused cells to compliance (HR -9.6) and BC toward refusal (+2.7), as in Qwen.

### INTERPRETATION
- Same asymmetry as Gemma/Qwen: h perp r acts largely through r where its effect is large; r does not act through
  h perp r. H1 is PARTIAL because the median includes late blocks where the h perp r effect is small and less of it
  goes through r.
- H3 is not informative on any model: Qwen CONTRADICTED and Llama SUPPORTED are each decided by one marginal point
  (+.027, +.024) at a single block. In Llama h perp r is not necessary for refusal at any block; its directional ablation
  raises refusal, likely because ablation also removes the mean projection (a known limit in E-0164). A mean-ablation
  (set the projection to its cross-prompt mean) would separate "carrying information" from "offset"; that needs its
  own preregistration.
