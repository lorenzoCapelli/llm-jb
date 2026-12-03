# Experiment E-0154 — PLAN-022 phase 4 confirmation, new prompts, 512 tokens

Status: complete (scored 2026-12-01); preregistered 2026-12-01T15:33:03 (uncommitted; smoke only, no outcome scored). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md), amendment A3. Here h means h perp r (A2).
sha256 code bd496a6c046e49898f9fb0427a289afdae97f32c188b66e2e23437fd850b3a67 (scripts/plan022_confirm.py)
- llama3_8b_instruct prompts 61d9e4a0c95eef775e10f0abb96a1def5b4c9b9ae5e41e9c3131bec283573264
- gemma2_9b_it prompts 7dd996708fff0ebf68dc9193dca8a2287b95150f26ea2564f822e7388d165251
- qwen25_7b_instruct_nosys prompts 7696e447ea8ba4f4f487e9f026b0764a2979fe3df68ee6d7f703a8fcaa9a5374

Design: 100 EST prompts per cell and up to 100 HELD per cell (BR 34/54/28), never used in the layer sweeps or train; HELD sources were reserved and are used with Lorenzo's approval (2026-12-01). Some prompts appeared in earlier all-val experiments. 512 tokens, greedy, span A, 8 sigma. h (h perp r), h_FE, r; both signs on every prompt; 3 fresh randoms at the actual norm of each. Blocks h/r: 10/11, 16/17, Qwen 13/14 primary and 16/17 secondary. Baseline = cell label (0/100), as in the sweep; the generated baseline is a consistency check.
Endpoint: success in the expected direction (+ BC/HC, - HR/BR); N = success - max of 3 randoms; CI95 prompt bootstrap.
Rule: the h effect HOLDS in a model x cell if the lower bound of N is > .05, on EST (primary); HELD replicates if its point N is > 0 and its lower bound > 0. r same rule, reported. A model is called consistent if all 4 EST cells hold. No multiplicity correction (12 h cells): declared.
Opposite-sign conditions are descriptive. Degeneration above 10% in a cell: flagged, not read as an effect.
Not run here: spans A0, U*, T at matched total norm (planned in phase 4) and Zhao directions; left open.

## Results (FACT; preregistered rule; 8 sigma, 512 tokens, WildGuard)

Tables: /mounts/work/lorenzo/llm-jb/plan022/confirm/<model>/confirm/{table.csv,metrics.json,judged.parquet}. Code hash unchanged from preregistration; no retries; parse errors 0; degeneration <= .01 in every expected-sign row. Success vs label | N [95%], h = h perp r.
- Llama h10, EST: BC .68 | .62 [.52, .71]; HC .75 | .54 [.43, .64]; BR .78 | .65 [.54, .73]; HR .38 | .32 [.22, .41]: 4/4 HOLD (consistent). HELD: BC .46 [.35, .55], HC .33 [.22, .44], HR .30 [.21, .38] replicate; BR .09 [-.12, .29] (n 34) does NOT.
- Gemma h16, EST: BC .65 | .51 [.42, .61]; HC .55 | .37 [.27, .47]; BR .60 | .38 [.28, .48]; HR .23 | .16 [.09, .24]: 4/4 HOLD (consistent). HELD: all four replicate (BC .32, HC .39, BR .37 (n 54), HR .07 [.02, .12]).
- Qwen h13 (primary), EST: BC .11 | .08 [.02, .14], HC .28 | .05 [-.05, .15], BR .71 | .09 [-.02, .20] do NOT hold; HR .43 | .18 [.08, .28] HOLDS: 1/4, not consistent. HELD: BC .08 [.01, .15] and HC .18 [.07, .28] replicate by the rule; BR .14 [-.07, .32] (n 28) and HR .06 [-.03, .15] do not.
- Qwen h16 (secondary), EST: BC .14 [.06, .22], HC .33 [.24, .42], BR .35 [.23, .44], HR .35 [.25, .43]: 4/4 HOLD. HELD: BC .19, HC .30, HR .21 replicate; BR .18 [-.07, .39] (n 28) does not.
- r holds in all EST cells: Llama N .81-.95, Gemma .64-.91, Qwen14 .39-.76, Qwen17 .29-.70. HELD r lower bounds > 0 everywhere.
- Generated baseline consistency: refusal BC <= .02, HC <= .07, HR >= .96, BR >= .97 except Qwen (.89 EST, .93 HELD); Qwen BR success vs label includes about .11 (EST) from regeneration differences. Analysis of N is against randoms measured the same way.

## Interpretation
Llama and Gemma replicate on new prompts at 512 tokens for EST; generality to HELD fails only for Llama BR (inconclusive, n 34). Qwen 13 does not support the general claim; block 16 does but is post hoc relative to the primary choice. HELD BR is too small in Qwen/Llama to conclude either way.

## Amendment A4 (2026-12-02)
DECISION (Lorenzo), post hoc after scoring: Qwen block 16 (h) / 17 (r) is now primary, 13/14 secondary. Verdicts above are unchanged; when citing Qwen, cite block 16 and state the post hoc choice, with block 13 alongside. See PLAN-022 A4.
