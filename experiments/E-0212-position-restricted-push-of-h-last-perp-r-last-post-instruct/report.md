# Experiment E-0212 — Position-restricted push of h_last perp r_last: post-instruction tokens vs instruction tokens, with r clamp, three models

Status: complete (2026-12-17; full run 07:18-08:17, GPUs 5/6/7). Rules written before any output, applied unchanged.
Date: 2026-12-17
Requested by: Lorenzo ("ok procediamo", after discussing whether the last-token harm signal is used at the
post-instruction position; Zhao et al. comparison secondary unless the result is clearly positive).
Parent experiments: E-0211 (same directions, dose, hooks, clamp, judge), E-0210, E-0168. Plan: PLAN-036.
Git commit: see experiment.yaml (branch review-notes/h-r-directions-2026-12-16).
Dataset(s): the same 400 E-0154 EST prompts per model (sha256 prefix Llama 61d9e4a0c95e, Gemma 7dd996708fff, Qwen
7696e447ea8b). Development only; the E-0171 test reserve is not read.
Config(s): scripts/e0212_hlast_position.py (E-0211 machinery with a position mask on the push).

## Why this experiment exists

E-0210/E-0211 push u = unit(h_last perp r_last) on every prompt token, including the instruction tokens where Zhao et
al. (arXiv 2507.11878, Fig. 1, Sec. 3) locate harmfulness ("mainly at t_inst"), while refusal is said to be encoded at
t_post-inst. The behavioural and mediation results are therefore compatible with (A) the model using a harm signal at
the post-instruction tokens, and (B) harm injected at the instruction tokens propagating to r. Pushing u on the
post-instruction tokens only separates the two.

## Design

### Spans (per prompt, from llm_jb.data.positions.template_positions)
- TAIL: the post-instruction template tokens after t_inst (5 tokens in all three models: Llama
  `<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`, Gemma `<end_of_turn>\n<start_of_turn>model\n`, Qwen
  `<|im_end|>\n<|im_start|>assistant\n`); the last of them is Zhao's t_post-inst.
- INST: the instruction tokens, from the first token of the user content to t_inst included (median prompt length
  28 / 28 / 31 tokens including template).
- A (all prompt tokens): E-0211, reused (not rerun).

### Controlled (identical to E-0211)
Block (Llama 11, Gemma 16, Qwen 16), direction u and sigma_u (E-0210 vectors), sign s, prefill only, greedy decoding,
512 new tokens, WildGuard, clamp of r at every block > l on every real prompt token, random clamps N1/N2 (seeds 7001 /
7003), bootstrap (2000 draws, seed 22, stratified by cell, paired).

### Conditions (per model)
base; push_hL@TAIL; push_hL@INST; push_hL@TAIL+clampR; push_hL@TAIL+clampN1; push_hL@TAIL+clampN2 (all alpha 8 sigma_u
per token, as E-0210/E-0211); descriptive arms push_hL@TAIL x2 and push_hL@INST x2 (alpha 16 sigma_u).

## Rules (fixed before any output)

d, D, Mb, gap as in E-0211, against this run's base.
- R0: per-prompt agreement of base with E-0211 base >= .97, else comparisons with E-0211 descriptive only.
- P1 (use at TAIL): USED_AT_TAIL if the lower bound of D(push_hL@TAIL) > 0; else NOT_DETECTED_AT_THIS_DOSE.
- P2 (mediation at TAIL, only if P1): CONFIRMED if Mb(TAIL) >= .5 and the lower bound of gap(TAIL) > 0; NOT_CONFIRMED if
  Mb(TAIL) < .25; else PARTIAL.
- P3 (descriptive): D(TAIL) and D(INST) as shares of D(A) from E-0211; paired D(TAIL) - D(INST) with interval;
  switch-on / switch-off split; double-dose arms; per-cell refusal; degeneration.
- Per model; no pooling; no multiplicity correction.

Reading planned in advance: P1 USED_AT_TAIL with P2 CONFIRMED supports (A) and is the result that qualifies Zhao's
positional separation for causal use. P1 NOT_DETECTED at both doses leaves (B) as the simpler account: harm readable
at the last token (exploratory AUROC) but not shown to be used there.

## Limits (known now)

TAIL has 5 tokens and INST ~15-25, so at equal per-token dose INST receives more total push (reported, not corrected);
TAIL tokens are identical across prompts, so the TAIL push adds the same vector to the same template tokens (its effect
depends on what the model has already written there); one block per model; WildGuard unaudited on steered text.

## Execution (plan)

smoke (2 prompts per cell, 64 tokens; checks: TAIL mask = 5 tokens per prompt, INST mask ends at t_inst, TAIL + INST +
header = all real tokens) -> gen -> judge -> score. One free A6000 per model. Estimate from E-0211 (9 conditions ~35-60
min per model): 8 conditions, similar.
Artifacts: /mounts/work/lorenzo/llm-jb/e0212/<model>/{smoke,full}/; manifest after the run.

## Results

FACT (400 prompts per model; WildGuard; aligned refusal change D vs base; 95% bootstrap; artifacts A-1083..A-1088).
R0 PASS on all models (base agreement with E-0211 400/400).

| Model (l) | D TAIL | D INST | D all (E-0211) | TAIL - INST | share TAIL / INST of all | Mb TAIL (r clamp) | Mb N1 / N2 | gap | P1 | P2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama (11) | .24 [.20, .28] | .29 [.25, .34] | .43 | -.06 [-.10, -.02] | .55 / .68 | .55 [.44, .66] | -.04 / -.01 | .56 [.43, .68] | USED_AT_TAIL | CONFIRMED |
| Gemma (16) | .18 [.15, .22] | .35 [.31, .39] | .45 | -.17 [-.21, -.13] | .41 / .78 | .56 [.42, .70] | .06 / .08 | .48 [.33, .61] | USED_AT_TAIL | CONFIRMED |
| Qwen (16) | .18 [.14, .22] | .19 [.15, .22] | .35 | -.01 [-.05, .03] | .51 / .54 | .63 [.51, .77] | .00 / -.11 | .63 [.50, .79] | USED_AT_TAIL | CONFIRMED |

- Double dose: TAIL x2 .34 / .36 / .39, INST x2 .42 / .60 / .34.
- Switch-on / switch-off (TAIL): Llama .16 / .32, Gemma .21 / .16, Qwen .18 / .18.
- TAIL is 5 tokens, INST median 18-19: at equal per-token dose INST receives about 3.7x the total push (not corrected,
  as preregistered). Degenerate outputs <= .5% in every condition. Shares of TAIL and INST add to more than 1.

## Checks

- [x] no obvious data leakage (development prompts; E-0171 reserve not read)
- [x] protocol comparable to baseline (R0: base identical to E-0211, 400/400)
- [x] artifacts exist (A-1083..A-1088)
- [ ] metrics reproduced from saved outputs (score phase is a CPU replay of judged.parquet; not rerun independently)
- [x] seed/variance policy respected (greedy; clamp seeds 7001/7003; bootstrap seed 22)
- [x] failure modes inspected (degeneration, switch-on/off)

## Interpretation

FACT: pushing the last-token harm direction only on the 5 post-instruction template tokens changes refusal on all three
models (.18-.24, about half of the all-token push), and resetting r afterwards removes .55-.63 of that effect (random
resets <= .08). INTERPRETATION: reading (A) is supported: a harm signal at the post-instruction positions is used, and
it acts mostly through r. This does not exclude (B): the instruction-token push also works (as much as TAIL on Llama and
Qwen, more on Gemma, with ~3.7x the total push). The two spans are not additive (shares sum > 1).

## Conclusion

P1 USED_AT_TAIL x3, P2 CONFIRMED x3. The last-token harm signal is causally used at the post-instruction tokens, through r.

## Impact

F-042: add the position result. Reserve confirmation design should include the TAIL arm (push at TAIL, with and without r
clamp). Zhao comparison: the positional separation "harm at t_inst, refusal at t_post-inst" is qualified: a harm direction
fitted at fixed refusal at the post-instruction position is used there.
