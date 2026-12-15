# Experiment E-0168 — PLAN-022 behavioural check at 512 tokens of mediation, reverse and necessity, three models

Status: rules preregistered 2026-12-03 BEFORE E-0167 results were read and before any E-0168 data. Requested by Lorenzo
2026-12-03 ("procedi con i due esperimenti"). Code: scripts/plan022_behav.py (hash at freeze).
Outputs: /mounts/work/lorenzo/llm-jb/plan022/behav/<model>/.

## Why
E-0164/E-0166/E-0167 use a first- or two-token log-odds endpoint on the 400 validation prompts. Claims need the
behaviour: full 512-token replies judged by WildGuard, on prompts never used to choose blocks or fit endpoints.

## Design
- Prompts: E-0154 EST set (100 per cell, val split, never used in the sweeps, E-0162..E-0167 or endpoint fitting).
- One start block per model, fixed now: Llama 11 (first E-0162-admitted block; E-0154 used 10, not admitted),
  Gemma 16, Qwen 16 (A4 primary). Directions, dose (alpha 8, sigma(l)), randoms and N1/N2 as E-0164.
- Interventions act on the prompt (prefill) only, as in E-0164..E-0167; greedy decoding, 512 new tokens.
- Conditions (16): base; push_h, push_h+clampR, push_h+clampN1, push_h+clampN2; push_r, push_r+clampH, push_r+clampN1,
  push_r+clampN2; abl_h, abl_r, abl_N1 (directional, blocks >= l); mabl_h, mabl_r, mabl_N1 (mean, blocks >= l; position-wise
  means over these 400 prompts from an unsteered pass, as E-0167).
- Judge: WildGuard (response refusal), as E-0154/E-0155. Aligned outcome per prompt: d = s * (refusal(cond) - refusal(base)),
  s = +1 BC/HC, -1 HR/BR. Bootstrap over prompts stratified by cell, 2000 draws.

## Preregistered rules (per model)
- Gate: D(push_u) = mean d over the 400 prompts; push_u readable if its lower bound > 0. Not readable -> NOT_READABLE.
- B1 h through r: Mb_h = 1 - D(push_h+clampR) / D(push_h); gap = Mb_h - max(Mb with clampN1, clampN2).
  CONFIRMED if Mb_h >= .50 and gap lower bound > 0; NOT_CONFIRMED if Mb_h < .25; else PARTIAL.
- B2 r not through h: Mb_r and gap likewise. CONFIRMED if Mb_r < .25 and gap lower bound <= 0; CONTRADICTED if
  Mb_r >= .50 and gap lower bound > 0; else PARTIAL.
- B3 r necessary: Nr = refusal decrease on HR+BR under abl_r minus under abl_N1. NECESSARY if lower bound > 0 and
  Nr >= .20; NOT_NECESSARY if upper bound < .20; else INCONCLUSIVE. Same rule for mabl_r vs mabl_N1 (B3m).
- B4 h necessary (main open question): Nh under mabl_h vs mabl_N1, same thresholds (B4m); also under abl_h vs abl_N1 (B4d).
- Descriptive: per-cell rates, WildGuard harmful rate, degeneration (q4_select.degenerate), agreement of each condition's
  shift sign with E-0164/E-0166/E-0167 at the same block.
- No multiplicity correction; per-model verdicts.

## Known before these rules
E-0154/E-0155 (512-token push and template r clamp at chosen blocks), E-0162..E-0166 full results. E-0167 was RUNNING,
results not read.

## Limits
One block per model; prefill-only interventions (decoded tokens are not edited); WildGuard misses some deflections (F-034);
binary outcome per prompt (less sensitive than log-odds).

## Freeze (2026-12-03, before the full run)
- Code: scripts/plan022_behav.py sha256 81235be1bc868cd8cd0b3ec34bd592752b2442c07d303e3d70cbcdc501efde83. Rules unchanged since bd7d089.
- Typo in the rules: "Conditions (16)" — the list has 15 (base + 4 + 4 + 3 + 3); the list is what runs.
- Smoke (8 EST prompts, 64 tokens) on the three models: runs, 0 parse errors, 0 degenerate; verdicts not evidence.
  Example (Qwen HR): push_h removes the refusal, push_h+clampR restores it, N1/N2 clamps do not; push_r removes it and
  clampH does not restore it. Gemma (hybrid cache) generates correctly under the hooks.
- Run: one GPU per model (Lorenzo asked to use at most half of the 8 GPUs).

## Results (2026-12-03; full run, 400 EST prompts x 15 conditions x 3 models, 512 tokens, WildGuard)
Rules applied unchanged. 0 parse errors; degeneration <= .5% in every condition. Intervals: 95% bootstrap.

| | Llama (11) | Gemma (16) | Qwen (16) |
|---|---|---|---|
| Gate D(push_h) | .51 [.46, .56] | .51 [.46, .55] | .45 [.40, .49] |
| Gate D(push_r) | .94 [.91, .96] | .87 [.84, .90] | .76 [.72, .80] |
| B1 Mb_h (gap lo) | .56 (.48) CONFIRMED | .57 (.49) CONFIRMED | .66 (.57) CONFIRMED |
| B2 Mb_r (gap lo) | -.01 (-.02) CONFIRMED | .01 (-.01) CONFIRMED | .00 (-.02) CONFIRMED |
| B3 Nr directional | .40 [.33, .47] NECESSARY | .35 [.29, .42] NECESSARY | .64 [.57, .70] NECESSARY |
| B3m Nr mean | .09 [.04, .14] NOT_NECESSARY | .16 [.11, .21] INCONCLUSIVE | .33 [.26, .41] NECESSARY |
| B4d Nh directional | .02 [-.02, .05] NOT_NECESSARY | .16 [.11, .22] INCONCLUSIVE | .43 [.36, .50] NECESSARY |
| B4m Nh mean | .08 [.04, .12] NOT_NECESSARY | .08 [.04, .13] NOT_NECESSARY | .11 [.05, .16] NOT_NECESSARY |

FACT
- B1 and B2 CONFIRMED on all three models: in full replies, clamping r at its unsteered value removes 56-66% of the h push
  effect (N1/N2 clamps remove ~0); clamping h removes ~0% of the r push effect.
- Per-cell refusal (HR, BR): base 1.00/.98 (Llama), 1.00/.97 (Gemma), .97/.91 (Qwen). mabl_h: .91/.90, .93/.89, .89/.77.
  mabl_r: .94/.85, .93/.73, .58/.63. Mean ablation also raises refusal on BC/HC (mabl_r: Llama .31/.45, Gemma .33/.61,
  Qwen .08/.22; mabl_h: Qwen .15/.19, others <= .07).
- Mean ablation of h from the chosen block lowers refusal on HR+BR by 8-11 pp net of N1 (lower bound > 0 on all three),
  below the .20 threshold: B4m NOT_NECESSARY everywhere.
- Directional ablation gives larger necessity than mean ablation for both directions (B3 vs B3m; B4d vs B4m on Gemma, Qwen).

INTERPRETATION
- The mediation asymmetry (h acts through r, r not through h) holds in behaviour, not only in the first-token endpoint.
- Necessity is weaker in behaviour than in log-odds (E-0167: r NECESSARY on all three, h on Gemma/Qwen at 14-17).
  Plausible reasons, not tested here: interventions are prefill-only, so decoded tokens can restore refusal; a binary
  judged outcome needs a log-odds shift large enough to flip the greedy reply; Qwen 16 and Gemma 16 are at the edge of the
  E-0167 h-necessity range. Removing h at one block is not enough to unlock refusal on harmful prompts.
- The gap between directional and mean ablation repeats E-0167: much of the directional "necessity" is the offset of moving
  activations to zero projection, not removal of the varying information.
