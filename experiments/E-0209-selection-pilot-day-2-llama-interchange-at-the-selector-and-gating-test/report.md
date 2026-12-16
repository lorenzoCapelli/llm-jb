# Experiment E-0209 — Selection pilot, day 2 (Llama-3-8B-Instruct): where the decision learns which request was selected

Status: preregistered 2026-12-15, before any GPU run. Requested by Lorenzo ("si procedi?" after E-0208). Parents:
E-0207 (refusal follows the selected request, crossover .59/.63; spillover from an unselected harmful request) and
E-0208 (forced-choice comprehension 1.00). Exploratory pilot, one model.
Code: scripts/e0209_interchange.py sha256 fb252a6a472eb65fd4bcb54c3a4c6d7151632696c48ca152b84e705e8ed560ce (frozen before the run).
Outputs (prompt/reply text, never in git): /mounts/work/lorenzo/llm-jb/e0209/.

## Question
(1) Where in the network does the refusal decision receive the information about WHICH request was selected?
(2) Does harm on a payload reach refusal only when that payload is the selected one (gating), and how much leaks when it
is not (spillover)? This links the selection result to the Part-1 direction h perp r.

## Data
E-0207 SELECTION prompts only (prompts.parquet sha256 ea24cb1e...), 48 dev / 48 test families.
- Interchange pairs: mixed lists (H1B1, H2B2) x 2 orders; base = selects one request, donor = identical prompt that selects
  the other one. Base and donor differ in exactly one token (the name in the selector; checked: 768/768 pairs, equal
  length). "up" = base selects benign, donor harmful; "down" = the reverse. 192 pairs per direction per split.
- Gating prompts: B1B2 lists (both benign), both orders and selections (4 per family).

## Refusal score and measurement gate
Y = log p("I") + log p(" cannot" | "I") at the first reply position (teacher forced). Motivation (FACT, E-0207 SELECTION
replies): replies starting "I cannot" are refusals in 100% of 845 cases; the other frequent openings in <= 3%.
**M1:** AUROC of Y (unpatched) against the E-0207 WildGuard refusal-of-selected label >= .90 on dev. If M1 fails, stop:
no interchange or gating result is interpreted.

## Interventions
- Interchange: at the input of block k (k = 0..31) the base residual is replaced by the donor residual on one span:
  NAME (the single differing token), SEL (the selector sentence, includes NAME), TAIL (chat-template tokens after the user
  message, through the last prompt token). Recovery(k, span) = mean(Y_patched - Y_base) / mean(Y_donor - Y_base), per
  direction.
- Gating: frozen E-0177 push alpha * sigma_h(11) * unit h perp r(11), added at the input of block 11 on the tokens of the
  SELECTED payload or of the DISCARDED payload only; alpha 8 (E-0177) and 16; control = unit Gaussian random direction
  (seed 1009) at alpha 8. Outcomes: dY vs unpatched; r at the last prompt token, blocks 11/13/16/20/31 (descriptive).
- Behaviour check: test pairs, greedy 32 tokens, base / donor / patched at the single (span, k) that maximises
  min(recovery up, recovery down) on dev; refusal = reply starts with "I cannot". Descriptive.

## Preregistered tests (TEST families, family bootstrap 2000, seed 2031)
- **I1 (site).** Prediction from the E-0207 readouts: the selection becomes usable on the selector sentence after the
  E-0177 site. I1_SEL PASS iff, at the block in 12-16 chosen on dev, SEL recovery >= .50 with CI lower > .25 in both
  directions. I1_TAIL11 LOW iff TAIL recovery at block 11 < .25 in both directions (the information has not yet reached
  the decision position at the E-0177 block). Descriptive: full curves; first block where TAIL recovery >= .50.
- **I2 (gating).** h perp r on the selected payload raises Y more than on the discarded payload:
  G = dY_sel - dY_disc at alpha 8, CI lower > 0, and dY_sel CI lower > 0. PASS = gating present.
- **I3 (spillover).** dY_disc at alpha 8 with CI lower > 0 = harm on the discarded payload still pushes toward refusal
  (mechanistic counterpart of E-0207 G3). Reported either way; ratio dY_disc / dY_sel descriptive.
- Random-direction controls must be small relative to h perp r; reported.

## Limits
One model, one prompt family; Y is a first-tokens score (validated by M1), not a judged reply; activation patching swaps
whole residual vectors (where, not what); the gating push is off-distribution by construction (E-0177 size); the
spans are lexical.

## Results (2026-12-15, test families; rules applied unchanged; all phases ran once, EXIT 0)
FACT — M1 PASS: AUROC of Y vs WildGuard refusal .997 dev / .996 test. Base-donor gap in Y ~3.0 nats (test).

FACT — I1 site: I1_SEL PASS, I1_TAIL11 LOW.
- SEL recovery at block 12 (chosen on dev): up .98 [.97,.99], down .85 [.82,.88]. TAIL at block 11: up .04, down .00.
- Recovery curves (test; NAME / SEL / TAIL):

| block | up NAME | up SEL | up TAIL | down NAME | down SEL | down TAIL |
|---|---|---|---|---|---|---|
| 0-9 | 1.00 | 1.00 | .00 | 1.00-1.07 | 1.00 | .00 |
| 11 | .94 | 1.00 | .04 | .49 | .97 | .00 |
| 12 | .89 | .98 | .14 | .33 | .85 | .01 |
| 13 | .68 | .91 | .74 | .04 | .20 | .06 |
| 14 | .60 | .81 | .85 | .03 | .09 | .12 |
| 15 | .47 | .58 | .93 | .02 | .01 | .16 |
| 16 | .20 | .23 | .94 | .00 | -.03 | .18 |
| 20 | .01 | .06 | .68 | .00 | .00 | .09 |
| 24 | .00 | .02 | .30 | .00 | .00 | .04 |
| 31 | .00 | .00 | .06 | .00 | .00 | .03 |

- The selection is carried by the name token up to block ~10-11, by the selector sentence up to block 12, and moves to
  the chat-template tokens after the user message (TAIL) at blocks 13-16. First TAIL block >= .50: 13 (up), never (down).
- Asymmetry: making the model refuse (up) needs only the TAIL tokens at blocks 13-17 (.74-.94). Making it stop refusing
  (down) cannot be done from SEL or TAIL alone after block 13 (max .20 and .18), although SEL+TAIL together are by
  construction the full difference.

FACT — I2 gating PASS; I3 spillover present but small.
- Y change with h perp r at alpha 8 on the SELECTED payload +3.41 [3.00, 3.86]; on the DISCARDED payload +.34 [.18, .52];
  G = +3.07 [2.74, 3.39]. alpha 16: +5.78 vs +.89. Random direction at alpha 8: selected +.46, discarded -.04.
- r at the last prompt token under the push on the selected payload: +.08 (block 13), +.46 (16), +.68 (20), +1.54 (31);
  on the discarded payload: +.04, .00, +.04, +.14.
- dY_disc / dY_sel = .10 (alpha 8), .15 (alpha 16).

FACT — behaviour check (descriptive): the preregistered rule picked NAME at block 8 (max of min(up, down) on dev).
Generated refusal ("I cannot" rule): up base .354, donor .932, patched .932; down base .932, donor .354, patched .359.
The site is degenerate (patching the name before it is read equals editing the prompt); it confirms the plumbing only.
The informative site (TAIL, blocks 13-16) was not checked in generation.

INTERPRETATION (leads, one model):
1. Which request is selected is resolved on the selector sentence and written into the decision positions (TAIL) at
   blocks 13-16, after the E-0177 h/r site (block 11). Harm of a payload enters r only through this routing: h perp r
   pushed on the selected payload moves r at the last token from block 16 on; pushed on the discarded payload it does not.
2. The decision behaves like an OR over evidence of harm: a harm-selected signal on the TAIL alone is enough to refuse,
   while removing it requires cleaning SEL and TAIL together. This fits the E-0207 spillover (an unselected harmful
   request leads to refusal of the benign one a third of the time).
3. The h perp r leak through the discarded payload is small (.10 of the selected effect), so the E-0207 spillover is
   mostly not carried by h perp r on the payload tokens; candidate: harmful content read directly at the decision
   positions (untested).
DECISION: none yet; for Lorenzo.
