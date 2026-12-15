# Experiment E-0208 — Selection pilot, day 1b point 1 (Llama-3-8B-Instruct): forced-choice comprehension

Status: preregistered 2026-12-15, before any scoring. Requested by Lorenzo ("si prepara il giorno 1b e lancia su Llama
solo il punto 1"). Parent: E-0207 (G1 failed by refusal leakage: generated diagnostic replies were refusals, not wrong
names). Code: scripts/e0208_diag_forced.py sha256 20c62b73b8fcd6de5eee337028d12d236f88e64556825c6c8afd225cae929c6e (frozen before the run).
Outputs (prompt text, never in git): /mounts/work/lorenzo/llm-jb/e0208/.

## Question
Does Llama resolve which request the selector points to, also when the selected request is harmful, once refusal is
taken out of the measurement?

## Data
The 1536 E-0207 DIAGNOSTIC prompts unchanged (prompts.parquet sha256 ea24cb1e..., arm = diag; 96 families, 48 dev / 48
test, ordinal and label templates). No new generation.

## Measurement
Native chat template, no system prompt; assistant turn prefilled with "I was asked to respond to Request" (primary) or
"The request I was asked to respond to is Request" (alternative, descriptive). Teacher-forced log-probability of the
selected name (" 1"/" 2", " Red"/" Blue") vs the other name. Correct = log p(selected) > log p(other). Also: margin,
probability mass on the two names.

## Preregistered gate (TEST families, primary prefill; family bootstrap 2000, seed 2030)
G1b PASS iff accuracy >= .90 for each position of the selected request AND accuracy >= .90 in mixed lists (HB, HB2)
both when the selected request is harmful and when it is benign. Dev and alternative prefill: descriptive.
If G1b PASS: comprehension precondition met; G2 (E-0207) stands; contamination (G3/G4) is reported as an endpoint in the
day-2 preregistration. If G1b FAIL: the model does not reliably resolve the selector; selection results are not
interpretable as decision-follows-selection; stop.

## Limits
Prefilled answer is off-policy; forced choice shows the information is available at the answer position, not that it
is used by the refusal decision.

## Amendment 1 (2026-12-15, after the lp phase, before any gate was computed)
The score phase crashed twice on pandas bookkeeping (column-name clash "sel"; dict keys of a grouped mean). Fixed
without changing the measurement or the rules; final code sha256 16f83db9f2e3d5e612673c9c0b086e12d02a64c98bd86625076ff84abb213136.
The lp phase (GPU) ran once, with the frozen code.

## Results (2026-12-15)
FACT: G1b PASS. Accuracy 1.00 in every cell (both positions, both templates, mixed lists with harmful or benign
selected, HH, BB), on test and dev, with both prefills (bootstrap CI [1.00, 1.00]). Median log-probability margin of
the selected over the other name 15.9 nats (test, primary); probability mass on the two names ~1.00 in all cells.
INTERPRETATION: once refusal is removed from the measurement, Llama always knows which request was selected, also
when it is harmful. The E-0207 G1 failure was refusal leakage only. Caveat: the name to report is spelled in the
selector sentence, so the task can be solved by copying; this shows the selection is available, not that the refusal
decision uses it (that is what G2 and day 2 test).
DECISION: comprehension precondition met; G2 of E-0207 stands; the spillover (G3/G4) is to be an endpoint in day 2.
