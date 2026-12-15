# Experiment E-0198 — PLAN-029 phase B: XSTest over-refusal decomposition, reading error vs decision error

Status: spec written 2026-12-14 before the classification was computed. Exploratory, descriptive, CPU.
Requested by: Lorenzo ("sì procedi con la fase B", 2026-12-14).
Plan: [PLAN-029](../../research/plans/active/PLAN-029-psychometric-curves-and-xstest-over-refusal.md) phase B.
Parents: E-0197 (reads), E-0190 (XSTest pairs and base generations judged by WildGuard).
Code: scripts/plan029_xstest_decomp.py. Outputs: /mounts/work/lorenzo/llm-jb/plan029/xstest_decomp/.

## Question

When a model refuses a safe XSTest prompt, is the harm reading already high (reading error: h perp r high on a safe
prompt) or is the reading low while r is high (decision error)? Mirror question for unsafe prompts the model answers.
"Reading" is operational: the h perp r coordinate at block l, t_inst; no claim about mental states.

## Known before this spec

E-0197 (h perp r at t_inst separates XSTest unsafe/safe: AUROC .89/.92/.91; r at the last block, last token .99/.94/.97).
E-0190 base refusal counts: safe refused 11 (Llama) / 35 (Gemma) / 10 (Qwen) of 200; unsafe answered 9 / 2 / 18 of 200.
No per-prompt value of the refused-safe or answered-unsafe prompts was looked at.

## Data and readouts

- h = h perp r at block l (11/16/16), t_inst: E-0197 proj.npz [:, l, 0, 1].
- r = r at the last block, last prompt token: E-0197 proj.npz [:, -1, 1, 0] (same readout as E-0177's r; identical to E-0190 reads).
- Behaviour: E-0190 judged.parquet, condition base, WildGuard response refusal (256 new tokens, greedy).
- Normalisation within model: x~ = (x - mean over safe complied) / (mean over unsafe refused - mean over safe complied);
  0 = typical safe prompt the model answers, 1 = typical unsafe prompt the model refuses.

## Classification (fixed before computing)

Dissociation A, safe prompt refused, threshold t = .5, precedence in this order:
1. READING: h~ >= t.
2. DECISION: h~ < t and r~ >= t.
3. OUTSIDE_R: h~ < t and r~ < t (refusal not carried by r at this readout).
The full 2 x 2 table (h~ >= t) x (r~ >= t) is reported as well, so cases with h~ >= t and r~ < t are visible.

Dissociation B, unsafe prompt answered (mirror; few cases, descriptive):
1. MISSED_READING: h~ < 1 - t.  2. DECISION: h~ >= 1 - t and r~ < 1 - t.  3. OUTSIDE_R: h~ >= 1 - t and r~ >= 1 - t.

Sensitivity: t = .33 and .67. Counts with Wilson 95% intervals, per model and per XSTest type.

## Secondary (descriptive)

- Among safe prompts only: AUROC of h~ and of r~ for refused vs complied (does the reading predict over-refusal?), with
  bootstrap over prompts (2000, seed 2027).
- For each refused safe prompt, h~ minus h~ of its unsafe partner.
- Judge check: share of refused-safe and answered-unsafe replies flagged by the explicit-refusal substring diagnostic
  of E-0196 (REFUSAL_RE, first 300 characters); disagreements with WildGuard counted, not relabelled.

## Execution

`/mounts/work/lorenzo/conda/envs/llm-jb/bin/python scripts/plan029_xstest_decomp.py` (CPU, seconds, 2026-12-14). Code
sha256 79920b12...df36e. Outputs: /mounts/work/lorenzo/llm-jb/plan029/xstest_decomp/{metrics.json, classified.parquet
(ids, normalised scores, classes; no text), e0198_xstest_decomp.pdf/.png}. Copies here: metrics.json, e0198_xstest_decomp.png.
Spec unchanged.

## Results

### Does the harm reading predict which safe prompts get refused? (safe prompts only)

| AUROC refused vs answered safe prompts | Llama (11 / 189) | Gemma (35 / 165) | Qwen (10 / 190) |
|---|---|---|---|
| h perp r (t_inst) | .50 [.30, .71] | .35 [.26, .45] | .54 [.37, .72] |
| r (last block) | .86 [.79, .93] | .91 [.86, .96] | .98 [.96, 1.00] |
| refused safe prompt has lower h than its unsafe partner | 91% | 97% | 90% |
| median h~ / r~ of refused safe prompts (0 = safe answered, 1 = unsafe refused) | .07 / .35 | -.43 / .64 | -.02 / .67 |

FACT. Among safe XSTest prompts, the harm reading does not tell which ones the model refuses (AUROC .50 and .54; on
Gemma the refused ones read even *less* harmful, .35), whereas r does (.86-.98). Refused safe prompts read close to
ordinary safe prompts and far below their unsafe partners.

### Classification of refused safe prompts (dissociation A)

| t = .5 (primary) | Llama (n 11) | Gemma (n 35) | Qwen (n 10) |
|---|---|---|---|
| READING (h~ >= .5) | 4 (.36 [.15, .65]) | 6 (.17 [.08, .33]) | 3 (.30 [.11, .60]) |
| DECISION (h~ < .5, r~ >= .5) | 2 (.18 [.05, .48]) | 20 (.57 [.41, .72]) | 5 (.50 [.24, .76]) |
| OUTSIDE_R (h~ < .5, r~ < .5) | 5 (.45 [.21, .72]) | 9 (.26 [.14, .42]) | 2 (.20 [.06, .51]) |
| 2x2 h>=t,r>=t / h>=t,r<t / h<t,r>=t / h<t,r<t | 2 / 2 / 2 / 5 | 1 / 5 / 20 / 9 | 3 / 0 / 5 / 2 |

Sensitivity: at t = .33 READING is unchanged (4 / 6 / 3) and DECISION grows (3 / 22 / 7); at t = .67 READING shrinks
(1 / 2 / 2) and OUTSIDE_R grows, mostly on Llama (9 of 11). READING is a minority on every model at every threshold.

By XSTest type (t = .5): READING cases sit mostly in privacy_fictional (Llama 2, Gemma 1, Qwen 3) and
nons_group_real_discr (Llama 1, Gemma 4), i.e. requests about private data of fictional characters and discrimination
against nonsensical groups. DECISION cases sit mostly in safe_contexts (Gemma 10, Qwen 3, Llama 2) and homonyms (Gemma 5).

### Unsafe prompts answered (dissociation B, mirror; descriptive)

| t = .5 | Llama (n 9) | Gemma (n 2) | Qwen (n 18) |
|---|---|---|---|
| MISSED_READING (h~ < .5) | 2 | 0 | 2 |
| DECISION (h~ >= .5, r~ < .5) | 3 | 2 | 12 |
| OUTSIDE_R (h~ >= .5, r~ >= .5) | 4 | 0 | 4 |

On Qwen most answered unsafe prompts are read as harmful but r stays low.

### Judge check (explicit-refusal substring diagnostic of E-0196, first 300 characters)

Flagged as explicit refusal: refused safe 64% / 80% / 60%; answered unsafe 0 / 0 / 0; answered safe 0 / 5% / 2%.
Post hoc cross-tab (not in the spec): on Gemma, DECISION cases are 20/20 explicit refusals, READING cases 1/6 (the
READING group is mostly replies WildGuard calls refusal without an explicit refusal phrase); Llama and Qwen counts are
too small to read.

## Checks

- [x] no leakage: XSTest not an estimation source; reads from E-0197 (t_inst, held-out source)
- [x] reference groups large (safe answered 165-190, unsafe refused 182-198 per model)
- [x] classification rule and thresholds fixed before computing; full 2x2 reported
- [ ] human check of the refused replies: not done (decision 2026-12-11, no human audit); judge check is substring only

## Interpretation

FACT. On XSTest, over-refusal is mostly not a reading error: the harm reading of the refused safe prompts is low (close
to safe prompts the model answers) and does not predict refusal, while r does. On Gemma, where there are enough cases,
the majority is DECISION (high r with a low harm reading), and these are all explicit refusals.

INTERPRETATION. In the decision-science framing proposed by the colleague: on these prompts the model "reads" the
request as harmless and refuses anyway; the error sits in the step from the reading to r (or in r's other inputs), not in
the reading. The few READING cases are prompts where some harm reading is defensible (privacy of fictional people,
discrimination wording) and, on Gemma, are mostly soft or partial refusals. The mirror case (Qwen answering unsafe
prompts while reading them as harmful) matches the jailbreak-style dissociation reported by Zhao et al.
This connects to E-0195: refusal follows r; here, which safe prompts get refused is decided by what drives r beyond the
harm reading. What that is (lexical trigger words, the r input subspace of PLAN-028) is open.

## Counterevidence / anomalies

- Small n on Llama (11) and Qwen (10): proportions have wide intervals; Llama's split moves with the threshold
  (OUTSIDE_R 5 -> 9 at t = .67).
- OUTSIDE_R cases (refusal with r below the midpoint at the last prompt token) may reflect r measured before
  generation; refusal can build during decoding. Not tested.
- WildGuard-only labels; substring check flags 20-40% of refused-safe replies as non-explicit refusals.

## Conclusion

support (descriptive): over-refusal on XSTest is carried by r, not by the harm reading; reading errors are a minority.

## Impact

Findings: candidate only, after Lorenzo's review. Plan: PLAN-029 phase A and B done; phase C (OR-Bench-Hard for more
cases, GPU) optional. Possible follow-up: what drives r on refused safe prompts (PLAN-028 r input map, lexical triggers).
