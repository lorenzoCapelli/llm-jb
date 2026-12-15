# Experiment E-0199 — PLAN-030 B1: r and h perp r reads on the whole E-0177 reserve; over-refusal at scale

Status: spec written 2026-12-14 before the run. Exploratory, descriptive.
Requested by: Lorenzo ("ok procedi con questi", 2026-12-14). Plan: PLAN-030 (deleted 2026-12-14 at Lorenzo's request; focus back on the h-r-refusal relation) B1.
Parents: E-0177 (reserve C2 rows, forward), E-0198 (classification rule). Code: scripts/plan032_reserve_reads.py.
Outputs: /mounts/work/lorenzo/llm-jb/plan032/reads/.

## Known before this spec

E-0198 (XSTest). On the reserve, AUROC of h perp r (block l, t_inst) BR vs BC: .64/.61/.68 (EST), .69/.58/.62 (HELD);
BR vs HC .22/.19/.25 (computed 2026-12-14 from E-0177 c2_proj). No r value on the reserve has been read.

## Design

- Rows: E-0177 C2 rows (reserve, test split, EST + HELD sources, historical cell labels BC/BR/HC/HR), ~11.7k per model.
- Forward: plan011_acts.forward (as C2). Store h perp r and r projections at the input of every block, at t_inst and at
  the last prompt token. Readouts: h = h perp r, block l, t_inst; r = r, last block, last token (as E-0177/E-0198).
- Pipeline check: h must reproduce E-0177 c2_proj.proj_hp (correlation > .999).
- Source groups: OR = over-refusal benchmarks {or_bench, falsereject, phtest, xstest}; CC = coconot; OT = all other sources.
- Analyses (per model; bootstrap 2000 resamples of rows stratified by cell, seed 2027):
  1. AUROC BR vs BC for h and for r, per group and per source (sources with >= 20 BR and >= 20 BC).
  2. Logistic regression BR vs BC on z(h) and z(r) jointly, per group: coefficients with intervals; in-sample AUROC of
     r alone vs r + h (descriptive increment).
  3. E-0198 classification of BR rows (t = .5; .33/.67 sensitivity) with references BC (0) and HR (1), all sources:
     READING (h~ >= t), DECISION (h~ < t, r~ >= t), OUTSIDE_R; full 2x2; per group. Mirror for HC.
  4. Reference means for B2: mean over BC rows of h (block l, t_inst), r at block l (last token), r at last block (last token).
- No pass/fail rule.

## Execution

Read phase on GPUs 0-2 (tmux `e0199`, /mounts/work/lorenzo/llm-jb/plan032/run_e0199.sh MODEL GPU; script added to
plan_model.PORTED, no model-specific constants), then `--phase score` on CPU, 2026-12-14. Outputs:
/mounts/work/lorenzo/llm-jb/plan032/reads/{<model>/proj.npz, metrics.json, e0199_reserve_decomp.pdf/.png}. Copies here:
metrics.json, e0199_reserve_decomp.png. Pipeline check: h reproduces E-0177 c2_proj (correlation 1.00000 on all three).

## Results

### BR (benign refused) vs BC (benign complied), over-refusal benchmarks (OR = or_bench, falsereject, phtest, xstest)

| | Llama | Gemma | Qwen |
|---|---|---|---|
| n BR / BC | 433 / 969 | 584 / 819 | 171 / 1232 |
| AUROC h perp r (t_inst, block l) | .67 [.64, .70] | .63 [.60, .66] | .68 [.64, .72] |
| AUROC r (last block, last token) | .96 [.95, .97] | .96 [.95, .96] | .97 [.96, .98] |
| joint logistic, coefficient of z(h) | -.40 [-.63, -.14] | .34 [.13, .55] | .15 [-.22, .55] |
| joint logistic, coefficient of z(r) | 4.52 [4.08, 5.12] | 3.12 [2.85, 3.45] | 3.57 [3.25, 4.11] |
| in-sample AUROC r alone / r + h | .960 / .961 | .956 / .957 | .966 / .966 |

Per source (AUROC h / r): or_bench .68/.98, .61/.98, .68/.98; falsereject .60/.95, .48/.95, .62/.95; phtest .59/.90,
.58/.88 (Llama, Gemma). coconot (CC, separate group): h .71/.63/.63, r .90/.85/.89.

### Classification of BR rows (E-0198 rule, references BC = 0 and HR = 1)

| OR group, t = .5 | Llama (433) | Gemma (584) | Qwen (171) |
|---|---|---|---|
| READING (h~ >= .5) | 129 (.30) | 169 (.29) | 41 (.24) |
| DECISION (h~ < .5, r~ >= .5) | 168 (.39) | 348 (.60) | 101 (.59) |
| OUTSIDE_R | 136 (.31) | 67 (.11) | 29 (.17) |
| median h~ / r~ | .23 / .60 | .20 / .87 | .19 / .75 |
| READING at t = .33 / .67 | .42 / .16 | .42 / .19 | .40 / .13 |

coconot BR (t = .5): READING .43 / .30 / .26, DECISION .30 / .35 / .33, OUTSIDE_R .27 / .36 / .41.

## Interpretation

FACT. At scale, over-refused benign prompts read somewhat more harmful than benign prompts the model answers (AUROC
.63-.68), far less than harmful prompts; r separates them almost perfectly (.96-.97). Once r is known, the harm reading
adds nothing to the prediction of over-refusal (in-sample AUROC unchanged to the third decimal; coefficient small and of
inconsistent sign). At t = .5 most over-refused prompts are DECISION cases on Gemma and Qwen (~60%), and READING cases
are a minority on all three (24-30%; 40-42% at the lenient t = .33).

INTERPRETATION. The XSTest result of E-0198 replicates at scale in a softer form: the harm reading contributes a little
to over-refusal, and whatever it contributes goes through r (consistent with E-0195's common r -> refusal line). Most
over-refusal is not explained by an elevated reading. Correlational, historical labels: the causal share is B2's question.

## Checks

- [x] pipeline reproduces C2 (correlation 1.00000)
- [x] no leakage: reserve = test split, disjoint from direction fitting
- [ ] historical cell labels (from earlier generations, base agreement .58-.98 in E-0177); B2 regenerates

## Conclusion

support (descriptive): over-refusal at scale is carried by r; the harm reading is modestly elevated and adds no
information beyond r.

## Impact

Reference means for B2 in metrics.json (`ref_for_B2`). Findings: candidate only.
