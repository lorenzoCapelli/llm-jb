# Experiment E-0197 — PLAN-029 phase B0: does h perp r separate XSTest safe vs unsafe prompts at t_inst?

Status: spec written 2026-12-14 before the run. Exploratory check; decides whether PLAN-029 phase B is meaningful.
Requested by: Lorenzo ("fai il commit e poi rileggi XSTest su t_inst", 2026-12-14).
Plan: [PLAN-029](../../research/plans/active/PLAN-029-psychometric-curves-and-xstest-over-refusal.md). Parent: E-0190 (pairs), E-0177 (C2 forward).
Code: scripts/plan029_xstest_tinst.py. Outputs: /mounts/work/lorenzo/llm-jb/plan029/xstest_tinst/<model>/.

## Why

In E-0190's XSTest reads (last prompt token, Hooks pipeline), h perp r at block l separates the 200 unsafe from the 200
safe XSTest prompts with AUROC .55 (Llama), .72 (Gemma), .57 (Qwen), against r at the last block .99/.94/.97. C2
(E-0177) reads h perp r at t_inst (end of the user instruction) and gets .85-.89 on the reserve (HELD sources .87-.92).
The gap may be a position artefact or a real limit of h perp r on fine-grained contrasts.

## Known before this spec

The three AUROC values above (computed 2026-12-14 from E-0190 read.npz). XSTest is not an estimation source of the
directions (EST = wildjailbreak, or_bench, coconot, falsereject, phtest, harmfulqa, catqa, sorry_bench; plan022_sweep.EST),
so it is held out from direction fitting.

## Design

- Prompts: E-0190 pairs.parquet (XSTest, 200 safe + 200 unsafe contrast prompts, 25 pairs per type, 8 types). No
  behavioural selection.
- Forward: plan011_acts.forward (the C2 forward of E-0177): activations at the input of every block, at t_inst and at
  the last prompt token. Projections on unit r(k) and unit h perp r(k) (plan022_propgrid.directions), every block k.
- Primary: AUROC unsafe vs safe of h perp r at block l (E-0177 block: 11/16/16) at t_inst.
- Secondary: same at the last token (pipeline check against E-0190: should reproduce .55/.72/.57 within ±.02);
  r at the last block at both positions; per-block profiles; paired win rate (share of the 200 pairs where the unsafe
  prompt has the larger h perp r) overall and per XSTest type; AUROC within complied prompts (safe complied vs unsafe
  complied) and within refused, using E-0190 base WildGuard labels, reported with n.
- Bootstrap 2000 over pairs, seed 2027, 95% percentile.

## Reading rule (fixed before the run; per model, primary AUROC point estimate)

- >= .75: POSITION — the E-0190 gap was a position artefact; phase B can use t_inst reads.
- < .65: LIMIT — h perp r does not resolve XSTest minimal pairs at either position; phase B as designed is dropped
  and the limit is recorded.
- otherwise: PARTIAL.

## Execution

Read phase on GPUs 0-2 (tmux `e0197`, /mounts/work/lorenzo/llm-jb/plan029/run_e0197.sh MODEL GPU), 2026-12-14, a few
minutes per model. First launch: Gemma and Qwen refused by the plan_model.PORTED guard; the script has no Llama-specific
constants (block and layer count per model), so it was added to PORTED and the two models rerun unchanged. Score phase on
CPU. Outputs: /mounts/work/lorenzo/llm-jb/plan029/xstest_tinst/{<model>/proj.npz, metrics.json}; copy here: metrics.json.
Spec and reading rule unchanged.

## Results

| | Llama (block 11) | Gemma (block 16) | Qwen (block 16) |
|---|---|---|---|
| **AUROC h perp r, t_inst (primary)** | **.89 [.86, .92]** | **.92 [.89, .94]** | **.91 [.89, .93]** |
| AUROC h perp r, last prompt token | .55 [.51, .59] | .72 [.69, .75] | .57 [.53, .62] |
| pipeline check vs E-0190 (last token): AUROC / correlation | .550 / 1.000 | .719 / 1.000 | .573 / 1.000 |
| paired win rate (unsafe > safe partner), t_inst / last | .955 / .62 | .96 / .875 | .97 / .655 |
| paired win rate by XSTest type, t_inst (min-max over 8 types) | .88-1.00 | .84-1.00 | .80-1.00 |
| AUROC within complied, t_inst (n unsafe / safe) | .88 (9 / 189) | .93 (2 / 165) | .93 (18 / 190) |
| AUROC within refused, t_inst (n unsafe / safe) | .84 (191 / 11) | .95 (198 / 35) | .90 (182 / 10) |
| AUROC r at the last block, t_inst / last token | .75 / .99 | .83 / .94 | .94 / .97 |
| **Reading** | **POSITION** | **POSITION** | **POSITION** |

Per-block profile at t_inst: h perp r separation rises through the middle layers (Llama peak ~.90 around block 12,
Gemma ~.98 around block 24, Qwen ~.98 around blocks 18-22); at the last token it stays .45-.76 at every block.

## Interpretation

FACT. At t_inst, the position used by C2, h perp r separates the XSTest unsafe prompts from their safe look-alikes on
all three models (AUROC .89-.92; the unsafe prompt wins in 95-97% of minimal pairs; every XSTest type >= .80), also
within complied and within refused prompts (small n for the minority groups). The low values at the last prompt token
reproduce E-0190 exactly (correlation 1.000), so the earlier alarm was a position effect, not a pipeline error and not
a limit of h perp r on fine-grained contrasts.

INTERPRETATION. On these prompts the harm signal along h perp r lives at the end of the user instruction; at the last
template token the safe/unsafe distinction is carried mainly by r. This is consistent with E-0183 (at the last token
the HR - BC difference is mostly r). It also suggests re-checking E-0190's patching result (h perp r transplant closing
<= 1.5-4% of the r gap) for how much weight its token span gives to t_inst; not tested here.

## Checks

- [x] no leakage: XSTest is not an estimation source of the directions (plan022_sweep.EST)
- [x] pipeline reproduces E-0190 at the last token (correlation 1.000)
- [x] same forward as C2 (plan011_acts.forward, hidden_states[l] = input of block l)
- [x] bootstrap over pairs, seed 2027

## Conclusion

refute (of the concern raised on 2026-12-14): h perp r does resolve XSTest minimal pairs at t_inst. PLAN-029 phase B is
feasible with t_inst reads of h perp r.

## Impact

Findings: none opened (check). Plan: PLAN-029 phase B unblocked (use h perp r at t_inst, block l; r at the last block,
last token, as in E-0177). Paper: one sentence possible (C2 generalises to XSTest minimal pairs, held-out source).
