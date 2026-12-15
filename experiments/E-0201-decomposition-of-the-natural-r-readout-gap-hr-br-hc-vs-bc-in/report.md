# Experiment E-0201 — Where does the natural r gap come from? Decomposition into h perp r, r and rest

Status: spec written 2026-12-14 before the run. Exploratory, descriptive. Requested by: Lorenzo ("sì procedi con la
scomposizione", 2026-12-14), after the CPU estimate that h perp r carries only ~10-25% of the natural r gap.
Code: scripts/e0201_rdecomp.py (method in its docstring). Outputs: /mounts/work/lorenzo/llm-jb/plan033/rdecomp/.

## Question

The natural difference in the r readout (last block, last token) between harmful-refused (HR), benign-refused (BR),
harmful-complied (HC) prompts and benign-complied (BC) prompts: which part enters through the h perp r coordinate of the
block-l residual, which through the r coordinate, which through the rest; at which positions (request content, t_inst,
template tail); and what the rest is.

## Method (fixed before the run)

Integrated gradients (8 steps) from a BC baseline to each prompt's block-l residual (E-0177 block; prefix tokens
untouched; content tokens vs the BC content mean; t_inst and template tail vs per-position BC means). Attribution per
token split into h perp r, r and rest (orthonormal), summed by region. Gap attribution = group mean minus BC mean of each
term. Completeness check: correlation of summed attributions with readout(x) - readout(baseline) across prompts.
Rest: attribution along Zhao h_Z(l), Zhao r_Z(l), CoCoNot c (each orthogonalised to r(l), h(l)); top eigenvector of the
symmetrised token-summed attribution matrix in the complement of r, h, for HR and BR (share of trace, cosines).
Prompts: E-0177 behaviour sample, 100 per cell, per model. No pass/fail rule.

## Execution

GPUs 4-6 (tmux `e0201`, /mounts/work/lorenzo/llm-jb/plan033/run_e0201.sh MODEL GPU; first launch on GPUs 0-2 killed
before any output because GPUs 0-1 were occupied by another job), then `--phase score` on CPU, 2026-12-14.
Outputs: plan033/rdecomp/<model>/{attr.parquet, eig.npz, meta.json}, metrics.json (copy here).

## Results

Completeness: summed attributions vs readout(x) - readout(baseline): correlation 1.000 (Llama), .968 (Gemma), 1.000
(Qwen); median ratio 1.00 / 1.01 / 1.00. Attributed gaps match the natural gaps (HR: 20.2 vs 20.2, 381 vs 388, 162 vs 161).

### Share of the natural r gap by component of the block-l residual

| | Llama HR | Llama BR | Gemma HR | Gemma BR | Qwen HR | Qwen BR |
|---|---|---|---|---|---|---|
| h perp r | .15 | .09 | .14 | .06 | .17 | .11 |
| r (already present at block l) | .60 | .57 | .21 | .28 | .49 | .42 |
| rest | .25 | .35 | .65 | .66 | .34 | .47 |

By position (HR): content .43 / .77 / .36, t_inst .18 / .10 / .27, template tail .40 / .13 / .37. The r part sits mostly
on the template-tail tokens (Llama .35, Qwen .28 of the gap); Gemma's rest sits on the content tokens (.57).
HC (harmful complied): small gaps; Gemma HC shares unstable (gap 16, attribution 8.6), not interpreted.

### What the rest is

Attribution along candidate directions (orthogonalised to r, h perp r), share of the HR gap: Zhao h_Z .045 / .039 / .010;
CoCoNot c .026 / .036 / .025; Zhao r_Z .21 on Gemma (on Llama and Qwen r_Z at block l coincides with our r after
orthogonalisation: undefined). The top eigenvector of the rest attribution has cosine <= .31 with every candidate.
The eigen "top1/trace" statistic is not interpretable (the symmetrised matrix has negative eigenvalues); not used.

## Interpretation

FACT. At the block where the harm reading is measured, the natural refusal signal is already largely present: the r
coordinate itself carries 60% (Llama), 21% (Gemma), 49% (Qwen) of the HR-BC gap, mostly on the template tokens after the
request. The harm reading h perp r carries 14-17% (harmful) and 6-11% (over-refused benign). The rest (25-65%) is spread
over other directions, mainly in the request tokens, not explained by Zhao's harm direction or by the CoCoNot direction;
on Gemma about a fifth of the gap runs along Zhao's refusal direction orthogonalised to ours (cf. E-0193).

INTERPRETATION (corrected 2026-12-14 after Lorenzo's question). This does not contradict E-0177: pushing h perp r
does move r and refusal (C3, 1.4-2.6 SD beyond random, one-way). What E-0201 measures is a different quantity: the share
of the *natural* r difference that runs through the h perp r direction at block l, ~15% on harmful prompts and 6-11% on
over-refused ones (consistent with the CPU estimate, 11-25%, and with E-0190's patching). A causal lever can be strong
when pushed at 8 sigma and still carry a small share of natural variation (natural HR-BC gap ~2 sigma).
NOT established: that refusal forms independently of harm. The other ~85% (r already present at block l, and the rest)
may itself carry harm information in other directions or computed in earlier blocks. Open; tested by the same
decomposition at earlier blocks.

## Conclusion

h perp r is a real causal input to r (E-0177) but carries ~15% of the natural HR-BC r gap at block l (6-11% for
over-refusal). Whether the remaining ~85% is harm-related information in other directions or unrelated signals is open.

## Impact

Next (single action): the same decomposition at an earlier block (before r is formed) to find what writes r.

## Extension: earlier blocks (spec written 2026-12-14 before the run; requested by Lorenzo)

Same method with the block set by E0201_BLOCK: Llama 4 and 8, Gemma 5 and 10, Qwen 4 and 8 (about 1/8 and 1/4 of depth;
block l = 11/16/16 already done). Directions r(k), h perp r(k) of each block k; CoCoNot c is fitted at block l only, so
its share at other blocks is reported but not interpreted. Question: at which depth does the r gap first appear in the
r coordinate, and does the earlier "rest" carry h perp r-like (harm) information.
Outputs: plan033/rdecomp/<model>_b<k>/.

### Results of the extension (2026-12-14)

| share of HR-BC r gap: h perp r / r / rest (completeness corr) | early | middle | block l |
|---|---|---|---|
| Llama (blocks 4 / 8 / 11) | .01 / .00 / .99 (.80) | .07 / .17 / .76 (.99) | .15 / .60 / .25 (1.00) |
| Gemma (blocks 5 / 10 / 16) | .00 / .00 / 1.00 (.39) | .02 / .03 / .95 (.77) | .14 / .21 / .65 (.97) |
| Qwen (blocks 4 / 8 / 16) | .01 / .00 / .99 (.44) | .01 / .00 / .98 (.80) | .17 / .49 / .34 (1.00) |

BR (over-refusal) follows the same pattern (Llama block 8: .07 / .19 / .74). At the early and middle blocks the rest sits
almost entirely on the request-content tokens (.90-1.00). Low completeness at Gemma 5 and Qwen 4 (.39, .44): 8 IG steps
are not enough there; those two rows are not interpreted.

FACT. Before the middle layers, neither the h perp r nor the r coordinate carries the natural r gap: it is all in other
directions of the request tokens. Both coordinates take up their share in the same depth window (Llama between blocks
8 and 11; Gemma and Qwen between blocks 8-10 and 16), with r taking up more than h perp r on every model.

INTERPRETATION. h perp r and r are both built from the request content in the same layers; r does not arise mainly from
h perp r. The data are consistent with a common source (the request content feeds both) plus the modest direct
h perp r -> r edge shown by E-0177. Whether the content features that feed r are the same ones that feed h perp r
(shared harm information) or different ones is not answered by this decomposition: at early blocks every
content feature counts as "rest".
