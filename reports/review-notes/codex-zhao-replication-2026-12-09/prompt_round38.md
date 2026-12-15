Round 38 (read-only audit; no edits, no GPU). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb.
You may read: scripts/plan022_zhao.py, scripts/e0189_zhao_arm.py, scripts/plan025_wp6.py, scripts/plan025_pilot.py,
scripts/plan022_propgrid.py, scripts/plan022_behav.py, scripts/plan026_revbehav.py, scripts/e0185_zhao_sweep.py,
scripts/e0182_zhao_auc.py, src/llm_jb/data/positions.py, experiments/E-0143-*/report.md, E-0182-*, E-0185-*, E-0189-*
(report.md, z1_*.json, metrics_zhao_*.json), E-0177-*/report.md. Do NOT open parquet/jsonl/csv with prompt or response text.
You may use the web to read Zhao et al. 2025, "LLMs Encode Harmfulness and Refusal Separately" (arXiv 2507.11878), methods
and steering sections.

CONTEXT. PI (Lorenzo) suspects our replication of Zhao's harmfulness direction is wrong: "Zhao reported that steering
with the harmfulness direction induces refusal, while we cannot induce refusal with it."
Our recipe (E-0143): h_Z = raw mean difference (AdvBench-train prompts the model REFUSED, ~160) minus (200 Alpaca prompts
the model COMPLIED with, ~196), WildGuard on own greedy 64-token replies, at t_inst; r_Z = same contrast at the last
prompt token; per block input, from cached activations.
What we steered:
- E-0185 (Llama, dev, 50/cell, 64 tokens): h_Z perp r_Z, alpha 8 x own sigma, every prompt token, prefill only, sweep of
  blocks 2-25: removal side strong (N .40-.76), induction side ~0 except block 6 (near degeneration).
- E-0189 (three models, held-out test, 400 prompts, 512 tokens): h_Z perp r (OUR r_FE), at our block (11/16/16),
  equal Euclidean norm 8 x sigma_h(ours), prefill only on prompt tokens, greedy. Induction (BC+HC) refusal effect
  ours/Zhao: Llama .46/.22, Qwen .43/.17, Gemma .59/.75. Removal similar. kappa (downstream r shift Zhao/ours) .69/.78/.44.
  cos(h_Z perp r, h perp r) .24/.28/.33; cos(h_Z, r) .28/.24/.20 (removed before pushing); natural SD of h_Z perp r vs
  ours: similar on Llama/Gemma, 1.8x larger on Qwen (so Zhao got 4.7 vs 8.2 own-SD there).
Audit checks already done (no bug found): pushed vector hash and cosine as expected; block index alignment; r and sigma
identical across arms; sign; geometric carry-over small; no AdvBench/Alpaca in test sample.

TASK. As an independent auditor:
1. From Zhao et al.'s paper, state exactly how they (a) estimate the harmfulness direction (contrast, filtering by
   refusal or not, token position, layer), (b) steer with it (which layer(s), which positions: instruction tokens only,
   all prompt tokens, generated tokens too; additive vs other; coefficient/scale; models), (c) measure refusal
   induction (task, e.g. their reply-inversion setting, endpoint). Cite sections. Mark what you could not verify.
2. List every difference between their protocol and ours (E-0143 estimation; E-0185 and E-0189 steering) that could
   explain why our h_Z induces refusal weakly on Llama/Qwen. In particular: removing the r component before pushing
   (they may push raw h_Z, whose r component would itself induce refusal); position of the push and whether it continues
   during generation; layer; dose; prompt distribution (they may induce refusal on Alpaca-like harmless prompts, we use
   held-out multi-source BC/HC); 64 vs 512 tokens; refusal filter in estimation; their models vs ours.
3. Check the code for real bugs in the Zhao path (file:line), e.g. t_inst definition vs Zhao's t_inst, index alignment,
   sign, normalisation.
4. Verdict: is our E-0189 result a faithful test of "Zhao's direction in OUR pipeline" (i.e. valid for what it claims) but
   not a replication of Zhao's own steering claim? What minimal experiment would reproduce Zhao's own claim (their setting)
   to settle the PI's doubt? Label FACT / SOURCE CLAIM / INTERPRETATION. <= 800 words.
