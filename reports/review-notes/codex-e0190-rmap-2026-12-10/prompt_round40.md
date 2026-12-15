Round 40 (read-only; no edits, no GPU). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb.
You may read: experiments/E-0190-plan-028-r-input-map-first-order-response-of-downstream-r-to/report.md, experiments/E-0190-plan-028-r-input-map-first-order-response-of-downstream-r-to/experiment.yaml, experiments/E-0190-plan-028-r-input-map-first-order-response-of-downstream-r-to/metrics_*.json, experiments/E-0190-plan-028-r-input-map-first-order-response-of-downstream-r-to/inventory_*.json, scripts/e0190_rmap.py,
research/plans/active/PLAN-028-r-input-map.md, research/FINDINGS.md, paper/CLAIMS.md, and report.md / small json of
E-0175..E-0189 if needed for context. Small json/npz-free outputs only. Do NOT open parquet/jsonl/csv files containing
prompt or response text. Ignore other scripts named e0190_* (patch/window/xstest): they belong to a different analysis.

CONTEXT. Three models (Llama-3-8B-Instruct block 11, Gemma-2-9B-it block 16, Qwen2.5-7B-Instruct no-system block 16).
h perp r = harm direction at fixed refusal, orthogonalised to the refusal direction r. E-0177 (frozen confirmation)
showed that pushing h perp r at block l (alpha 8, equal-norm alpha*sigma_h) shifts the last-block r readout beyond
random directions (C3), and that clamping r attenuates h-induced refusal (C4). E-0190 (exploratory, PLAN-028 phase 1)
computes, per prompt, the gradient g_p of the last-block r readout (last prompt token) w.r.t. a push added at block l
on all prompt tokens, predicts the shift of any direction as alpha*sigma_h*g.u (minus the direct geometric term), and
compares with measured shifts from E-0177, E-0184, E-0186 (CoCoNot c/cc), E-0189 (Zhao h_Z) and a new dose grid
(alpha 0.5..16, h and 3 randoms). Smoke checks (finite differences, bf16 vs fp32, batching, reproduction of E-0177)
passed on all models. Results and a post-hoc "alignment with the average gradient" table are in the report.

My reading (to be checked, not trusted):
(a) up to alpha 2 the map is near-exact (ratio 1.05-1.16, per-prompt r .85-.99); at alpha 8 the mean is ~first-order
    on Llama/Qwen (.89/.93), super-linear on Gemma (1.31), per-prompt r .11-.35; saturation at 16 on Llama/Qwen.
(b) randoms and CoCoNot cc have ~0 or negative first-order effect, yet measured shifts at alpha 8-16 are positive:
    a sign-independent ("even") upward component of large pushes; so random/CoCoNot comparators at high dose partly
    measure generic disruption, not the channel.
(c) kappa is ~ alignment with the average gradient; Zhao/h ratio reproduces kappa_lin.
(d) h perp r reaches only 9-15% of the first-order effect of the best r-orthogonal direction (g_bar perp r); g is
    fairly shared across prompts (cos .40-.60).

The PI asks:
1. Evaluate the results: are the method and the numbers sound? Bugs, confounds, sign/units errors, leakage, things the
   smoke checks do not cover (e.g. push on all prompt tokens vs readout at last token, direct term, sigma units,
   gradient of a bf16 model, using the mean gradient, the 'share of best' normalisation, comparing against a gradient
   that is trivially the optimum of the same readout).
2. Which of (a)-(d) are supported, which overstated, which wrong? Rewrite them as FACT / INTERPRETATION / HYPOTHESIS.
3. Is (d) interesting or trivial? (The gradient is by construction the steepest direction for this very readout; is a
   9-15% share large or small in 4096-d? Would g_bar perp r change behaviour, or just r? Is it likely to be an
   adversarial/off-manifold direction?) What controls would make it meaningful?
4. What would YOU do next, concretely, with this result, if the goal is understanding what feeds r and whether the
   harm-refusal link is special (not paper submission speed)? Rank at most 3-4 next experiments with expected
   information gain, cost (GPU minutes on a shared 48GB GPU), and the result that would change our mind. Consider
   the +u/-u even/odd decomposition, an SVD/PCA of the per-prompt gradients, behavioural steering along g_bar perp r,
   relating g_bar to known features (h, r at other layers, CoCoNot), and on-manifold constraints.
5. What, if anything, from E-0190 belongs in the paper and how should it be phrased?
Label every statement FACT / INTERPRETATION / HYPOTHESIS. Cite file paths. Be blunt. <= 1200 words.
