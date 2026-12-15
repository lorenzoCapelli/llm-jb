Round 39 (read-only; no edits, no GPU). Repo root: /mounts/Users/cisintern/lorenzo/repos/llm-jb.
You may read: research/FINDINGS.md (F-033..F-037), paper/CLAIMS.md, paper/report/main.tex, and report.md plus small
metrics/json files of experiments E-0145..E-0147, E-0162, E-0164, E-0168..E-0189 (experiments/E-01xx-*/). Do NOT open
parquet/jsonl/csv files containing prompt or response text.

CONTEXT. Three models (Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct). h perp r = harm direction estimated at
fixed refusal, orthogonalised to the refusal direction r. E-0177 = frozen confirmation on held-out test: C2 fixed-refusal
AUROC, C3 downstream r shift vs random, C4 r-clamp attenuation of h-induced refusal (WildGuard), C5 reverse/forward share.
All passed. Many later experiments (E-0178..E-0189) were preregistered with verdict rules; several came out INCONCLUSIVE,
ABOVE/BELOW thresholds, "conjunction not met", etc.

The PI asks: IGNORE the preregistered verdict rules and thresholds for a moment. Read the raw numbers (effect sizes,
intervals, per-model and per-cell values, controls, dose curves) across all these experiments and say what the data
actually tell us. Specifically:
1. What is robustly shown by the numbers, across experiments and models, regardless of whether a prereg rule passed?
   Give effect sizes with sources (experiment, file).
2. Where did a prereg verdict hide or distort information (e.g. a FAIL/INCONCLUSIVE that is actually informative, a
   threshold that was arbitrary, a PASS that is weaker than it looks, per-model heterogeneity masked by pooling)?
3. What story do the numbers best support about harm vs refusal (e.g. shared refusal output pathway; harm-like direction
   as one of many inputs to r; how special h perp r is vs random, CoCoNot c, Zhao h_Z; forward/reverse asymmetry;
   Qwen vs Llama vs Gemma differences; depth profiles; the WildGuard deflection issue in F-034)? Offer at most 2-3
   competing interpretations and which numbers discriminate between them.
4. Which surprising or under-reported numbers deserve a place in the paper (as descriptive / exploratory results)?
5. What the numbers do NOT support, however tempting.
Label every statement FACT / INTERPRETATION / HYPOTHESIS. Cite file paths. Be blunt. <= 1200 words.
