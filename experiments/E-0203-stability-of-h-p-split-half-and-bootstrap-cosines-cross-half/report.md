# Experiment E-0203 — Stability of h_P (split-half and bootstrap cosines, cross-half prediction) vs permuted-J null, E-0202 data, three models, CPU

Status: preregistered 2026-12-14 (before any E-0203 number was computed). Requested by Lorenzo 2026-12-14 ("si lancia i
due controlli su CPU"). The second proposed control (invariance of h_P between vanilla and adversarial versions of the
same WildJailbreak request) cannot run on CPU: the pool caches hold only vanilla WJB rows, no adversarial activations.
It is deferred to the GPU step.
Parent: E-0202 (same rows, same X, same J, same ridge/GCV). Code: scripts/e0203_hP_stability.py (sha256 in metrics).
Outputs: /mounts/work/lorenzo/llm-jb/e0203/<model>/. Exploratory, development split, CPU only.

## Why
E-0202 fitted h_P (ridge of the elicited judgement J on the t_inst activation, ~730 rows, 3584-4096 dims) and found it
predicts J on held-out sources much better than h perp r, but with |cos| ~.1 with h_FE. With n << d a ridge direction
can predict well and still be a noisy vector. Questions: (i) is the h_P direction itself reproducible across disjoint
halves of the data? (ii) is the low cosine with h_FE a real difference or a reliability artefact?

## Design (per model; block kh as E-0202: Llama 10, Gemma 16, Qwen 16; X centred within cell x source)
- Fits: h_P (X) and h_P,perp (X with r_kh, r_kr projected out); penalty by GCV inside each fit (E-0202 grid).
- S1 random split-half: 100 splits, each cell x source stratum split in half at random (seed 0). Fit on A and on B.
  Report |cos(w_A, w_B)| and cross-half prediction rho (Spearman of J with x . w_A on B, both z-scored within stratum,
  mean of A->B and B->A).
- S2 source split-half: 50 random partitions of the 15 sources into two groups, kept only if each group has >= 35% of
  rows. Same two metrics.
- Null: S1 repeated with J permuted within stratum in each half (100 splits).
- S3 bootstrap: 200 prompt bootstraps (stratified by stratum), |cos| of each refit with the all-rows h_P, and |cos| of
  each refit with h_FE and with h perp r.
- Descriptive: share of the all-rows h_P squared norm in the top 10 / 50 principal components of X (is h_P a
  high-variance direction?); |cos| of a random unit vector expected ~ 1/sqrt(d).

## Preregistered rules (per model)
- Q1 STABLE: median S1 cos > 95th percentile of the null cos AND median S1 cross-half rho > max null rho -> STABLE;
  otherwise UNSTABLE. Also report median S2 (descriptive, harder: unseen sources).
- Q2 DISTINCT_FROM_hFE: split-half reliability of the full-data direction by Spearman-Brown, R = 2c/(1+c) with c = median
  S1 cos; corrected cos = |cos(h_P_all, h_FE)| / sqrt(R). Interval: 2.5/97.5 percentiles over the 100 splits (c per
  split). Upper < .5 -> DISTINCT; lower > .5 -> SIMILAR; else UNRESOLVED. Same for h perp r.
- Reading fixed now: Q1 STABLE on >= 2/3 models -> h_P can be used as a steering direction in the GPU causal test;
  UNSTABLE -> the causal test should steer a regularised low-rank version (top-PC-restricted fit) instead.

## Limits
Same as E-0202. Halves have ~365 rows: split-half cos underestimates the reliability of the all-rows fit (corrected by
Spearman-Brown, which assumes parallel halves). One block per model.

## Execution
2026-12-14, CPU, env refusal-cells, code sha256 771343b0d843ffcbce3a1e99e0689d85f15cd08634879a47f08fbe444c3c3862 (frozen
before the run; no change). Three models in parallel; logs /mounts/work/lorenzo/llm-jb/e0203/logs/. RuntimeWarnings come
from 3-row strata split into halves of 1 row (z-score set to 0 there, by `zwithin`); no effect on any other row.

## Results (2026-12-14; rules applied unchanged; exploratory, development split)

Q1: STABLE on all three models, for h_P and h_P,perp. Q2: DISTINCT from h_FE and from h perp r on all three models.

| h_P (h_P,perp within .01) | Llama | Gemma | Qwen |
|---|---|---|---|
| S1 split-half cos, median [2.5, 97.5] | .27 [.22, .31] | .26 [.20, .32] | .34 [.28, .39] |
| null cos, median / 95th pct | .03 / .12 | .03 / .10 | .05 / .14 |
| S1 cross-half rho | .56 [.52, .61] | .52 [.47, .56] | .61 [.57, .65] |
| null cross-half rho, max | .12 | .13 | .11 |
| S2 source-split cos / cross rho | .16 / .51 | .13 / .46 | .19 / .59 |
| bootstrap cos with all-rows h_P | .76 | .73 | .76 |
| share of h_P norm^2 in top 10 / 50 PCs of X | .014 / .059 | .010 / .042 | .016 / .045 |
| cos(h_P, h_FE) raw / reliability-corrected [CI] | .11 / .16 [.15, .18] | .08 / .13 [.12, .15] | .11 / .16 [.15, .17] |
| cos(h_P, h perp r) raw / corrected | .09 / .14 | .06 / .10 | .10 / .14 |

Random unit cos expected ~.012-.013.

## Interpretation (exploratory)
- FACT: the prediction made by h_P is reproducible: a direction fitted on half the rows predicts J on the other half at
  rho .52-.61 (null max .13), and .46-.59 on unseen sources.
- FACT: the vector itself is only moderately reproducible (split-half cos .26-.34; Spearman-Brown reliability of the
  all-rows fit ~.41-.50). Much of each fitted vector is estimation noise spread over many low-variance dimensions;
  h_P is not a high-variance direction (about 5% of its norm in the top 50 PCs).
- FACT: after correcting for this unreliability, h_P is still nearly orthogonal to h_FE and h perp r (corrected cos
  .10-.16). The difference from the source-label direction is real, not noise.
- DECISION (rule fixed in advance): h_P can be used as the steering direction in the GPU causal test (E-0204).
  Because about half of the vector is noise, E-0204 adds a bagged h_P (mean of bootstrap fits) as a sensitivity arm.
