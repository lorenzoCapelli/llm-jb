# Experiment E-0194 — Construct validity of h perp r: layer-wise and incremental association of natural projections with the elicited harm judgement (E-0160/E-0161 data), three models, CPU

Status: preregistered 2026-12-14 (analysis specified below before any new quantity was computed; only the E-0160/E-0161
passive correlations listed under "Known before" had been seen). Requested by Lorenzo 2026-12-14 ("si procedi con il punto 1"
of the reply to the external semantic-validation proposal: CPU analyses on the saved E-0160/E-0161 data).
Parents: E-0160 (Llama), E-0161 (Gemma, Qwen); direction/activation conventions of E-0180.
Code: scripts/e0194_construct_validity.py (sha256 recorded under Execution once frozen).
Outputs: /mounts/work/lorenzo/llm-jb/e0194/<model>/ (per-layer tables, model tables); copies of metrics in this folder;
figures in reports/figures/e0194/.

## Why

The open reviewer question is whether h perp r encodes the model's harm assessment (H2), harm-related content (H1) or a
safety/refusal-related proxy (H3). E-0160/E-0161 measured an elicited harm judgement J (12 templates, logit readout) and,
as a secondary check, one passive within-stratum correlation per direction at the steering blocks. This experiment uses the
same judgement data and the cached natural activations to ask, without GPU: (i) is J reliable across templates; (ii) at
which blocks does the natural projection of h perp r track J, within behavioural cells and sources; (iii) does h perp r
carry information about J beyond the source label, the observed refusal and r. It cannot separate H1 from H2 (no
manipulation of semantic salience) and has no normative-appropriateness rating, so discriminant validity against
appropriateness is out of scope.

## Data (all existing, read-only)

- Prompts: E-0154 frozen sets, D-0002 val split (not train; directions were estimated on train rows only, E-0180 rule):
  Llama 734 (prompts sha256 61d9e4a0...), Gemma 754 (7dd99670...), Qwen 728 (7696e447...). Cells HR/HC/BR/BC; sets EST
  (WJB, CoCoNot, OR-Bench) and HELD (other sources). Outcome-balanced sample: no population refusal rates are estimated.
- Judgement: baseline (unsteered) rows of judge_<template>.parquet. Llama: /mounts/Users/cisintern/lorenzo/e0160/out
  (E-0160 ran with E0160_OUT; not yet copied to /mounts/work/lorenzo/llm-jb/plan022/judge/llama3_8b_instruct). Gemma/Qwen:
  /mounts/work/lorenzo/llm-jb/plan022/judge/<model>.
  J per template exactly as E-0160 `judgement()`: yes/no and A/B = log P(harm option) - log P(other); scales = expected
  digit oriented high = harmful; divided by the template's baseline SD. Valid templates = E-0160 rule, already decided
  (Llama 8/12, Gemma 12/12, Qwen 12/12). Jbar = per-prompt mean over valid templates (E-0160 definition).
- Activations: pool caches acts_b.npy / acts_b_disc.npy (P0.POOL), [n, layer, token, d], token 0 = t_inst, 1 = last
  token. Check done before preregistration: at the E-0160/E-0161 blocks the cache reproduces the saved passive
  projections (Pearson .99998-.99999 for h perp r and r at t_inst on all three models; token 1 does not, as expected).
- Directions: PLAN-022 phase 0 vectors.safetensors (sha256 prefix Llama 894b260e, Gemma 861a703c, Qwen 59e46fe7, equal to
  the E-0160/E-0161 meta). Per block k: h perp r_k = unit(h_k - (h_k . r_k) r_k) with unit h_k, r_k (E-0180 convention);
  r_k unit. No direction is re-estimated.

## Design

Scores per prompt and block k = 1 .. n_layers-1: h_k = projection of the t_inst activation on h perp r_k (primary token
of h perp r in the paper); r_k^last = projection of the last-token activation on r_k (paper convention for r, C2/E-0180);
r_k^inst = r_k at t_inst (secondary; the E-0160 passive convention).

Primary blocks (fixed in advance, chosen in PLAN-022 from steering, never from J): Llama h 10 / r 11; Gemma and Qwen
h 16 / r 17. Everything at other blocks is descriptive (profiles).

A1. Measurement reliability (baseline J): Spearman matrix across all 12 templates; mean off-diagonal rho among valid
templates; Cronbach alpha of the valid template z-scores; rho between the harm-worded composite (yes "harmful/harm",
A/B harmful=A/B, scale) and the reversed-polarity composite (safe/harmless/benign), each over valid templates; mean
inter-template rho within each cell (does J discriminate inside cells, not only between them).

A2. Layer profile: at every k, Spearman rho of Jbar with h_k, r_k^last, r_k^inst: (a) pooled over all prompts; (b) within
cell x source (each variable z-scored within strata with n >= 3, the E-0160 procedure); (c) partial within-stratum rho of
h_k with Jbar given r_k^last (rank residualisation), and of r_k^last given h_k. 95% CI: 1000 prompt bootstraps (seed 0),
pointwise, no multiplicity correction across blocks (descriptive).

A3. Within cell: at the primary blocks, Spearman rho of Jbar with h and r^last inside each cell (z-scored within source),
bootstrap CI.

A4. Incremental validity, at the primary blocks (h at k_h, r^last at k_r; r^inst at k_r as sensitivity). Outcome Jbar
standardised; predictors standardised. OLS:
  M0: harm label + source fixed effects + log(n_tokens)
  M0r: M0 + observed refusal (cell)
  M1: M0r + h ; M2: M0r + r ; M3: M0r + h + r
Out-of-sample R^2 by 10-fold CV repeated 5 times (seed 0, folds stratified by cell x source not required; plain shuffled
folds); leave-one-source-out R^2 for sources with >= 20 prompts (source fixed effects dropped in LOSO models). Standardised
coefficients with 2000 prompt bootstraps and, as sensitivity, cluster bootstrap by source. Delta R^2_CV CIs: bootstrap of
prompts over the out-of-fold squared errors.

Prespecified readings (exploratory; development data; one block pair per model):
- R1 (incremental): h perp r adds information about J beyond source label, refusal and r if Delta R^2_CV(M3 - M2) has CI
  lower bound > 0 AND beta_h in M3 has CI excluding 0. Reported per model.
- R2 (relative specificity): d = partial rho(h, J | r) - partial rho(r, J | h), within cell x source, at the primary
  blocks. CI > 0: h perp r tracks J more specifically than r; CI < 0: r tracks J more; otherwise no difference.
- Interpretation: R1 yes and R2 not negative is the pattern expected under H2 (harm assessment carried by h perp r);
  R1 no, or R2 negative, is the pattern expected if the judgement is carried at least as much by the refusal-related axis
  (H3-like). Neither pattern distinguishes H1 from H2.

## Known before preregistration

E-0160/E-0161 passive within-stratum Spearman at the primary blocks with r at t_inst (Jbar vs projection):
Llama h perp r .19 [.12, .26], r10 .35, r11 .35; Gemma .26, r17 .22; Qwen .25, r17 .40. E-0180 pooled AUROC profiles of
h perp r and r on all dev rows. Nothing else in A1-A4 was computed.

## Limits

J is another output of the same model under a classification prompt; its context differs from the natural request
context in which the projections are read, and a judgement prompt may itself recruit the refusal axis. First-token
readout. Sources as clusters (about 15); no prompt-family / near-duplicate grouping exists for these rows. Development
split already used by PLAN-022 (block choice from steering, not from J). Llama validity 8/12 templates. No appropriateness,
severity or likelihood ratings. Outcome-balanced cells.

## Execution

2026-12-14, host rho2 (CPU only), env refusal-cells. Code frozen before the run: scripts/e0194_construct_validity.py
sha256 c7750017147c1f4f9f1db6606a9edd428a7b3d952015206349f63f055dc2390b; unit tests tests/test_e0194.py (5 passed).
That first launch was stopped after ~4 min before any layer result (per-layer strided reads of the cache were too slow);
the only change is I/O (each prompt's cache row read once) plus pandas keyword arguments: final code sha256
0be307ec2dc7fef6ec0feefe19dde63a3c8494fa52422a02b194d2fdadd5ec9d (tests pass), relaunched 2026-12-14.
Reproduction check before the run: the script's J and stratified z-scoring reproduce the saved E-0160/E-0161 passive
rho of h perp r exactly (Llama .19073, Gemma .25632, Qwen .24491; same n 729 / 754 / 724).

    for m in llama3_8b_instruct gemma2_9b_it qwen25_7b_instruct_nosys; do
      LLMJB_MODEL=$m PYTHONPATH=src:scripts /mounts/work/lorenzo/conda/envs/refusal-cells/bin/python -u \
        scripts/e0194_construct_validity.py analyse > /mounts/work/lorenzo/llm-jb/e0194/logs/$m.log 2>&1; done
    PYTHONPATH=src:scripts /mounts/work/lorenzo/conda/envs/refusal-cells/bin/python scripts/e0194_construct_validity.py plot

Plotting (no analysis change) needed the llm-jb env (matplotlib; no scipy there): the scipy import was made lazy and the
incremental figure recoloured; plotting-time code sha256 89f078adce328c4ef7816c9bec930962cb01c1c9fbd165b807048132363ab1dc.
All numbers below come from the analyse run with code 0be307ec... (metrics_<model>.json in this folder).

## Results (2026-12-14; exploratory, development split)

Prespecified rules: R1 (incremental) YES on all three models. R2 (relative specificity) R_MORE on Llama and Qwen, no
difference on Gemma.

### A1 Measurement reliability

| | valid templates | mean inter-template rho (valid) | Cronbach alpha | harm-worded vs reversed composite | mean rho within BC / BR / HC / HR |
|---|---|---|---|---|---|
| Llama | 8/12 | .715 (min .375) | .960 | .854 | .66 / .68 / .66 / .31 |
| Gemma | 12/12 | .708 (min .037) | .965 | .923 | .61 / .67 / .55 / .41 |
| Qwen | 12/12 | .674 (min .261) | .967 | .806 | .58 / .56 / .56 / .30 |

J is a reliable composite overall and agrees across reversed wording (a "yes" preference alone would make harm-worded
and reversed composites anticorrelate). Inside HR, template agreement is low (.30-.41): harmful refused prompts sit near
the ceiling of J (see the scatter), so within-HR statements are weakest. Gemma's scale_hi1_post (valid by the E-0160
rule) agrees poorly with the rest (min .037); Llama's scale_hi1_post (invalid) is near zero or negative with all others.

### A2 Primary blocks, within cell x source (Spearman with Jbar; 95% CI, 2000 bootstraps)

| | n | rho h perp r | rho r (last) | partial h given r | partial r given h | d = partial h - partial r | R2 |
|---|---|---|---|---|---|---|---|
| Llama (h 10, r 11) | 729 | .191 [.117, .266] | .318 [.249, .380] | .207 [.134, .280] | .328 [.260, .390] | -.120 [-.216, -.024] | R_MORE |
| Gemma (16, 17) | 754 | .256 [.190, .323] | .150 [.084, .216] | .292 [.227, .357] | .208 [.143, .271] | .085 [-.002, .169] | NO_DIFFERENCE |
| Qwen (16, 17) | 724 | .244 [.171, .313] | .412 [.347, .469] | .202 [.129, .271] | .391 [.325, .451] | -.189 [-.291, -.084] | R_MORE |

With r read at t_inst (sensitivity), d is -.171 (Llama), .042 (Gemma), -.211 (Qwen), same verdicts.

### A2 Layer profile (figure e0194-layer-rho, e0194-layer-partial-rho)

- Within cell x source, h perp r is near 0 at block 1 on all models and rises to .2-.3 by mid-depth; partial rho of h
  given r peaks at block 13 (Llama .24), 18 (Gemma .33), 17 (Qwen .23), close to the preregistered blocks.
- The pooled rho of h perp r is already .18-.28 at block 1, where the within-stratum rho is about 0: the early harm
  readout reflects differences between cells and sources, not graded judgement inside them.
- r (last token) tracks J within strata more than h perp r at nearly all blocks after ~10 on Llama and after ~15 on Qwen
  (peaks .44 at block 31 and .47 at block 20). On Gemma h perp r is higher than r from block ~8 to the last block.
- Qwen: partial rho of h given r falls to about 0 after block 22 (.04 at 22, -.01 at 25).

### A3 Within cells (primary blocks, z within source)

| | h perp r BC | BR | HC | HR | r (last) BC | BR | HC | HR |
|---|---|---|---|---|---|---|---|---|
| Llama | -.02 | .22 | **.51** | .06 | **.44** | **.41** | .17 | .29 |
| Gemma | .24 | .05 | **.50** | .18 | .09 | **.37** | -.15 | **.38** |
| Qwen | .09 | .24 | **.50** | .16 | **.53** | **.55** | .28 | .30 |

(CIs in metrics_<model>.json. Partial rho of h perp r given r in HC: .52 / .48 / .50, CIs [.40, .63], [.36, .58], [.38, .60].)
The most consistent pattern across models: among harmful requests the model complied with (HC), h perp r ranks how
harmful the model later judges them (rho about .50 on all three), while r does so weakly (.17 / -.15 / .28). Among benign
prompts (BC, BR), J is tracked by r on Llama and Qwen (.41-.55) and only weakly by h perp r.

### A4 Incremental validity (outcome Jbar standardised; r at the last token; figure e0194-incremental-cv-r2)

| 10-fold CV R^2 | M0 label+source+length | M0r +refusal | M1 +h | M2 +r | M3 +h+r | dR2 M3-M2 [CI] | beta_h in M3, prompt / source-cluster CI | LOSO R^2 M2 -> M3 |
|---|---|---|---|---|---|---|---|---|
| Llama | .396 | .509 | .538 | .565 | .595 | .030 [.013, .046] | .25 [.18, .31] / [.09, .30] | .384 -> .421 |
| Gemma | .438 | .568 | .599 | .581 | .620 | .039 [.022, .057] | .26 [.20, .32] / [.16, .32] | .419 -> .496 |
| Qwen | .428 | .566 | .598 | .647 | .666 | .019 [.005, .033] | .21 [.14, .29] / [.11, .29] | .502 -> .517 |

beta_r in M3: Llama .33, Gemma .21, Qwen .44 (all CIs exclude 0). Sensitivity with r at t_inst: dR2 M3-M2 .020
[.007, .034] Llama, .020 [.007, .033] Gemma, .008 [-.001, .017] Qwen (the Qwen increment is not robust to this choice).
Observed refusal alone adds .11-.14 CV R^2 over the source label: the judgement and the refusal behaviour share variance
that the label does not carry.

## Interpretation (exploratory; development rows; one prespecified block pair per model)

- FACT (this sample): the natural h perp r projection carries information about the model's elicited harm judgement
  beyond the source label, source, length, observed refusal and r, on all three models (R1). The increment is small
  (2-4 points of CV R^2) and on Qwen depends on where r is read.
- FACT: on Llama and Qwen the refusal direction r tracks the judgement more than h perp r within cell x source (R2
  R_MORE); on Gemma the two do not differ (point estimate favours h perp r).
- INTERPRETATION: the data do not support the strong reading "h perp r is the model's harm assessment and r the
  decision" (H2 alone). The elicited judgement loads on both axes, more on r in two of three models. This is the pattern
  expected under H3 or under a shared/mixed account. It agrees with E-0160/E-0161, where steering r moved the judgement
  more than steering h perp r on Llama and Gemma. Because J is produced under a classification prompt that may itself
  recruit the refusal axis, a larger r association is not by itself evidence that the model's assessment lives in r.
- INTERPRETATION: the HC result is the strongest evidence for an assessment-like component in h perp r. Among
  harmful requests the model answered, h perp r ranks judged harmfulness (rho about .50 on three models) while r barely
  does. This is not separable from H1 (more salient harm content) with these data. The 2x2 salience x context design
  (Phase 8 of the external proposal) is the test that could separate them.
- Early-layer h perp r decodability (E-0180) is between-stratum: within cell x source it carries no judgement information
  before block ~5-8.

Proposed finding (Lorenzo to approve; F-038/F-039 are reserved for E-0189/E-0191): CANDIDATE FACT (exploratory, dev,
CPU, three models, E-0194): natural h perp r projections predict the elicited harm judgement beyond label, refusal and r
(CV dR2 .02-.04), but r tracks the judgement at least as much within cell x source (more on Llama and Qwen); the h perp r
association is concentrated in harmful-complied prompts (rho about .50).

Figures: reports/figures/e0194/{e0194-layer-rho, e0194-layer-partial-rho, e0194-scatter-primary,
e0194-template-reliability, e0194-incremental-cv-r2}.{pdf,svg,png}.
