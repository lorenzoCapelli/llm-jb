# RefusalTrace (ICLR 2027 submission 23404) — source note, 2026-12-17

**Identity (verified via the OpenReview API record):** "RefusalTrace: Localizing and Validating the Internal Refusal
Pathway of LLMs with Sparse Autoencoder Features", anonymous, ICLR 2027 submission, forum NxX49DNW2C,
https://openreview.net/forum?id=NxX49DNW2C . Primary area: interpretability. Different from the withdrawn
"REFUSALTRACE: Sparse Activation Masking for Jailbreaking..." (Lv et al., forum t5wIvCcJQ6), a jailbreak-mask paper.

**What was read:** the abstract/TLDR (API record); README and code at the anonymous repo
(https://anonymous.4open.science/r/RefusalTrace-34C1): src/refusal_trace_validation.py, config.py.
**PDF read in full (2026-12-17)** from the copy Lorenzo provided (repo root, 23404_RefusalTrace_Localizing_.pdf, not tracked),
main text + App. D-E. Reviews not seen.

## SOURCE CLAIM (abstract) + design reconstructed from the code
- Models: Llama-3.1-8B-Instruct (Llama-Scope SAEs, 32k) and Gemma-2-9B-IT (Gemma Scope, 16k).
- Data: 23,264 aligned quadruples (harmful / benign same concept / jailbreak wrapper / neutral rewrite), 10 risk
  categories, sources incl. AdvBench; behaviour labels from a Llama-3.3-70B refusal judge; WildGuardMix variant.
- Three depth regions from layer-wise logistic probes: risk encoding -> safety integration -> refusal execution; one SAE
  feature SET per region, selected by activation ranking + set-level ablation with an MMLU capability control.
- All features read at the LAST prompt token.
- Exp 1: graded suppression of risk-encoding (then safety-integration) features on harmful-refused prompts, versus
  activation-matched random SAE features at the same layers; read downstream feature activations and refusal flips.
- Exp 2 "bidirectional mediation": (part 1) suppress risk encoding with safety integration clamped at baseline, versus no clamp and
  random clamp (harmful prompts, refusal -> compliance); (part 2) on benign-complied prompts force safety-integration features
  to the harmful counterpart's values, versus matched random features (compliance -> refusal).
  "Bidirectional" = both BEHAVIOURAL directions of the forward pathway. It does NOT test reverse causal influence
  (refusal execution -> risk/integration) and has no reverse/forward share.
- Observational: under successful jailbreaks risk encoding is preserved, attenuation grows through integration to
  execution (cf. our HC cell). Applied part: response-free harmfulness detector versus Llama Guard 4, WildGuard, GradSafe...

## Overlap with llm-jb
- High overlap: forward upstream->downstream mediation with clamp + matched controls (our C4 / B1'); last-token
  reading; "harm preserved under jailbreak" (our HC/E-0204 W1).
- No overlap found: harm estimated at fixed refusal; same-token reciprocal test (push r read h; reset h under r push =
  B2'); reverse/forward ratio; representational-vs-use distinction (E-0213 vs E-0211); preregistered held-out confirmation.
- Their unit is SAE feature sets in 3 regions (different depths); ours is linear directions at the same token/blocks.

## From the PDF (SOURCE CLAIM, verified on the text)
- Zones from layer-wise logistic probes (Fig. 1): Llama L0-6 / L7-14 / L15-31; Gemma L0-11 / L12-24 / L25-41.
  Probe contrasts: risk concept (concept vs concept-free), refusal behaviour = **refused harmful vs answered benign**
  (harm and refusal confounded: no fixed-refusal estimation), jailbreak (refused vs complied within one pool).
- Causal target: two-sided first-token log-odds margin. Set sizes bounded by an MMLU tolerance.
- Validation on 100 pairs per model (harmful refused AND jailbreak rewrite complied), seed 42, no held-out confirmation,
  few intervals; judge Llama-3.3-70B; necessity clamp and suppression hooked at all tokens through generation;
  sufficiency patch at the last prompt token only.
- Table 8 (Llama): risk -> execution DiD +0.5% / -2.6% (no detectable effect); risk -> integration up to -21%;
  integration -> execution -52% at v=0, flips .94 vs .09 control.
- Table 9 necessity (Llama): risk suppression flips .10-.22; + true integration clamp .11-.14; + matched random clamp
  .25-.29. Gemma flips .01-.06, called uninformative by the authors. Sufficiency: integration patch on benign
  -> refusal .20 vs .06 (Llama), .65 vs .35 (Gemma).
- No reverse test (execution -> integration/risk), no reverse/forward share, no same-coordinate reciprocity.
- Applied part: sparse logistic harmfulness detector, comparable not superior to baselines (Table 1).

## Consequence for our long paper (INTERPRETATION)
They own "staged forward pathway with matched controls at the last token" (SAE features, depth-ordered). Our
differences that survive: harm fitted at fixed refusal (their probe contrast confounds the two); reciprocal edits of
the same two coordinates at the same token and same blocks; reverse transfer measured (E-0213) and reverse use bounded
(B2'); preregistered held-out confirmation on 3 models; continuous-dose linear directions instead of SAE sets.
Their weak risk -> execution leverage is a point of contact with our E-0206 (harm carries a minor natural share).
