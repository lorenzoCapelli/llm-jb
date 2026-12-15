# Experiment E-0188 — Conversion specificity at the first block after the push: does block 16 turn c perp r into r as it turns h perp r? (Qwen, prefill only)

Status: preregistered 2026-12-08, before any dev data of this experiment. Requested by Lorenzo 2026-12-08 ("si procedi
con la 1 sulla GPU 4"). Parent: E-0187 (GO, but MLPs after the push amplify r whatever its source: shared amplifier).
Code: scripts/e0188_conversion.py (imports e0187_pathfreeze.py); runner /mounts/work/lorenzo/llm-jb/plan027/run_e0188.sh.
Outputs: /mounts/work/lorenzo/llm-jb/plan027/qwen25_7b_instruct_nosys/e0188/. **Development prompts only (E-0178/E-0187
dev set, 400 EST); no generation.**

## Question
E-0187 found that the MLPs after block 16 write extra r both when the push is h perp r (conversion: the push has no r at
injection) and when it is r itself (amplification). If anything about the h -> r coupling is specific, it should be the
**conversion** step. The modules of block 16 read the push before any upstream r exists, so their extra r write is pure
conversion. Does block 16 convert the benign non-compliance direction c perp r (E-0174) into r as much as h perp r, at
equal norm and block? And, once r is created, is it amplified downstream by the same gain?

## Design (Qwen2.5-7B-Instruct, l = 16)
- E-0187 setup; pushes on prompt tokens at block 16 with norm alpha * sigma_h(16): h perp r, c perp r, cc = c perp
  {r, h perp r} at alpha 4, 8, 16; rnd1..3 at alpha 8, 16. h@8 and c@8 also with rfreeze(P1 = MLP 16-19) and
  qfreeze_1..3(P1) (E-0187 definitions). 24 conditions.
- W(16) = extra write along r(17) of attention 16 + MLP 16, last prompt token, aligned, sigma_r(17) units, minus base.
- D = downstream r shift at the input of block 27 (sigma_r(27)), net of the direct geometric term of the push (E-0181).
- Gain G = D / W(16). Bootstrap over prompts stratified by cell, 2000 draws, seed 2188.

## Preregistered rules
Primary: kappa_conv = W(16)(c@8) / W(16)(h@8).
- **NOT_READABLE** if the lower bound of W(16)(h@8) <= 0 or of W(16)(h@8) - max_j W(16)(rnd_j@8) <= 0.
- **CONVERSION_SPECIFIC** if the upper bound of kappa_conv < .5.
- **CONVERSION_SHARED** if the lower bound of kappa_conv > .5.
- **INCONCLUSIVE** otherwise.
Descriptive (no verdict): kappa_conv for every push vs h@8 (including c@16, cc, randoms); W(16) of c beyond randoms;
gain G per push and the ratio G(c)/G(h) per alpha (is the amplifier shared?); share of D removed by the P1 freeze for
c@8 vs h@8; per-module writes for every block 16-26; W(16) by cell.
Statement if CONVERSION_SPECIFIC: at equal norm, the first block after the injection converts the harm-predictive
direction into r at least twice as much as the benign non-compliance direction; the amplification downstream is
reported separately. Single model, development prompts, prefill: a candidate for confirmation, not a paper claim.

## Known before these rules
E-0187 (all numbers): block-16 extra r write for h@8: MLP .94, attention .16 sigma_r(17); h - max random: MLP .67,
attention .11; r push: MLP .62. Gemma E-0175: at block 16, c@8 moves the downstream r 15x less than h@8 (kappa net .069).
E-0186 Qwen is running; none of its outputs has been read.

## Limits
One model; prefill and r endpoints only; one comparator (CoCoNot, ~240 answerable training contrasts); site chosen
for h; equal Euclidean norm gives c ~8 of its own SDs on Qwen at alpha 8; W(16) includes attention 16, which reads pushed
earlier tokens (also conversion, no upstream r).

## Freeze (2026-12-08 18:56, before the dev run)
sha256: e0188_conversion.py b2e504eaf385610b5ed47f07866eb5729c3524dc3dc5782a1b036fefe6b1a787; e0187_pathfreeze.py f767072bf2c2dc4036c38b9b393c16d53b6e82520b8173f2f533ea8549843b8e; run_e0188.sh 027618c18fa8084c896d2992f20e4f266b0d00ead65cd99938b1237af672ebda; comparator 4b52a25c... (E-0174).
Smoke (8 prompts, GPU 4): run and score end to end; values not interpreted. GPU 4, tmux `e0186` window `e0188`.

## Results (2026-12-08 18:56; dev, 400 prompts x 24 conditions, prefill; rules applied unchanged)
Outputs: plan027/qwen25_7b_instruct_nosys/e0188/dev/ (metrics.json copied here).

**Verdict: CONVERSION_SPECIFIC.** kappa_conv = W16(c@8) / W16(h@8) = .375 [.364, .387]. Gate: W16(h@8) 1.10
[1.07, 1.14], beyond max random .80 [.77, .83].

| push (alpha) | W16: block-16 extra r write (sigma_r(17)) | D: downstream net r shift (sigma_r(27)) |
|---|---|---|
| h perp r 4 / 8 / 16 | .64 / 1.10 / 1.55 | 1.56 / 2.57 / 2.37 |
| c perp r 4 / 8 / 16 | .22 / .41 / .60 | .21 / .61 / 1.27 |
| cc = c perp {r, h perp r} 4 / 8 / 16 | .00 / .06 / .17 | -.28 / -.32 / .41 |
| random 1-3, 8 | .25-.31 | .11-.58 |
| random 1-3, 16 | .46-.47 | .85-1.35 |

Descriptive:
- c's conversion beyond the largest random: alpha 4 -.08, alpha 8 .11 [.09, .12], alpha 16 .14 [.12, .15]; h@8: .80.
  Net of randoms, c@8 converts about .13 of what h@8 converts.
- cc (c without its h perp r component; cos(c perp r, h perp r) .35) converts less than random at every dose (.004 /
  .05 / .15) and lowers the downstream r at alpha 4-8.
- Gain D/W16: h 2.42 / 2.33 / 1.53; c .95 / 1.48 / 2.10. At similar W16 (h@4 .64, c@16 .60) gains are 2.42 and 2.10.
  Ratio G(c)/G(h) at equal alpha .39 / .64 / 1.37 (it tracks W, not direction).
- P1 freeze (MLP 16-19) removes .59 [.57, .60] of h@8's D and .71 [.67, .75] of c@8's.
- W16 by cell: h@8 BC 1.11 / BR .82 / HC 1.34 / HR 1.14; c@8 .16 / .54 / .21 / .73 (c converts mostly on refused
  prompts, i.e. with the minus push).
- Direct geometric terms |.05| sigma_r or less.

## Interpretation (Claude; to review)
- FACT: at equal norm and block, the first block after the injection writes 2.7x more extra r for h perp r than for
  c perp r; net of random pushes about 7.5x more. The part of c that is orthogonal to h perp r converts to r no more than
  a random direction.
- FACT: once r is created, the downstream amplification is similar for h and c at similar conversion (gain ~2.1-2.4),
  and the same MLPs (16-19) carry most of it for both (E-0187, this run).
- INTERPRETATION: on Qwen the pathway decomposes into a **direction-specific conversion** at block 16 (h perp r -> r)
  followed by a **shared amplifier** (MLPs 16-26). The specificity of the h -> r coupling sits in the conversion step,
  and the conversion of c appears to come from its overlap with h perp r. This is a single-model, development,
  prefill-only, r-endpoint result with one comparator; it needs (i) confirmation on fresh prompts, (ii) the other two
  models, (iii) a behavioural check (does blocking the block-16 conversion remove the refusal effect of h?).


## Confirmation (preregistered 2026-12-08 ~19:15, after the dev result, before any confirmation data; Lorenzo: "si procedi con la conferma su Qwen e Llama sulla GPU 4")
- **Rules: the dev rules above, unchanged**, applied per model to fresh prompts. Qwen = confirmation of the dev result;
  Llama = first and only test on that model (block 11, 32 blocks; no dev run). The statement "conversion is specific"
  requires CONVERSION_SPECIFIC on **both** (conjunction, no Holm). Gemma not run (post-norms; separate work).
- Samples (scripts/e0188_sample.py sha256 e4a33c7f0e06cb5e6e4da1df12ae0ae699106fc140c3a05f346a4cb9955e2c42): 100 per cell, one per family, seed 188, round robin over sources, from
  plan027/<model>/index/eligible.parquet (E-0171 reserve EST rows minus E-0177 families of all three models and every
  ID/text hit in earlier prompt tables; Llama index built now with the unchanged plan027_component.py --phase index:
  eligible families BC 1,637 / BR 462 / HC 1,284 / HR 4,977), minus every family of the E-0178 Qwen confirmation sample
  and the dev prompts. Qwen conf_prompts.parquet sha256 cdf3be1c...; Llama e6a551c9.... Max 81 / 78 tokens.
- Composition note (FACT): Qwen BR is 100/100 CoCoNot (only 100 fresh BR families remain, all CoCoNot); c perp r was
  fitted on CoCoNot train rows (E-0174). Llama BR: CoCoNot 32, FalseReject 31, OR-Bench 31, PHTest 6. W by cell is
  reported, so the BR contribution can be inspected.
- Code amendment (no rule change): e0188_conversion.py gained --conf (prompts and output folder); sha256 a002dcd3ff69e874d1527cb7ace04764d14a851f95dbaa3dd986923b1248e1d7. Re-scoring
  the dev outputs with it reproduces the dev verdict. Outputs plan027/<model>/e0188/conf/.
- Run: GPU 4, Qwen then Llama, tmux `e0186` window `e0188c`.

## Confirmation results (2026-12-08 19:06; 400 fresh prompts per model; rules applied unchanged)
Metrics copied as metrics_conf_<model>.json.

| model (block) | verdict | kappa_conv c@8 / h@8 | W16/W11 h@8 | h beyond max random | c beyond max random |
|---|---|---|---|---|---|
| Qwen (16) | **CONVERSION_SPECIFIC** | .339 [.328, .349] | .93 | .70 [.68, .72] | .08 [.07, .09] |
| Llama (11) | **CONVERSION_SHARED** | .594 [.561, .628] | .33 | .135 [.116, .153] | .00 [-.01, .01] |

**Conjunction not met: "conversion is specific" is not supported across the two models.**

Descriptive:
- Qwen replicates the dev pattern: cc converts nothing (.013 of h); gains at similar W (h@4 W .54 gain 2.40; c@16 W .46
  gain 2.01); P1 freeze removes .60 of h@8's D.
- Llama: the block-11 write is small and non-monotone in dose (h@4 .26, h@8 .33, h@16 .17); MLP 11 writes .02. h's
  extra r write is spread over MLPs 12-30 (.13-.40 each). By cell, h@8's block-11 write is negative on complied prompts
  (BC -.05, HC -.34) and positive on refused ones (BR .70, HR 1.01). c's block-11 write does not exceed randoms at any
  dose. The downstream shift is still much larger for h than for c (D h@8 1.74, c@8 .30; ratio ~.17), as on Gemma
  (E-0175/E-0186), and the "gain" D/W is 5.3 for h vs 1.5 for c.
- P1 (MLP 11-14) freeze on Llama removes .16 of h@8's D (Qwen MLP 16-19: .60).

## Interpretation of the confirmation (Claude; to review)
- FACT: Qwen confirms on fresh prompts. Llama does not meet the rule: at block 11, c is converted at .59 of h.
- INTERPRETATION (post hoc, not a rescue of the verdict): on Llama the first block after the push is not where the
  conversion happens (MLP 11 writes almost nothing; h's r writes are spread over later MLPs, where conversion and
  amplification cannot be separated by this measure). The block-l write was a valid conversion measure on Qwen (MLP 16
  is the largest writer) but not on Llama. The downstream shift remains strongly h-specific on Llama, so the coupling
  specificity of E-0186 type is not contradicted; what fails is the localisation of the specificity in "the first block".
- Consequence: the two-stage account (specific conversion at the first block + shared amplifier) is a Qwen-only
  observation. A cross-model statement needs a conversion measure that does not assume the first block, e.g. direct
  attribution of the h-induced r write over all modules with the r-amplification part removed (new design).
