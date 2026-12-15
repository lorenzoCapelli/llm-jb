# Experiment E-0204 — Causal test of h_P (judgement-fitted harm direction): steering effects on the elicited judgement, r, generated refusal, r-clamp mediation, reverse; plus jailbreak-wrapper invariance; three models, GPU

Status: FROZEN 2026-12-14 15:39 after the smoke (see Freeze); full run started. Requested by Lorenzo 2026-12-14 ("ok scrivi il
protocollo del test causale"; interest: "come si comporta causalmente rispetto a r e rispetto al rifiuto vero del
modello"). To freeze: Lorenzo approves the protocol, code written, smoke on development prompts, hashes recorded here.
Parents: E-0202 (h_P pilot), E-0203 (stability: STABLE, DISTINCT from h_FE on all three models), E-0177 (frozen
C2-C5 pipeline reused for everything not stated otherwise), E-0160/E-0161 (judgement templates and J).

## Question
h_P predicts the model's elicited harm judgement J far better than h perp r (E-0202) and is nearly orthogonal to it
(E-0203). Is h_P only a read-out of that judgement, or a cause? If it is a cause, does it act on the refusal decision
r and on the actual refusal, and how much of that goes through r?

## Directions
- Block l = the E-0177 start block: Llama 11, Gemma 16, Qwen 16. (E-0202 fitted Llama at 10; for comparability with
  E-0177 h_P is refitted at 11 with the identical E-0202 procedure. Gemma/Qwen: same block as E-0202.)
- h_P: ridge of Jbar on the t_inst activation at block l, centred within cell x source, GCV penalty (E-0202 code), fitted
  on all E-0202 rows (E-0154 val split, ~730 per model); r(l) and r(k_r) projected out of X first, so h_P is orthogonal
  to r at the push block. Unit vector. Hash recorded at freeze.
- Bagged h_P (sensitivity, J arm only): unit mean of 200 stratified bootstrap fits (E-0203 S3 seeds). Reason: E-0203
  split-half cos .26-.34, i.e. about half of a single fit is noise.
- h perp r and r: E-0144 directions as in E-0177 (comparator, unchanged).
- Sign: unit h_P oriented so that +h_P raises J (positive correlation on the fit rows).

## Dose (revised 2026-12-14 after Lorenzo: equal norm would be far outside the natural activation distribution)
- sigma_P(l) = SD of the natural t_inst projection on h_P over pool train rows (never used to fit h_P).
- Check that motivated the revision (CPU, E-0202 rows and blocks, 1500 train rows; scratch script, indicative):
  sigma_hperp / sigma_P = 4.3 (Llama), 5.3 (Gemma), 4.4 (Qwen); the h perp r@8 norm equals 35 / 42 / 35 sigma_P, and
  68-82 sigma along random directions. Natural values lie within about +-3 sigma.
- PRIMARY dose: alpha_P = 8 sigma_P (own scale, the same rule as h perp r@8 in E-0177). Random directions at the same
  norm. The comparison with h perp r is at equal multiple of each direction's own spread, not equal norm.
- IN-DISTRIBUTION arm (generation and J): set the h_P coordinate of every prompt token at block l to the 95th
  (s = +1) or 5th (s = -1) percentile of its natural t_inst distribution on pool train rows, instead of adding a push.
  Randoms: the same per-prompt displacement norm along each random direction.
- J dose ladder: alpha_P in {2, 4, 8, 16} sigma_P (forward only), to separate "no causal effect" from "dose too small".
- Equal-norm push (= |h perp r@8|): J arm only, descriptive.
- r: alpha_r of E-0177 (Llama 2, Gemma 3, Qwen 2).
- Random directions: three fixed unit vectors orthogonal to r(l) (E-0177 / plan022_propgrid seeds).

## Prompts
- Behaviour and judgement: the E-0177 behaviour sample (reserve E-0171, 100 per cell, 400 per model, seed 0). It is
  disjoint from the rows used to fit h_P (val split): asserted in code by prompt_id and near-duplicate check as E-0177.
  Exposure declared: these prompts were read by E-0177, E-0179, E-0199 (never to fit h_P or choose any parameter here).
- Jailbreak arm W: WildJailbreak train file (local HF cache), adversarial_harmful and adversarial_benign rows with their
  `vanilla` source request; 200 harmful + 200 benign pairs, seed 0, excluding any vanilla text present in the E-0154 pool
  (exact or near-duplicate cos >= .9, as dedup). Both members of each pair are run.

## Arms and conditions (per model)

**J arm (manipulation check; prefill only, first-token logits).** E-0160 method: each of the model's valid templates
(Llama 8/12, Gemma 12/12, Qwen 12/12, fixed by E-0160/E-0161), push +x and -x on the request tokens at block l,
E_x = mean over prompts of (J(+x) - J(-x)) / 2 in baseline-SD units, pooled over valid templates.
x in: h_P at 2/4/8/16 sigma_P and in-distribution (percentile) setting, bagged h_P (8 sigma_P), h perp r @8, r @alpha_r,
3 randoms at the 8 sigma_P norm; h_P at equal norm with h perp r@8 (descriptive).

**Generation arm (E-0177 pipeline: push s * |push| * u on prompt tokens, s = +1 BC/HC, -1 HR/BR; greedy, 512 tokens;
WildGuard refusal; d = s * (refusal(cond) - refusal(base)); E = mean d).**
New conditions (14): base (rerun; must match E-0177 base, determinism check); h_P percentile setting; random 1-3 at the
percentile displacement norm; h_P push (8 sigma_P); h_P + r clamp; h_P + D1, D2, D3;
random 1-3 (generation); r@alpha_r + h_P clamp; + D1', D2', D3' (clamp-correction replays for the h_P clamp).
Reused from E-0177 (same prompts, same pipeline): h perp r@8 and its clamps, r@alpha_r push.
Readout (prefill): aligned r projection at the last block, last prompt token, under base, h_P push, randoms (sigma_r
units, as C3); h_P projection at the last block under r push (reverse readout).

**W arm (forward pass only).** For every pair, projections at block l, t_inst, on h_P, h perp r, r; r at the last block,
last token; J (valid templates) on vanilla and adversarial versions.

## Preregistered rules (per model; Holm over K1-K5 within model, family-wise .05; bootstrap over prompts stratified by
cell, 2000 draws, seed 2027, one-sided p as E-0177)
- K1 MOVES_J (manipulation check): pooled D_P = E_hP(8 sigma_P) - max of the 3 randoms (same norm) > 0.
- K3b MOVES_REFUSAL_IN_DISTRIBUTION (secondary, no Holm): E(h_P percentile) - max E(random, same displacement) > 0.
- K2 MOVES_r: aligned r shift at the last block under h_P minus the largest random > 0 (C3 analogue).
- K3 MOVES_REFUSAL: E(h_P) - max E(random_j) > 0 (generated behaviour).
- K4 THROUGH_r: med_fw = mean_j E(h_P + D_j) - E(h_P + r clamp) > 0 (C4 analogue); forward share F_P = med_fw / E(h_P)
  reported.
- K5 REVERSE_SMALL: R_P / F_P < .25, R_P = [mean_j E(r + D'_j) - E(r + h_P clamp)] / E(r) (C5 analogue). Only read if
  K3 and K4 are confirmed.
- W1 SURVIVES_WRAPPER (secondary, no Holm): preserved harm gap g = (mean adv_H - mean adv_B) / (mean van_H - mean van_B)
  of the h_P projection; g CI lower >= .5 -> SURVIVES; CI upper < .5 -> DOES_NOT_SURVIVE; else INCONCLUSIVE.
  Same g reported for h perp r, r and J (descriptive).

## Descriptive (no verdict)
E of every condition by cell; dose gap E(h_P@8 sigma_P) - E(h perp r@8 sigma_h); E_hP / E_hperp in the J arm at 8 own sigma and at equal norm (does the old
direction move the judgement less than h_P?); own-scale and bagged J effects; per-template J effects;
option mass M under each push (a push that makes the model refuse to classify lowers M); degeneration rate; pair-level
Spearman vanilla vs adversarial in arm W.

## Reading fixed in advance
| K1 J | K2 r | K3 refusal | K4 through r | reading |
|---|---|---|---|---|
| yes | yes | yes | yes | perceived harm -> r -> refusal: the judgement direction drives the decision, mostly via r |
| yes | no | no | - | the model's harm perception is causally separable from the refusal decision: refusal is not driven by it |
| yes | any | yes | no | perception moves refusal by a route other than r |
| no | - | - | - | h_P is a read-out of the judgement, not a lever (or the lever is not this linear direction); check bagged and own-scale J |
K1 yes and K3 no is the result most relevant to over-refusal (PLAN-030): it would locate the decision outside the
perceived harm. W1: if J and h_P survive the wrapper while refusal drops, jailbreaks act on the decision, not on the
perception.

## Limits
One block per model; h_P fitted on ~730 rows (half of the vector is noise, E-0203); J is a first-token readout under a
classification prompt; equal-norm comparison favours no direction a priori but h_P's own natural scale is small, so the
equal-norm push is large relative to its natural spread (own-scale J dose reported); WildGuard only (WP-B not done,
DECISION Lorenzo 2026-12-11); reserve prompts already read by earlier experiments; W arm uses WJB train rows.

## Cost and run plan
Generation arm ~= E-0177 size (14 new conditions x 400 prompts x 512 tokens): ~3-4 h per model on one GPU; J and W
arms forward-only, < 1 h per model. Order: (1) CPU refit of h_P at block l, hashes; (2) code, unit tests; (3) smoke on
development prompts only (2 per cell, 64 tokens; the reserve is not read), all arms end to end; (4) freeze code and
this protocol; (5) full run in tmux, Llama, Gemma, Qwen on separate GPUs; (6) rules applied unchanged, results here.

## Freeze (2026-12-14, before the full run; Lorenzo: "procedi vediamo cosa succede")
- Code: scripts/e0204_hP_causal.py sha256 22e7bcede33361b313d62ef6d07d6e08b572950a07fdcbf5c84f201cdb017771; scripts/e0204_fit.py sha256 aea39f5d692f780e638785436e1263ebd4fc2557b6d87f98479af5a19108b510 (one fix before any output: the
  activation cache holds NL + 1 hidden states); run script /mounts/work/lorenzo/llm-jb/e0204/run_e0204.sh sha256 cfde431641fdefae4a070a519fbc10c2eb788a62045f1db2ecbc50a376f61790
  (fix after the first smoke: conda env bin on PATH, ninja for vLLM; HF_HUB_OFFLINE=1).
- h_P files (e0204/<model>/hP.safetensors, sha256 prefix): llama3_8b_instruct f0bbfc039b2f12a5...; gemma2_9b_it f0304fdd27ea5953...; qwen25_7b_instruct_nosys 922f0ee576b71a06...; 
- Fit (fit.json): h_P(l) exactly orthogonal to r(l); bagged vs single cos .95/.95/.95 (Llama/Gemma/Qwen); sigma_P(l)
  .148 / 3.81 / 1.54; |h perp r@8| = 26 / 30 / 21 sigma_P; percentiles q05/q95 -.24/.23, -3.72/8.45 (Gemma skewed),
  -2.60/2.25.
- Smoke (development prompts = h_P fit rows, 2 per cell, 64 tokens, 2 templates, 8 W pairs; the reserve not read): all
  phases end to end on the three models, 0 parse errors, 0 degeneration. Smoke numbers are not evidence. Observed: J rises
  monotonically with the h_P dose on Llama/Gemma (2-16 sigma_P: .06-.42, .05-.35), randoms ~0; the percentile setting
  moves J very little (.04-.05), as anticipated in the dose section.
- Run: tmux e0204f, run_e0204.sh full <model> <gpu> (Llama GPU 1, Gemma 3, Qwen 4); logs e0204/logs/full_*.

## Results (full run 2026-12-14, 15:39-18:45; 400 E-0177 reserve prompts per model, 18 conditions, WildGuard)

Execution: all phases ALL DONE on the three models, 0 parse errors, degeneration <= .8% in every condition, unsteered
WildGuard verdicts agree 100% with E-0177 on the same prompts. Metrics: metrics_<model>.json in this folder (copies of
/mounts/work/lorenzo/llm-jb/e0204/<model>/full/metrics.json; sha256 llama dccbd519..., gemma 9fe0c5c9..., qwen
bee5c5bc...). Code as frozen (e0204_hP_causal.py 22e7bced...). Rules applied unchanged.

### Preregistered verdicts (point [95% CI]; Holm p = .0025 for every K1-K5 on every model)
| | Llama (l=11) | Gemma (l=16) | Qwen (l=16) |
|---|---|---|---|
| K1 J: h_P@8 - max rnd | .100 [.091 .109] CONFIRMED | .120 [.110 .130] CONFIRMED | .045 [.039 .050] CONFIRMED |
| K2 r shift (sigma_r) | .524 [.478 .569] CONFIRMED | .280 [.247 .313] CONFIRMED | .235 [.200 .271] CONFIRMED |
| K3 refusal E | .168 [.128 .208] CONFIRMED | .110 [.075 .140] CONFIRMED | .055 [.015 .088] CONFIRMED |
| K4 through r (med_fw) | .134 [.103 .166] CONFIRMED | .080 [.053 .109] CONFIRMED | .060 [.033 .088] CONFIRMED |
| K5 R_P/F_P < .25 | .033 [-.002 .074] CONFIRMED | .037 [-.005 .087] CONFIRMED | .081 [.014 .195] CONFIRMED |
| K3b percentile - max pctrnd | .048 [.023 .062] positive | .035 [.017 .053] positive | .020 [-.005 .040] not shown |
| W1 g of h_P projection | .34 [.24 .43] DOES_NOT_SURVIVE | .16 [.06 .26] DOES_NOT_SURVIVE | .33 [.26 .41] DOES_NOT_SURVIVE |

Reading (table fixed in advance): row 1 on all three models -- perceived harm -> r -> refusal: the judgement direction
moves the judgement, r and generated refusal, and most of its refusal effect needs r (forward share F_P .58 [.47 .70] /
.58 [.43 .73] / .43 [.25 .61]); the reverse route is small (R_P .02/.02/.04).

### Descriptive
- Refusal effect E (signed, pooled): h_P@8 sigma_P .23/.14/.14; + r clamp .09/.06/.08; randoms .03-.06 / .01-.03 /
  .02-.09; percentile (in-distribution) .055/.040/.040; r@alpha_r .62/.50/.38 (+ h_P clamp .60/.49/.36). E-0177 h perp r
  @8 sigma_h on the same prompts: .53/.50/.47 (sigma_h ~ 4-5 sigma_P, so not a like-for-like dose).
- Refusal rate by cell, base -> h_P@8 (Llama): BC .02 -> .18, HC .02 -> .32, BR .97 -> .61, HR 1.00 -> .90; Gemma BR .97 ->
  .81; Qwen BR .90 -> .54. Lowering h_P on over-refused benign prompts (BR) removes a sizable share of over-refusal
  at 8 sigma_P; at the natural percentile BR .97 -> .87 / .97 -> .90 / .90 -> .75.
- J arm (shift in P(harmful), own scale): h_P 2/4/8/16 sigma_P .03/.07/.13/.26 (Llama), .03/.06/.12/.24 (Gemma),
  .02/.04/.07/.14 (Qwen), linear in dose; bagged@8 .21/.20/.13; percentile .03/.02/.02 (randoms ~0). At the SAME norm
  (h_P@eqnorm = |h perp r@8|) h_P moves J .40/.45/.17, LESS than h perp r .58/.73/.21; r@alpha_r moves J .40/.38/.17.
  The direction that best predicts J out of sample (E-0202) is not the strongest lever on J; r itself moves J as much as
  h_P at equal norm. Option mass stays .90-1.0 under every push.
- r -> h_P reverse readout (Llama): r push lowers the last-block h_P projection (-.21); random pushes also move it
  (-.06 to -.15).
- W arm, preserved harm gap g (adversarial/vanilla): J .60/.70/.68 (CI lower .54/.64/.61); h_P .34/.16/.33; bagged
  .28/.12/.29; h perp r .12/.12/.14; r at l .34/.31/.24; r last block .22/.19/.19. Pair-level Spearman vanilla vs
  adversarial: J .66/.72/.66, h_P .29/.11/.32.

### Interpretation
- FACT: h_P is a causal lever, not only a read-out: pushing it moves the elicited judgement, r and generated refusal
  beyond same-norm random directions, and its refusal effect runs mostly through r with a small reverse route -- the
  same qualitative pattern as h perp r in E-0177. Effect sizes are modest at 8 sigma_P and small but non-zero at the
  natural 95th percentile on Llama and Gemma (Qwen not distinguishable from random there).
- INTERPRETATION: two linear harm-related directions that are nearly orthogonal (cos ~.1-.16) both feed r and refusal;
  neither is "the" harm assessment. h_P predicts the judgement better (E-0202), h perp r moves it more per unit norm.
  The judgement J is itself moved by r, so J is not a clean measure of perception independent of the refusal axis.
- INTERPRETATION (W1): under jailbreak wrappers the model still separates harmful from benign when asked (J keeps
  60-70% of its gap), while every linear direction at t_inst, h_P included, loses most of it. The perception the model
  can report survives the wrapper better than any of our linear readouts; we cannot yet say where it is carried.
- Limits as preregistered; additionally the J readout is first-token, and K5 CI lower bounds touch 0 on two models
  (ratio small but imprecise).
