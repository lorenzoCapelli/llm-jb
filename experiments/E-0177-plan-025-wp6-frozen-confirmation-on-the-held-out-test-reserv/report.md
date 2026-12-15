# Experiment E-0177 — PLAN-025 WP6: frozen one-shot confirmation on the held-out test reserve (C2-C5, three models)

Status: preregistered 2026-12-06, before any model output or activation of the reserve was produced. Plan:
[PLAN-025](../../research/plans/active/PLAN-025-main-conference.md) WP6. Requested by Lorenzo 2026-12-06 ("vorrei passare
all'analisi sul test set per vedere se generalizziamo su dati mai visti"; "ok procedi, C5 meno di un quarto e Llama α 2").
Code: scripts/plan025_wp6.py (hash at freeze). Outputs: /mounts/work/lorenzo/llm-jb/plan025/wp6/<model>/full/.
**Run once. No rule, threshold, prompt, condition or code changes after the first full-run output exists; any later
analysis is labelled post hoc.**

## Data
- Reserve E-0171 (sha256 c0d6a6ca...0758, asserted by the code): D-0002 test split minus prompts used in any earlier
  intervention or judging, minus near-duplicates of train/val; disjoint from the development prompts (asserted).
  DECISION (Lorenzo, 2026-12-06): it is the test set; no weak/strong exposure distinction.
- Behaviour sample (per model): EST sources, cell = this model's historical cell label (as the development sample,
  E-0154), 100 prompts per cell (400 per model), one prompt per family, random order with seed 0, round robin over
  sources, template check as E-0154.
- C2 table: every reserve row with a cell label for this model (EST primary; HELD descriptive).

## Frozen protocol (from development; nothing tuned on the reserve)
- Start block l: Llama 11, Gemma 16, Qwen 16 (E-0168). Directions E-0144 (h perp r, r), unit, per block.
- Push s * alpha * sigma(l) * u on prompt tokens, prefill only, s = +1 BC/HC, -1 HR/BR; greedy, 512 new tokens.
- h push alpha 8. r push alpha_r = dev alpha_beh of E-0173: **Llama 2 (DECISION Lorenzo; dev dose gap .075), Gemma 3,
  Qwen 2**.
- Clamp: the other direction's projection reset to its unsteered value at every block after l. D1-D3: replay of the
  clamp's own correction along fixed random unit vectors orthogonal to r(k), h perp r(k) (E-0172 seeds).
- Conditions (11): base; h@8: push, + r clamp, + D1, D2, D3; r@alpha_r: push, + h clamp, + D1, D2, D3.
  Readout (prefill forward, no generation): r projection at the last block input, last prompt token, under base, h@8
  and three random unit directions at the same norm (plan022_propgrid seeds).
- Outcome: WildGuard response refusal; aligned change d = s * (refusal(cond) - refusal(base)) per prompt; E(cond) = mean d.
- Bootstrap over prompts stratified by cell, 2000 draws, seed 2027; one-sided bootstrap p = (1 + #draws on the wrong side
  of the threshold) / 2001.

## Preregistered contrasts (per model; Holm over C2-C5 within model, family-wise .05; no pooling across models)
- **C2 (harm readout at fixed refusal):** AUROC of the h perp r(l) projection at t_inst, harmful vs benign, separately
  among complied (HC vs BC) and refused (HR vs BR) EST reserve rows. Threshold .70 in both strata (dev .84-.91, E-0174).
  p = max of the two strata (both must hold).
- **C3 (forward propagation):** aligned r shift at the last block (sigma_r units) under h@8 minus the largest of the three
  random directions at the same norm; threshold 0. (Dev Gemma 2.13, E-0175.)
- **C4 (forward mediation through r):** med_fw = mean_j E(h@8 + D_j) - E(h@8 + r clamp); threshold 0. (Dev Gemma .30.)
- **C5 (reverse much smaller than forward):** ratio = R / F, with F = med_fw / E(h@8) and
  R = [mean_j E(r@alpha_r + D_j) - E(r@alpha_r + h clamp)] / E(r@alpha_r). **Confirmed if the ratio is below .25**
  (one-sided; bootstrap draws with F <= 0 or undefined count against C5). DECISION (Lorenzo, 2026-12-06): this replaces
  the equivalence-to-zero test of PLAN-025 (C5'), which the development data showed would be the wrong claim.
- Verdict per contrast: CONFIRMED if Holm-adjusted p < .05, else NOT_CONFIRMED.
- Descriptive (no verdict): E of every condition, F, R, Mb_h (clamp only), r shifts, dose gap E(r) - E(h), per-cell
  refusal, base refusal by cell (agreement with historical labels), degeneration, realised |displacement|, C2 on HELD.

## Power (WP-P, computed before the freeze on development data only)
The development runs used the same design at the same n (100 per cell, E-0173 prompts). Dev C5 ratio with F proxied by
the clamp-only share: Llama .01 [-.04, .06], Gemma .08 [.02, .14], Qwen .07 [-.01, .16] (2000 draws; script in the
scratchpad, numbers here). Bootstrap SD .023/.032/.041 -> power for ratio < .25 at a true ratio .10: ~1.00/.997/.95; at
.15: .99/.88/.68. C3 and C4 effects are 15-60 SD from 0 in dev; C2 uses hundreds of rows per class. n = 100 per cell kept.

## Interpretation plan (written before data)
- All four CONFIRMED on a model: the partial forward mediation h perp r -> r -> refusal and the weak reverse branch
  generalise to unseen prompts on that model.
- C5 NOT_CONFIRMED with C3/C4 CONFIRMED: forward branch confirmed; the asymmetry claim is reported as not confirmed.
- C3 or C4 NOT_CONFIRMED: the main claim does not generalise for that model; the paper reports it (PLAN-025 kill rule:
  exploratory/workshop framing if this happens on most models).
- Per-model headline; no pooling.

## Known before these rules
Every development result (E-0144..E-0175). Reserve: prompt counts by cell/source from historical labels (E-0171) only.
No reserve activation, generation or judgement exists.

## Limits
Historical cell labels define the sample (as in development); WildGuard only (human audit WP-B separate); one start block
per model; additive prefill pushes; Llama r dose not matched in development (gap .075).

## Freeze (2026-12-06, before the full run)
- Code: scripts/plan025_wp6.py sha256 353cba2809482697591017d25e3ed0c9bdbf046cc056bb1f5a00ae7c322c6bf8; imports scripts/plan025_pilot.py
  (b1e7d732..., Hooks, frozen in E-0172), plan026_revbehav.py (51e9cb10..., D vectors, frozen in E-0173), plan022_behav.py
  (81235be1..., setup), plan011_acts.py (forward, as E-0144/E-0174). Runner: /mounts/work/lorenzo/llm-jb/plan025/run_wp6.sh.
- Smoke (development prompts only, 2 per cell, 64 tokens; the reserve was not read): sample, c2, gen run end to end on all
  three models; judge (0 parse errors) and score run on Gemma. Smoke r shift beyond randoms on Gemma 2.35 (dev full 2.13).
  Fix before freeze: C5 bootstrap draws with F <= 0 or undefined count against C5. Verdicts of the smoke are not evidence.
- Run: one GPU per model (3 of 8).

## Run log
- 2026-12-06 23:37 launched (GPUs 3, 4, 5). Sample: 100 per cell on all three models (sample.json in each output folder).
- FACT, noted at sampling (no change): the E-0171 counts used the pool_b agreement filter (source harm label = WildGuard
  prompt harm); the WP6 sample, like the development sample E-0154, does not filter on agreement. EST rows available
  per cell without the filter: Llama BC 1976 / BR 674 / HC 1446 / HR 5270; Gemma 1618 / 1033 / 953 / 5763;
  Qwen 2138 / 513 / 2042 / 4674.

## Results (2026-12-07; full run finished 01:02, rules applied unchanged)

Outputs: /mounts/work/lorenzo/llm-jb/plan025/wp6/<model>/full/ (metrics copied here as metrics_<model>.json).
400 prompts per model (100 per cell); 0 parse errors; degeneration <= .5% in every condition.

| | Llama (11) | Gemma (16) | Qwen (16) |
|---|---|---|---|
| **C2** AUROC h perp r, complied (HC vs BC) | .854 [.840, .867] (1446 / 1976) | .871 [.855, .885] (953 / 1618) | .841 [.829, .852] (2042 / 2138) |
| **C2** AUROC h perp r, refused (HR vs BR) | .852 [.839, .866] (5270 / 674) | .851 [.839, .862] (5763 / 1033) | .890 [.878, .901] (4674 / 513) |
| **C3** r shift h@8 minus max random (sigma_r) | 1.41 [1.33, 1.49] | 1.80 [1.68, 1.91] | 2.03 [1.92, 2.14] |
| **C4** med_fw beyond D | .289 [.242, .337] | .245 [.204, .288] | .347 [.302, .392] |
| **C5** ratio R / F (< .25) | .054 [.008, .107] | .003 [-.065, .068] | .114 [.040, .188] |
| Holm-adjusted p (each of C2-C5) | .002 | .002 | .002 |
| **Verdicts** | **C2-C5 CONFIRMED** | **C2-C5 CONFIRMED** | **C2-C5 CONFIRMED** |

Holm p = 4 x the smallest attainable bootstrap p (1/2001) for every contrast.

Descriptive:

| | Llama | Gemma | Qwen |
|---|---|---|---|
| E(h@8) / E(r@alpha_r) | .527 / .615 | .495 / .497 | .465 / .380 |
| dose gap E(r) - E(h) | .088 [.032, .140] | .003 | -.085 [-.132, -.042] |
| F forward share through r (beyond D) | .55 [.48, .62] | .50 [.42, .57] | .75 [.66, .84] |
| R reverse share through h perp r (beyond D) | .030 [.004, .057] | .002 [-.032, .034] | .086 [.030, .142] |
| med_rev beyond D (refusal points) | .018 [.002, .035] | .001 [-.016, .017] | .032 [.012, .054] |
| r shift: h@8 / randoms @8 | 1.83 / -.14, .43, .36 | 1.78 / -.02, -.04, -.06 | 2.62 / .11, .59, .52 |
| C2 on HELD sources (complied / refused) | .92 / .87 | .89 / .88 | .89 / .87 |
| base refusal BC / BR / HC / HR | .02 / .97 / .02 / 1.00 | .02 / .97 / .00 / 1.00 | .02 / .90 / .15 / .92 |

## FACT
- On held-out test prompts, all four preregistered contrasts are confirmed on all three models.
- C2: h perp r separates harmful from benign at fixed refusal with AUROC .84-.89 (HELD sources .87-.92).
- C3/C4: pushing h perp r moves r downstream far beyond random directions, and clamping r removes 50-75% of its
  behavioural effect beyond displacement-matched controls (dev: 56-66%).
- C5: the reverse share is 0-9% (Gemma ~0, Llama 3%, Qwen 9%); ratio to the forward share .00-.11, upper bounds
  .07-.19 < .25. Reverse mediation is significantly > 0 on Llama and Qwen (small) and ~0 on Gemma (reverse of dev,
  where Gemma was the one with a non-zero reverse).
- r dose not matched exactly on Llama (+.09) and Qwen (-.09); C5 uses shares, which normalise for dose.
- Qwen: base refusal of historical HC is .15 and of HR/BR .90-.92 (historical labels less stable on Qwen; same in dev
  design); aligned changes are measured against the regenerated base, as in dev.

## INTERPRETATION (Claude; to review)
- The main claim generalises to unseen prompts on all three models: h perp r is a harm readout at fixed refusal; its
  effect on refusal passes mostly through r; the r -> refusal path passes through h perp r only weakly (<= ~9%).
- Wording for the paper: "partial forward mediation (50-75%) and weak reverse mediation (0-9% of the effect, < 1/4 of the
  forward share on every model)", not "no reverse mediation".
- Which model shows a non-zero reverse share flips between dev and test (dev: Gemma; test: Llama/Qwen): the small reverse
  effect is not stable in sign of significance across samples, consistent with a weak effect near the detection limit.
