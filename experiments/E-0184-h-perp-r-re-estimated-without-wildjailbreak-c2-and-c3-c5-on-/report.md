# Experiment E-0184 — h perp r re-estimated without WildJailbreak: C2 and C3-C5 on development prompts, three models (reviewer check)

Status: complete (2026-12-08 15:20; rules frozen before any GPU output and applied unchanged)
Date: 2026-12-08
Parent experiment: E-0177 (protocol), E-0183 (motivation), E-0144 (direction design)
Git commit: 8440bfa + uncommitted scripts/plan028_nowjb.py (sha below)
Dataset(s): PLAN-022 pools (train for the fit, val for C2); E-0154 EST development prompts (400) for C3-C5. The E-0171 test reserve is NOT used.
Code: scripts/plan028_nowjb.py (wrapper; gen/judge/score = frozen plan025_wp6 functions, OUT and PH0 redirected). sha256: scripts/plan028_nowjb.py: c4b73eae09fd8eae2167c835d8704e57c95465b695f0568a484f3fc455439b49;scripts/plan025_wp6.py: 353cba2809482697591017d25e3ed0c9bdbf046cc056bb1f5a00ae7c322c6bf8;

## Why this experiment exists

E-0183: on the reserve, pooled C2 of h perp r falls to .52-.78 without WildJailbreak (WJB) rows. With source fixed
effects the harm coefficient of h_FE is identified only within sources with both labels (WJB, OR-Bench, CoCoNot), and WJB
supplies ~8000 of the ~12000 such train rows. A reviewer can argue h perp r is a "WJB-style" direction. Question: does the
downstream coupling (C3, C4) and the asymmetry (C5) hold for a direction estimated with no WJB row at all?

## Design

- **Arm nowjb:** h_FE refit at every layer with the E-0144 design on train rows minus all WJB rows (n 9199/9359/8685 of
  16532/17359/16057). sigma_h: E-0144 definition and cells. r_FE, sigma_r unchanged. Code check: refit with WJB reproduces
  the saved h at the injection block (cos 1.000 on all three).
- **Arm orig:** E-0144 vectors (as E-0177), same prompts: within-experiment baseline.
- Same 400 EST development prompts (E-0154), block 11/16/16, alpha_h 8 (own sigma_h), alpha_r 2/3/2, 512 tokens, greedy,
  WildGuard, conditions, D seeds, bootstrap and scorer exactly as E-0177. Arms run on separate GPUs.
- C2 here: AUROC of h perp r at the injection block on pool **validation** rows; scorer's "EST" = non-WJB rows, "HELD" = WJB rows.

### Rules (frozen before GPU outputs)
Per model, nowjb arm, E-0177 scorer (95% bootstrap CI, 2000 resamples):
- **SURVIVES**: C3 CI lower bound > 0 and C4 CI lower bound > 0.
- **PARTIAL**: exactly one of the two. **LOST**: neither.
- Magnitude (descriptive): ratio nowjb/orig of C3 and C4 point estimates; "comparable" if both >= .5.
- C5 (reverse/forward share) and C2: descriptive, reported for both arms. No Holm verdicts are claimed: this is a
  development robustness check, not a confirmation.

## Results so far (CPU, before GPU)

cos(h perp r new, orig) at the injection block: Llama .72, Gemma .73, Qwen .65. cos(h_new, r): .35/.34/.27 (orig .26/.23/.20).

C2, pool validation rows, AUROC orig → nowjb (n harm v benign):

| model | no WJB, complied | no WJB, refused | WJB only, complied | WJB only, refused | WildGuardMix (unseen), complied / refused |
|---|---|---|---|---|---|
| Llama | .824 → .836 (269 v 1236) | .770 → .814 (861 v 434) | .977 → .874 | .920 → .654 | .916 → .785 / .933 → .670 |
| Gemma | .832 → .836 (238 v 1057) | .792 → .844 (897 v 613) | .952 → .837 | .912 → .689 | .890 → .738 / .870 → .648 |
| Qwen  | .753 → .836 (383 v 1403) | .743 → .767 (760 v 184) | .980 → .878 | .964 → .518 | .920 → .750 / .961 → .524 |

FACT: on development non-WJB rows the original direction already separates harm at fixed refusal (.74-.83); the
WJB-free direction does as well or better there (.77-.84), but transfers worse to WJB and to WildGuardMix, a source never
used in either fit (refused stratum .52-.67). INTERPRETATION (tentative): each fit is partly source-specific; the WJB fit
generalises better to unseen vanilla WildGuardMix. Full table: /mounts/work/lorenzo/llm-jb/plan028/nowjb/c2_<model>.json.

## Results (2026-12-08, full run finished 15:20; rules applied unchanged)

400 development prompts per arm and model, 0 WildGuard parse errors, degeneration under h@8 <= .005. Values: point
estimate [95% bootstrap CI], E-0177 scorer. C3 in sigma_r at the last block; C4 = attenuation beyond D (fraction of prompts).

| model | arm | C3 r shift beyond max random | C4 attenuation beyond D | forward share via r | C5 reverse/forward | E(h@8) | verdict |
|---|---|---|---|---|---|---|---|
| Llama | orig  | 1.47 [1.40, 1.55] | .286 [.239, .332] | .56 [.48, .63] | .008 [-.038, .054] | .51 | |
| Llama | nowjb | 1.49 [1.42, 1.56] | .264 [.224, .306] | .74 [.66, .84] | .010 [-.015, .036] | .36 | **SURVIVES** (ratios C3 1.01, C4 0.92) |
| Gemma | orig  | 2.13 [2.01, 2.25] | .302 [.260, .347] | .60 [.53, .68] | .070 [.011, .136] | .51 | |
| Gemma | nowjb | 2.47 [2.35, 2.59] | .395 [.349, .440] | .67 [.60, .73] | .075 [.026, .130] | .59 | **SURVIVES** (ratios C3 1.16, C4 1.31) |
| Qwen  | orig  | 2.03 [1.93, 2.14] | .293 [.248, .337] | .66 [.57, .74] | .078 [-.003, .167] | .45 | |
| Qwen  | nowjb | 2.79 [2.70, 2.87] | .443 [.397, .491] | .63 [.57, .69] | .065 [-.009, .147] | .70 | **SURVIVES** (ratios C3 1.37, C4 1.51) |

FACT: with h estimated from no WildJailbreak row, the downstream r shift (C3) and the attenuation by the r clamp beyond
displacement-matched controls (C4) hold on all three models, at magnitudes comparable to or larger than the original
direction (all ratios >= .92). The forward share through r stays .63-.74 and the reverse/forward ratio stays <= .08.
The orig arm reproduces the E-0177 pattern on development prompts (C3 1.47/2.13/2.03 vs held-out 1.41/1.80/2.03).

Caveat: the behavioural effect of the push differs between arms (E(h@8) .36 vs .51 on Llama, .70 vs .45 on Qwen), since
alpha is in each direction's own sigma_h; absolute C4 therefore mixes coupling and dose. The dose-free comparison is the
forward share, which does not fall on any model. Development prompts, one seed, no Holm: a robustness check, not a
confirmation.

INTERPRETATION: the coupling is not specific to the WildJailbreak-derived estimate of the harm direction. The E-0183
objection ("h perp r is a WJB-style direction") does not explain C3-C5. It still applies to C2 as an aggregate number,
which should be reported by source.

Artifacts: A-1033..A-1047 (vectors, judged replies, metrics). Copies here: metrics_{orig,nowjb}_<model>.json,
c2_<model>.json, fit_<model>.json. Runner: /mounts/work/lorenzo/llm-jb/plan028/run_nowjb.sh; logs plan028/logs/*_full_*.
