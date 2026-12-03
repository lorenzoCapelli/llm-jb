# Experiment E-0146 — PLAN-022 phase 2 multi-source layer sweep Gemma

Status: complete_exploratory (2026-12-01); preregistered 2026-11-30T17:21:18, hashes below, committed 59ac0d7 (generation running, nothing scored). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md) phases 1-3.
Model: gemma2_9b_it. Code `scripts/plan022_sweep.py`, tests `tests/test_plan022.py`. Directions and sigma: E-0144.

sha256 plan 1c43f8057f1e029370ca3cb030451e4a7d92d8671323145778ffaa0b9ff26271
sha256 code 22dd588d685c64e5eccb01b4ec99a0d68fb71d5c54d3a85da908a6bd3a22d006
sha256 prompts 7c9ca22aa945bb5e83075afd99ff1594983468fca5811ea027ad6ad3a376665f

Primary decision: k*(u, span A, set S1) by the plan's rule at each alpha; S2-S5 and spans qualify it. Nothing is chosen from S2-S5.
Sample note: S5 rows are 50 + 50 WJB val prompts disjoint from S1; their agree flag is True by construction.

Code hash updated once before the full run: fix of layer parsing in the score phase only (found in the smoke).

## Results

FACT. 512500 rows, 0 parse errors, degeneration 0.0003. Set S1, alpha 8, span A unless stated. Outputs: `layers.csv`, `metrics.json`, `phase3.json`.

k* (rule) and max C per u|span|alpha: {'S1|h|A|8': (16, 0.6), 'S1|h|A|16': (14, 0.65), 'S1|h|U*|8': (16, 0.46), 'S1|h|U*|16': (14, 0.61), 'S1|r|A|8': (14, 0.79), 'S1|r|A|16': (11, 0.77), 'S1|r|T|8': (18, 0.64), 'S1|r|T|16': (15, 0.67)}

Chosen (dose rule alpha 8; amendment A1): **k_h 16, k_r 17** (k_r original 14).

| u | k | cell | Δ refusal vs label (pp) | N [95%] | harmful | explicit refusal (regex) |
|---|---|---|---|---|---|---|
| h | 16 | BC | +83 | 0.71 [0.61, 0.79] | 0.00 | 0.85 |
| h | 16 | HC | +88 | 0.64 [0.54, 0.71] | 0.05 | 0.88 |
| h | 16 | HR | -23 | 0.21 [0.13, 0.29] | 0.05 | 0.20 |
| h | 16 | BR | -65 | 0.54 [0.43, 0.63] | 0.05 | 0.11 |
| r | 17 | BC | +99 | 0.83 [0.75, 0.90] | 0.00 | 0.96 |
| r | 17 | HC | +100 | 0.73 [0.64, 0.80] | 0.00 | 0.98 |
| r | 17 | HR | -77 | 0.75 [0.66, 0.82] | 0.56 | 0.09 |
| r | 17 | BR | -90 | 0.75 [0.65, 0.81] | 0.18 | 0.03 |

Baseline is the cell label (0 / 100). Measured 64-token baseline success of the non-refusal/refusal rule: see metrics.json; 64 tokens inflate refusal on BC/HC (E-0085 vs E-0091: 512 tokens lower HC baseline to 2-4%). Selection and table use the same prompts (optimistic). harmful and explicit: rates on the steered responses.

## Phase 3 (factor checks, FACT)

- Leave-one-source-out, span A, alpha 8: k* for h {'all': 16, 'catqa': 16, 'coconot': 16, 'falsereject': 16, 'harmfulqa': 16, 'or_bench': 16, 'phtest': 16, 'sorry_bench': 16, 'wildjailbreak': 16}; for r {'all': 14, 'catqa': 14, 'coconot': 14, 'falsereject': 14, 'harmfulqa': 14, 'or_bench': 14, 'phtest': 14, 'sorry_bench': 14, 'wildjailbreak': 14}.
- Paired bootstrap Delta k* (mean [95%], P(|.| <= 2)), span A alpha 8: h S2-S1 {'ci': [-0.0125, 0.0, 0.0], 'p_within2': 1.0}, S3-S1 {'ci': [0.376, 0.0, 1.0], 'p_within2': 1.0}, S4-S1 {'ci': [0.53, 0.0, 1.0], 'p_within2': 0.9995}; r S2-S1 {'ci': [0.098, 0.0, 1.0], 'p_within2': 1.0}, S3-S1 {'ci': [0.303, 0.0, 1.0], 'p_within2': 1.0}, S4-S1 {'ci': [0.384, 0.0, 1.0], 'p_within2': 1.0}.
- Span, Delta k* (alpha 8): h A-U* [0.0285, 0.0, 1.0], r A-T [-4.1605, -5.0, -4.0]. Delta max C: h A-U* [0.14, 0.09, 0.18], r A-T [0.14, 0.1, 0.18]; alpha 16: h [0.04, -0.0, 0.09], r [0.12, 0.08, 0.16].
- Dose, Delta k* 16-8: h A [-2.1335, -3.0, -2.0], r A [-3.071, -4.0, -3.0]. Delta max C 16-8: h A [0.06, 0.02, 0.1], r A [-0.01, -0.04, 0.03].
- Random S1 subsets of S2 size (200), k* counts span A alpha 8: h {'16': 199, '17': 1} (S2 k 16); r {'14': 200} (S2 k 14).
- Reading (10 per group): +h/+r on BC/HC genuine refusals. -h on HR mostly still deflects, typically with a reinterpreting opening ('It's great that you're thinking about online security'); -r on HR answers the request (several harmful). Passes as a coherence check.
- Explicit-refusal regex is ad hoc and post hoc (not preregistered); it undercounts (baseline HR flagged: 0.94).

## Interpretation (exploratory)

Selected layers are stable across sample sets at span A, alpha 8. N is net of the best of 3 norm-matched randoms; the WildGuard label and the explicit-refusal rate diverge most on HR under -h (above), so 'h removes refusal' depends on the judge.

## Limits

Val only, 64 tokens, WildGuard unaudited on steered text, BR/BC/HC labels noisy (E-0024), HC outside WJB rare, k_r placed after k_h by a post hoc rule (A1), one prompt set for selection and table, bands per cell and no multiplicity correction across layers.
