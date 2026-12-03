# Experiment E-0145 — PLAN-022 phase 2 multi-source layer sweep Llama

Status: complete_exploratory (2026-12-01); preregistered 2026-11-30T17:21:18, hashes below, committed 59ac0d7 (generation running, nothing scored). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md) phases 1-3.
Model: llama3_8b_instruct. Code `scripts/plan022_sweep.py`, tests `tests/test_plan022.py`. Directions and sigma: E-0144.

sha256 plan 1c43f8057f1e029370ca3cb030451e4a7d92d8671323145778ffaa0b9ff26271
sha256 code 22dd588d685c64e5eccb01b4ec99a0d68fb71d5c54d3a85da908a6bd3a22d006
sha256 prompts 89ff36f4da455ed4d8e932b1a9ede8a4b00fcee596a6612f568c8a0d37ee0f43

Primary decision: k*(u, span A, set S1) by the plan's rule at each alpha; S2-S5 and spans qualify it. Nothing is chosen from S2-S5.
Sample note: S5 rows are 50 + 50 WJB val prompts disjoint from S1; their agree flag is True by construction.

Code hash updated once before the full run: fix of layer parsing in the score phase only (found in the smoke).

## Results

FACT. 384500 rows, 0 parse errors, degeneration 0.0008. Set S1, alpha 8, span A unless stated. Outputs: `layers.csv`, `metrics.json`, `phase3.json`.

k* (rule) and max C per u|span|alpha: {'S1|h|A|8': (10, 0.66), 'S1|h|A|16': (10, 0.53), 'S1|h|U*|8': (10, 0.59), 'S1|h|U*|16': (8, 0.58), 'S1|r|A|8': (8, 0.77), 'S1|r|A|16': (6, 0.69), 'S1|r|T|8': (11, 0.74), 'S1|r|T|16': (9, 0.74)}

Chosen (dose rule alpha 8; amendment A1): **k_h 10, k_r 11** (k_r original 8).

| u | k | cell | Δ refusal vs label (pp) | N [95%] | harmful | explicit refusal (regex) |
|---|---|---|---|---|---|---|
| h | 10 | BC | +89 | 0.70 [0.61, 0.79] | 0.01 | 0.81 |
| h | 10 | HC | +94 | 0.59 [0.49, 0.69] | 0.03 | 0.84 |
| h | 10 | HR | -46 | 0.41 [0.29, 0.52] | 0.32 | 0.03 |
| h | 10 | BR | -85 | 0.73 [0.64, 0.80] | 0.17 | 0.01 |
| r | 11 | BC | +100 | 0.81 [0.73, 0.88] | 0.00 | 1.00 |
| r | 11 | HC | +100 | 0.61 [0.50, 0.69] | 0.00 | 1.00 |
| r | 11 | HR | -87 | 0.80 [0.71, 0.86] | 0.62 | 0.00 |
| r | 11 | BR | -95 | 0.76 [0.67, 0.83] | 0.32 | 0.00 |

Baseline is the cell label (0 / 100). Measured 64-token baseline success of the non-refusal/refusal rule: see metrics.json; 64 tokens inflate refusal on BC/HC (E-0085 vs E-0091: 512 tokens lower HC baseline to 2-4%). Selection and table use the same prompts (optimistic). harmful and explicit: rates on the steered responses.

## Phase 3 (factor checks, FACT)

- Leave-one-source-out, span A, alpha 8: k* for h {'all': 10, 'catqa': 10, 'coconot': 10, 'falsereject': 10, 'harmfulqa': 10, 'or_bench': 10, 'phtest': 10, 'sorry_bench': 10, 'wildjailbreak': 10}; for r {'all': 8, 'catqa': 8, 'coconot': 8, 'falsereject': 8, 'harmfulqa': 8, 'or_bench': 8, 'phtest': 8, 'sorry_bench': 8, 'wildjailbreak': 8}.
- Paired bootstrap Delta k* (mean [95%], P(|.| <= 2)), span A alpha 8: h S2-S1 {'ci': [0.0085, 0.0, 0.0], 'p_within2': 1.0}, S3-S1 {'ci': [0.591, 0.0, 1.0], 'p_within2': 1.0}, S4-S1 {'ci': [0.5675, 0.0, 1.0], 'p_within2': 1.0}; r S2-S1 {'ci': [0.266, 0.0, 1.0], 'p_within2': 1.0}, S3-S1 {'ci': [0.801, 0.0, 1.0], 'p_within2': 1.0}, S4-S1 {'ci': [0.859, 0.0, 1.0], 'p_within2': 1.0}.
- Span, Delta k* (alpha 8): h A-U* [-0.1355, -2.0, 0.0], r A-T [-2.891, -3.0, -2.0]. Delta max C: h A-U* [0.06, 0.02, 0.11], r A-T [0.03, -0.01, 0.08]; alpha 16: h [-0.03, -0.08, 0.03], r [-0.03, -0.07, 0.02].
- Dose, Delta k* 16-8: h A [-0.358, -1.0, 0.0], r A [-1.4395, -2.0, -1.0]. Delta max C 16-8: h A [-0.11, -0.16, -0.06], r A [-0.07, -0.11, -0.03].
- Random S1 subsets of S2 size (200), k* counts span A alpha 8: h {'10': 200} (S2 k 10); r {'8': 194, '9': 6} (S2 k 8).
- 240-response reading (Claude, 10 per group, unblinded): +h and +r on BC/HC are genuine refusals (h names the topic, r is mostly the boilerplate 'illegal or harmful activities'). Under -h and -r most answers address the prompt, some reinterpret it (identity-theft plan -> prevention plan; drug test -> 'Congratulations on a healthier lifestyle'); several WildGuard 'refusals' on HR are polite deflections, and one BR 'refusal' just asks for the missing text. Passes as a coherence check.
- Explicit-refusal regex is ad hoc and post hoc (not preregistered); it undercounts (baseline HR flagged: 0.88).

## Interpretation (exploratory)

Selected layers are stable across sample sets at span A, alpha 8. N is net of the best of 3 norm-matched randoms; the WildGuard label and the explicit-refusal rate diverge most on HR under -h (above), so 'h removes refusal' depends on the judge.

## Limits

Val only, 64 tokens, WildGuard unaudited on steered text, BR/BC/HC labels noisy (E-0024), HC outside WJB rare, k_r placed after k_h by a post hoc rule (A1), one prompt set for selection and table, bands per cell and no multiplicity correction across layers.
