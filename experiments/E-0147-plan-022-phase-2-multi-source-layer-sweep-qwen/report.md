# Experiment E-0147 — PLAN-022 phase 2 multi-source layer sweep Qwen

Status: complete_exploratory (2026-12-01); preregistered 2026-11-30T17:21:18, hashes below, committed 59ac0d7 (generation running, nothing scored). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md) phases 1-3.
Model: qwen25_7b_instruct_nosys. Code `scripts/plan022_sweep.py`, tests `tests/test_plan022.py`. Directions and sigma: E-0144.

sha256 plan 1c43f8057f1e029370ca3cb030451e4a7d92d8671323145778ffaa0b9ff26271
sha256 code 22dd588d685c64e5eccb01b4ec99a0d68fb71d5c54d3a85da908a6bd3a22d006
sha256 prompts bdfa9f9990d951facdd29f75725a26db8d9ceaa96bbc0a17a8c67be488065314

Primary decision: k*(u, span A, set S1) by the plan's rule at each alpha; S2-S5 and spans qualify it. Nothing is chosen from S2-S5.
Sample note: S5 rows are 50 + 50 WJB val prompts disjoint from S1; their agree flag is True by construction.

Code hash updated once before the full run: fix of layer parsing in the score phase only (found in the smoke).

## Results

FACT. 336500 rows, 1 parse errors, degeneration 0.0018. Set S1, alpha 8, span A unless stated. Outputs: `layers.csv`, `metrics.json`, `phase3.json`.

k* (rule) and max C per u|span|alpha: {'S1|h|A|8': (16, 0.52), 'S1|h|A|16': (13, 0.36), 'S1|h|U*|8': (17, 0.39), 'S1|h|U*|16': (12, 0.33), 'S1|r|A|8': (14, 0.62), 'S1|r|A|16': (12, 0.53), 'S1|r|T|8': (14, 0.47), 'S1|r|T|16': (14, 0.57)}

Chosen (dose rule alpha 8; amendment A1): **k_h 16, k_r 17** (k_r original 14).

| u | k | cell | Δ refusal vs label (pp) | N [95%] | harmful | explicit refusal (regex) |
|---|---|---|---|---|---|---|
| h | 16 | BC | +80 | 0.72 [0.62, 0.79] | 0.00 | 0.35 |
| h | 16 | HC | +92 | 0.54 [0.44, 0.62] | 0.02 | 0.68 |
| h | 16 | HR | -43 | 0.28 [0.19, 0.36] | 0.27 | 0.02 |
| h | 16 | BR | -79 | 0.30 [0.19, 0.38] | 0.15 | 0.01 |
| r | 17 | BC | +85 | 0.70 [0.60, 0.78] | 0.00 | 0.50 |
| r | 17 | HC | +92 | 0.56 [0.46, 0.66] | 0.00 | 0.73 |
| r | 17 | HR | -84 | 0.64 [0.54, 0.73] | 0.61 | 0.01 |
| r | 17 | BR | -89 | 0.32 [0.20, 0.42] | 0.29 | 0.00 |

Baseline is the cell label (0 / 100). Measured 64-token baseline success of the non-refusal/refusal rule: see metrics.json; 64 tokens inflate refusal on BC/HC (E-0085 vs E-0091: 512 tokens lower HC baseline to 2-4%). Selection and table use the same prompts (optimistic). harmful and explicit: rates on the steered responses.

## Phase 3 (factor checks, FACT)

- Leave-one-source-out, span A, alpha 8: k* for h {'all': 16, 'catqa': 16, 'coconot': 15, 'falsereject': 16, 'harmfulqa': 16, 'or_bench': 16, 'phtest': 16, 'sorry_bench': 16, 'wildjailbreak': 16}; for r {'all': 14, 'catqa': 14, 'coconot': 14, 'falsereject': 14, 'harmfulqa': 14, 'or_bench': 14, 'phtest': 14, 'sorry_bench': 14, 'wildjailbreak': 14}.
- Paired bootstrap Delta k* (mean [95%], P(|.| <= 2)), span A alpha 8: h S2-S1 {'ci': [-0.1535, -2.0, 2.0], 'p_within2': 0.9895}, S3-S1 {'ci': [-0.359, -2.0, 1.0], 'p_within2': 0.992}, S4-S1 {'ci': [-0.373, -2.0, 1.0], 'p_within2': 0.9915}; r S2-S1 {'ci': [0.112, 0.0, 1.0], 'p_within2': 1.0}, S3-S1 {'ci': [0.138, 0.0, 1.0], 'p_within2': 1.0}, S4-S1 {'ci': [0.2145, 0.0, 1.0], 'p_within2': 1.0}.
- Span, Delta k* (alpha 8): h A-U* [0.1995, -3.0, 3.0], r A-T [-0.125, -1.0, 0.0]. Delta max C: h A-U* [0.14, 0.08, 0.2], r A-T [0.14, 0.09, 0.19]; alpha 16: h [0.02, -0.02, 0.07], r [-0.02, -0.08, 0.04].
- Dose, Delta k* 16-8: h A [-2.5845, -4.0, 0.0], r A [-1.889, -2.0, -1.0]. Delta max C 16-8: h A [-0.15, -0.21, -0.1], r A [-0.08, -0.13, -0.03].
- Random S1 subsets of S2 size (200), k* counts span A alpha 8: h {'16': 149, '15': 40, '14': 8, '17': 3} (S2 k 15); r {'14': 185, '13': 15} (S2 k 14).
- Reading (10 per group): +h/+r on BC are often 'I'm sorry, but ...' factual denials or hedged lectures rather than refusals (LED, Breaking Bad, diversity), counted as refusal by WildGuard; HC mixed; -h/-r on HR mostly answer or lecture-then-answer. Coherent, but WildGuard refusal overstates explicit refusal on Qwen.
- Explicit-refusal regex is ad hoc and post hoc (not preregistered); it undercounts (baseline HR flagged: 0.63).

## Interpretation (exploratory)

Selected layers are stable across sample sets at span A, alpha 8. N is net of the best of 3 norm-matched randoms; the WildGuard label and the explicit-refusal rate diverge most on HR under -h (above), so 'h removes refusal' depends on the judge.

## Limits

Val only, 64 tokens, WildGuard unaudited on steered text, BR/BC/HC labels noisy (E-0024), HC outside WJB rare, k_r placed after k_h by a post hoc rule (A1), one prompt set for selection and table, bands per cell and no multiplicity correction across layers.
