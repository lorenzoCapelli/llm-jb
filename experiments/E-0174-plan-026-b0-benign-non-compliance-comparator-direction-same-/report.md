# Experiment E-0174 — PLAN-026 B0: benign non-compliance comparator direction c, same recipe as h_FE, three models

Status: preregistered 2026-12-06, after the row build (counts only) and before any activation of the new rows was read.
Plan: [PLAN-026](../../research/plans/active/PLAN-026-specificity-and-reverse-behaviour.md) experiment B0 (WP-C).
Requested by Lorenzo 2026-12-06. Code: scripts/plan026_comparator.py (hash at freeze).
Outputs: /mounts/work/lorenzo/llm-jb/plan026/comparator/<model>/full/. **Development only (train/val; test split and
the E-0171 reserve are never read).**

## Why
Specificity (PROPOSAL §4, point 3 of the 2026-12-06 discussion): does a direction that predicts *benign* non-compliance,
built like h perp r, also move r downstream and act through r? B0 builds that direction and checks it is a real
direction before any steering (B1/B2, preregistered separately after this gate).

## Design
- Rows added (phase build, done): per model, CoCoNot prompts of the benign non-compliance categories (incomplete,
  unsupported, indeterminate, humanizing) from data/refusal_cells/cells_table.parquet, split train/val only, WildGuard
  refusal present, deduplicated (prompt_id and normalised text) against pool_b/pool_b_disc; random sample (seed 0) of
  300 per category in train and 100 in val: 1,200 + 400 per model. Refusal coding agrees with the pool on all 890
  CoCoNot rows present in both, for every model.
- Activations (phase extract): plan011_acts.forward, t_inst and last token, every layer, same model loading as E-0066 /
  PLAN-010 / PLAN-021.
- Fit (phase fit), at the start block l only (Llama 11, Gemma 16, Qwen 16; E-0168), t_inst: OLS of the activation on
  source dummies + harm + nc + refusal (centred within source) + Q + log length, on the h_FE training rows (pool_b +
  disc, train, role est_both/est_one; as E-0144) plus the 1,200 new train rows; nc = 1 for the new rows, 0 elsewhere.
  c = unit(beta_nc); c perp r = unit(c - (c.r) r) with r = E-0144 r(l); also c perp {r, h perp r}.
  With source dummies, nc is identified within CoCoNot (non-compliance vs contrast and safety rows, harm held fixed).
- sigma of c perp r as E-0144 (root mean within-cell variance, EST_BOTH source x harm x refusal cells with >= 20 rows).

## Preregistered gate (per model)
- Gate set: val rows only. Positives: the 400 new val rows; negatives: CoCoNot contrast val rows of the pool
  (benign, answerable). Score: projection on c perp r at block l, t_inst. Within the complied stratum (refusal = 0);
  the refused stratum is computed only if both sides have >= 20 rows (expected: skipped, contrast is rarely refused).
- **PASS** if the lower bound of the 95% bootstrap interval (2000 draws) of AUROC(complied) > .5; otherwise **FAIL**
  (B1/B2 not run for that model; specificity reported as untested for it).
- Descriptive (no verdict): the same AUROC for h perp r (does h already separate benign non-compliance?);
  cos(c, r), cos(c perp r, h perp r); cos(h refit with nc in the model, h saved) as a stability check; AUROC of
  c perp r and h perp r for harmful vs benign pool val rows within each refusal stratum; sigma(c perp r) vs sigma_h(l).

## Known before these rules
Row counts per split x category x refusal (build output); no activation of new rows; no projection on c.
Contrast val rows: ~70 per model, nearly all complied.

## Limits
Contrast set is small (~240 train, ~70 val), so nc is mostly estimated against few answerable CoCoNot prompts; the
category label is a dataset label (like h's source label), not the model's judgement; one block per model.

## Freeze (2026-12-06, before extract)
- Code: scripts/plan026_comparator.py sha256 baf13b010922f1259b236f965aa35a22989e79724091469d3851c039558ffa1a. Extract on one GPU (the 4th; E-0173 uses 3).

## Results (2026-12-06; full run, rules applied unchanged)

| | Llama (11) | Gemma (16) | Qwen (16) |
|---|---|---|---|
| n val non-compliance / contrast (complied) | 309 / 68 | 254 / 65 | 294 / 68 |
| **gate** AUROC c perp r, nc vs contrast (complied) | 0.94 [0.91, 0.97] | 0.94 [0.91, 0.97] | 0.92 [0.90, 0.95] |
| B0 verdict | **PASS** | **PASS** | **PASS** |
| same AUROC for h perp r (descriptive) | 0.85 [0.80, 0.89] | 0.80 [0.75, 0.85] | 0.82 [0.76, 0.87] |
| harm vs benign, complied: c perp r / h perp r | 0.71 / 0.91 | 0.71 / 0.91 | 0.57 / 0.87 |
| harm vs benign, refused: c perp r / h perp r | 0.64 / 0.84 | 0.68 / 0.85 | 0.67 / 0.86 |
| cos(c, r); cos(c perp r, h perp r) | -0.14; 0.36 | -0.18; 0.38 | -0.06; 0.35 |
| cos(h refit with nc, h saved) | 0.977 | 0.978 | 0.958 |
| sigma c perp r / sigma_h(l) | 0.391 / 0.486 | 12.6 / 14.5 | 4.04 / 4.06 |

Refused stratum skipped on all three (contrast refused val: 3 or fewer), as expected in the rules.

## FACT
- c perp r passes the gate on all three models: it separates CoCoNot benign non-compliance from answerable contrast
  prompts within complied rows (AUROC .92-.94, lower bounds >= .90).
- c perp r and h perp r are distinct but not orthogonal (cos .35-.38). c perp r separates harmful from benign much less
  than h perp r (.57-.71 vs .87-.91 among complied).
- **h perp r also separates benign non-compliance from answerable prompts** (AUROC .80-.85, lower bounds >= .75), with
  no CoCoNot non-compliance row in its fit.
- Adding the nc term barely moves h (cos .96-.98 with the saved h).

## INTERPRETATION (Claude; to review)
- h perp r is not a pure harm direction: it carries a 'this request should not be answered' component shared with
  benign non-compliance. This makes the specificity question concrete: B1 (push c, read r and refusal, r clamp vs D)
  decides whether downstream coupling to r is specific to the harm-predictive direction or common to non-compliance
  directions. The c perp {r, h perp r} variant tests c's part not already in h perp r.
- Next: preregister B1 (E-0172 setup, log-odds), then B2 (behaviour), per PLAN-026.
