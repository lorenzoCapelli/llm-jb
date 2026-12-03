# Experiment E-0162 — PLAN-022 symmetric h perp r and r propagation grid, three models

Status: complete_exploratory (2026-12-02, run 19:44-20:34, tmux e0162, GPUs 1-3); preregistered 2026-12-02 at commit 96f931e before the full run.
Requested by Lorenzo 2026-12-02 ("procedi e usa tmux"), after the discussion on how to show that h acts on r and not the reverse.
Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md), addendum E-0162 (no layer choice; not an amendment of A1-A5).
Code: scripts/plan022_propgrid.py sha256 aba4a216b4eb22d7b5d274dd3d1f529764b5c8dbd11f85eac5a2c5f5f60e9c2b (frozen at the preregistration commit). Inputs: plan022/phase0/<model>/vectors.safetensors
(source-label h_FE, r_FE, sigma per block), plan022/sweep/<model>/prompts.parquet (S1, 400 = 100 per cell),
reports/figures/plan022_layers/auc_per_layer_h_r.csv sha256 c74f65abab18f4e292addf6afaca7ac0172726df71417ba36bf762062f104350.
Outputs: /mounts/work/lorenzo/llm-jb/plan022/propgrid/<model>/full/ (proj.npy, prompts.parquet, meta.json, grid.csv, metrics.json).

## Why
F-034 / E-0149 / E-0150 show that pushing h perp r at k_h moves r downstream. They do not show the order h -> r: the blocks
k_h < k_r are imposed by amendment A1, and with r injected at k_r > k_h, h(k_h) cannot move by construction. The only r -> h
test (E-0045, Llama, old h) had the same limit; Gemma and Qwen were never measured. This experiment measures both
directions on the same grid of (injection l, readout m) without choosing any block.

## Design
- Directions per block k (input of block k): r(k) = unit r_FE(k); hp(k) = unit(h_FE(k) - (h_FE(k).r_FE(k)) r_FE(k)) (same
  definition as the AUROC figure; renormalised, unlike E-0149's non-renormalised h perp r).
- Admitted blocks (fixed now): AUROC(h perp r) >= .80 AND AUROC(r) >= .80 in the csv above. Llama 11-31, Gemma 14-41,
  Qwen 14-27. Injection l: every admitted block except the last; readout m: every block > l (pairs analysed: m admitted).
- Interventions: at the input of block l, span A (every real prompt token, first token included), prefill only:
  src h: s * alpha * sigma_h(l) * hp(l); src r: s * alpha * sigma_r(l) * r(l); s = +1 on BC/HC, -1 on HR/BR; alpha 8 and 16;
  3 unit Gaussian randoms (seeds 1009/2003/3001, sweep seeds) at the same norm for each (src, l, alpha).
- Readout: projection on r(m) and hp(m) at the input of block m, at the last prompt token and at t_inst.
- Per prompt, aligned shift d = s * (x_cond - x_base) / SD_base(m, pos, read), minus the direct (geometric) component
  alpha * sigma(l) * <v, u_read(m)> / SD_base (what the injected vector contributes through the residual stream alone).
- Net effect N(l, m) = mean_prompts(d_dir) - max over the 3 randoms of mean_prompts(d_rnd). CI95: bootstrap over prompts
  stratified by cell, 1000 draws, max of randoms recomputed per draw.
- A(l, m) = N for src h read r (h -> r). B(l, m) = N for src r read hp (r -> h).

## Preregistered rules (per model)
- Primary: alpha 8, readout at the last token, pairs (l, m) with l, m admitted and m > l.
- A pair is ORDERED if A lower bound > 0 AND (B lower bound <= 0 OR B < A / 3).
  A pair is CONTRARY if B lower bound > 0 AND B >= A. Otherwise (both > 0, neither dominates; or neither > 0) it is neither.
- H_ord (h acts on r and r does not act on hp) SUPPORTED if ORDERED pairs > 50% of pairs; CONTRADICTED if CONTRARY pairs
  > 50%; otherwise INCONCLUSIVE. Reported per model; no pooling across models.
- Secondary (same rule, reported, not decisive): alpha 16; readout at t_inst.
- Descriptive: per-cell N (BC, HC, HR, BR), N by lag m - l, cos(r(l), r(k_r)) and cos(hp(l), hp(k_h)) (whether the
  injected object is the same across depth), heatmaps l x m for A and B with a common colour scale.
- No multiplicity correction across pairs (the rule is a majority over pairs); three models, declared.

## Known before preregistration
- E-0149/E-0150/E-0151: h perp r at k_h moves r at the readout block; E-0045: no specific r -> h on Llama (readout only above
  the injection block, old WJB h).
- Smoke (8 Llama prompts, 2 injection blocks, 50 bootstrap draws) was run to check the code and its verdict was printed
  (alpha 8 last token: ORDERED on all 39 pairs of the smoke). On 8 prompts it is not evidence; the rules above were
  written before the smoke and not changed after it.
- Code checks on the smoke: shift at every m < l exactly 0 (causality of the hook); at m = l the shift equals the expected
  push alpha * sigma * <v, u> to 3 decimals for direction and randoms.

## Limits
Validation prompts only (S1, the sweep set), 100 per cell; representation-level only (no generation, no refusal); the
admission rule uses the AUROC computed on PLAN-022 evaluation rows; A and B are in different units (SD of r vs SD of hp)
and doses are 8 sigma of each direction's own spread, so the 1/3 ratio compares standardised effects, not equal norms;
directions are re-estimated per block (cos across depth reported); Qwen and Gemma k_h/k_r only enter the cos report.

## Execution
Runner /mounts/work/lorenzo/llm-jb/plan022/run_propgrid.sh 1,2,3 (tmux e0162; log plan022/logs/propgrid.out): Qwen done 20:00, Llama 20:08, Gemma 20:34.
Code unchanged from the preregistration commit (sha256 aba4a216...). Artifacts A-0846..A-0860 in artifacts/manifest.jsonl.
Figures: reports/figures/plan022_propgrid/propgrid_{a8,a16}_{last,tinst}.{png,pdf,csv} (scripts/plot_plan022_propgrid.py).

## Results (FACT)

### Primary (alpha 8, last token, preregistered rule)
| model | pairs | ORDERED | CONTRARY | verdict | median A (h->r) | median B (r->h) |
|---|---|---|---|---|---|---|
| Llama | 210 | 160 | 12 | **SUPPORTED** | +.29 | -.43 |
| Gemma | 378 | 355 | 16 | **SUPPORTED** | +.56 | -.54 |
| Qwen | 91 | 88 | 1 | **SUPPORTED** | +.66 | -.45 |

### Secondary (same rule, not decisive)
alpha 8 at t_inst: Llama SUPPORTED (109/210), Gemma INCONCLUSIVE (168/378 ordered, 115 contrary), Qwen INCONCLUSIVE (41/91, 29 contrary).
alpha 16 at last: SUPPORTED on all three (111/210, 342/378, 90/91). alpha 16 at t_inst: Llama INCONCLUSIVE (44/210), Gemma SUPPORTED (201/378), Qwen SUPPORTED (69/91).

### Decomposition (descriptive, alpha 8, last token, mean over admitted pairs, direct component removed, not net of randoms)
| model | A: h perp r push, read r (dir / 3 randoms) | B: r push, read h perp r (dir / 3 randoms) |
|---|---|---|
| Llama | +.35 / +.03, +.13, +.14 | -.18 / -.21, -.24, +.10 |
| Gemma | +.45 / +.06, +.05, +.05 | -.37 / -.04, -.20, -.18 |
| Qwen | +.65 / +.13, +.15, +.12 | -.34 / -.14, +.01, +.19 |
Per cell, A dir is positive in all four cells on all models (largest on HR: .64/.70/.85); B dir is negative in all four cells (largest on HC: -.29/-.70/-.62).

### B is not zero: it is negative (POST HOC, not in the preregistered rule)
Of the ORDERED pairs, almost all have B significantly < 0 (CI upper < 0): 159/160, 346/355, 85/88. Because N subtracts the
MAX of the randoms, a negative N is not conservative. With the mirror convention (dir minus the MOST NEGATIVE random,
bootstrap CI upper < 0): Llama 76/210, Gemma 305/378, Qwen 45/91 pairs. With the symmetric post hoc criterion |B| < A/3
and A > 0: 17/210, 27/378, 21/91 pairs.

### Shape (from the heatmaps)
A > 0 for injection blocks up to about l 18 (Llama), 30 (Gemma), 22 (Qwen) and fades (Llama slightly negative) when h perp r
is injected later. B < 0 across the grid; on Qwen strongest near the diagonal (l 16-18, m 18-19, about -2.5 SD).
Own-direction persistence (median N): h perp r -> h perp r 1.03 / -.48 / 1.26, r -> r 1.31 / 1.15 / 1.50 (Gemma damps an
injected h perp r downstream below its direct push).

## Checks
- [x] causality: shift at every m < l exactly 0; at m = l equal to the direct push (smoke, all conditions).
- [x] randoms norm-matched per (src, l, alpha); direct component subtracted for direction and randoms.
- [x] code frozen at the prereg commit; metrics recomputed from saved proj.npy.
- [ ] no-leakage: not applicable to model-internal propagation; prompts are the S1 validation set used in the sweep.

## Interpretation
INTERPRETATION: By the preregistered rule, H_ord is SUPPORTED on all three models: pushing h perp r raises r downstream
(same sign, well above randoms), while pushing r does not raise h perp r. But the rule's premise "r does not act on h"
holds only on Llama. On Gemma, and partly on Qwen, pushing r LOWERS h perp r beyond every random (305/378 and 45/91 pairs
under the conservative convention). The asymmetry is of sign, not of presence: h feeds r positively, r feeds h perp r
negatively or not at all. That is consistent with h upstream of r (r cannot create the harm signal), and not with a
pure one-way chain on Gemma/Qwen. Candidate accounts, untested: competition for downstream write capacity (a larger r
component reduces what later blocks write along h perp r), or negative feedback from the refusal decision.
The h -> r coupling is limited to an early/mid injection window, as in the steering sweep.

## Conclusion
support (H_ord by the preregistered rule), with the qualification above: a specific negative r -> h perp r effect on
Gemma and Qwen, not anticipated by the rule.

## Counterevidence / anomalies
- Secondary at t_inst is INCONCLUSIVE on Gemma and Qwen at alpha 8 (many CONTRARY pairs): the order is clean at the last
  token, where r is read, but not at the request token.
- Llama alpha 16 at t_inst: INCONCLUSIVE, median A < 0.
- A and B are in different standardised units; doses are 8 sigma of each direction's own spread.

## Impact
Findings: candidate addition to F-034 (with Lorenzo's approval). Next: decide with Lorenzo whether the negative r -> h
effect deserves its own preregistered test (e.g. clamp h perp r under r steering and check refusal; or norm-matched
non-r pushes with the same refusal effect).
