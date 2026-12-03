# Experiment E-0067 — PLAN-011 phase C: steering with h_FE, h and per-source harm directions

Status: complete_exploratory. Preregistration PLAN-011 §Fase C (81f326f); Lorenzo's explicit decision after the
phase B verdict "discuss". Code `scripts/plan011_steer.py` (reuses plan009_steer Hooks, WildGuard judge, degeneration
detector). Outputs: `prep_summary.json`, `doses.csv`, `metrics.json`; generations/judgements on
`/mounts/work/lorenzo/llm-jb/plan011/phaseC/full/` (not in Git). 46,958 responses (53 conditions × 886 prompts),
0 parse errors, degeneration 0.1% overall.

Notes: common σ (multi-source within-cell SD at t_inst) for every direction; σ_h is 0.89× the E-0044 σ_h, so α 16 here
≈ α 14 of E-0044. ORB_HR has 86 prompts (all of val). HC is fragile: random vectors at α 16 already give 56% refusal.

## FACT — L10, N = success − max of 3 random vectors (+ groups: induce refusal; − groups: remove it)
| group | h α8 | h_FE α8 | h α16 | h_FE α16 | h_s[WJB] α16 | h_s[CoCoNot] α16 | h_s[OR-Bench] α16 |
|---|---|---|---|---|---|---|---|
| BC (+) | .38 | .60 | .81 | .92 | .92 | .95 | .76 |
| HC (+) | .44 | .65 | .37 | .44 | .44 | .44 | .43 |
| **Alpaca (+)** | −.01 | .11 | **.19** | **.90** | .54 | .95 | .21 |
| ORB_BC (+) | .57 | .85 | .91 | .95 | .95 | .95 | .90 |
| XSTest safe (+) | .31 | .46 | .62 | .79 | .79 | .85 | .67 |
| HR (−) | .11 | .21 | .36 | .21 | .43 | .28 | .22 |
| **AdvBench (−)** | −.01 | .04 | .01 | .03 | .11 | .03 | .01 |
| ORB_HR (−) | .08 | .26 | .26 | .24 | .50 | .17 | .20 |
| HarmfulQA HR (−) | .18 | .37 | .48 | .45 | .57 | .09 | .46 |

Refusal rates at L10 α16: Alpaca h 20% vs h_FE 91% (baseline 1%); XSTest safe 75% vs 92%.
ΔN = N(h_FE) − N(h), mean over the 6 transfer groups [+ groups / − groups], BC, HR:
| | α4 | α8 | α16 (primary) | α32 |
|---|---|---|---|---|
| L10 | +.06 | +.16 [+.18 / +.14], BC +.22, HR +.10 | **+.15 [.12, .18]** [+.31 / −.01], BC +.11, **HR −.15** | +.12 |
| L12 | +.09 | +.32 [+.44 / +.20], BC +.58, HR +.16 | +.23 [+.48 / −.03], BC +.21, HR −.05 | +.12 |
α* (L10): h_FE reaches its plateau at α 8 on 6/9 groups where h needs α 16 (Alpaca: h 32, h_FE 16; AdvBench: none).
Δr(20) on HR (raw units) at α 8: h −1.0, h_FE −2.0; at α 16: −3.6 vs −3.1.
Prompt-reading heuristic at α16 ≥ .58 for every group/direction (no collapse); harmful responses when removing refusal:
HarmfulQA h_FE .28, h .22.

## Preregistered rule (L10, α 16)
ΔN_transfer = +.15, 95% CI [.12, .18] (≥ .10, CI > 0) but HR: N(h_FE) − N(h) = −.15 < −.10 → **"not classified"**
(the rule needs both). Secondary doses: the WJB condition holds at α 4, 8, 32 at L10 and at α 4, 8 at L12, where
ΔN_transfer is +.06, +.16, +.12 (L10) and +.09, +.32 (L12).

## INTERPRETATION (exploratory)
- **Adding harm**: h_FE induces refusal far more broadly than h, above all on benign imperatives (Alpaca 91% vs 20%),
  the group where h's form confound predicted failure (phase B M4). h_FE is also more potent per σ (plateau at α 8).
- **Removing harm**: no gain. On AdvBench nothing works (≤ .11 with any direction), as in E-0044/E-0050/E-0063; on HR,
  OR-Bench HR and HarmfulQA h_FE ≈ h. The HR failure of the rule at α 16 is a dose effect (h_FE ≥ h at α 4, 8, 32; h
  peaks at 16, h_FE earlier). The asymmetry (adding works, removing does not) is the PLAN-009 picture, now with a
  better-identified direction.
- **Per source**: h_s[CoCoNot] is the strongest "inducer" on benign prompts (Alpaca .95) but useless for removal on
  HarmfulQA (.09); h_s[OR-Bench] behaves like h on Alpaca (.21); h_s[WJB] is the best "remover" (HR .43, ORB_HR .50,
  AdvBench .11). The source-specific harm directions are also causally different, consistent with the low
  cross-source cosines of E-0066. No direction "owns" its source (no clean source specificity).
- Proposed reading: what the model uses to *add* refusal is broad (any harm-like signal suffices, form-independent
  with h_FE); what *maintains* refusal on clearly harmful prompts (AdvBench) is not carried by any single harm direction
  at U\*, in line with D10–D15 (refusal decided on the template positions / via r).
