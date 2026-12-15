# Experiment E-0187 — PLAN-027 follow-up, go/no-go: does a compact set of modules after the push (MLP 16-19) carry the downstream r shift of h perp r? (Qwen, prefill only)

Status: preregistered 2026-12-08, before any data of this experiment. Requested by Lorenzo 2026-12-08 ("si procedi con
il test sulla GPU 4"), as the go/no-go step of the proposed upstream-path experiment (corridor vs shared exit).
Plan: [PLAN-027](../../research/plans/active/PLAN-027-component-path-h-to-r.md) follow-up (joint restoration of MLPs
16-19, listed in NEXT after E-0178). Parent: E-0178 (single module MLP 16: LOCAL_R_SENSITIVITY_ONLY, F-036).
Code: scripts/e0187_pathfreeze.py; runner /mounts/work/lorenzo/llm-jb/plan027/run_e0187.sh MODEL GPU smoke|dev.
Outputs: /mounts/work/lorenzo/llm-jb/plan027/qwen25_7b_instruct_nosys/e0187/. **Development prompts only (the E-0178 dev
set, 400 EST); no generation; the test split and the reserve are not read.**

## Question
The r clamp of E-0177 resets r at every downstream block, so it blocks any refusal ("shared exit"). Before building the
dissociation experiment (close a corridor, compare h with a direct r push and with c), check whether a corridor exists:
does removing only the extra r write of MLP 16-19 together remove most of the downstream r shift of the h push, or do
later modules rebuild it from the push that remains in the residual stream (E-0178 limit 7)?

## Design (Qwen2.5-7B-Instruct, no system prompt; l = 16; 28 blocks)
- E-0178 setup: push s * 8 * sigma_h(16) * h perp r(16) on prompt tokens, prefill only; readout = r projection at the
  input of block 27, last prompt token, aligned (s = +1 BC/HC, -1 BR/HR), sigma_r(27) units, minus base.
- r-write freeze of a set P at every real prompt token, u0 = base output of the same prompt:
  rfreeze u -> u - ((u - u0).r(k+1)) r(k+1) (only the extra write along r is removed);
  qfreeze_j u -> u - ((u - u0).r(k+1)) q_j(k+1), q_j = E-0172 D seeds (unit, orthogonal to r and h perp r): same size,
  orthogonal direction; control = mean over j = 1..3.
- Sets: **P1 = MLP 16-19 (primary)**; P2 = attention + MLP 16-19; PALL = attention + MLP of blocks 16-26 (upper bound).
- Conditions (24): base; h; h + r clamp (E-0177); for each set: h + rfreeze, h + qfreeze_1..3; r push (alpha_r 2 *
  sigma_r(16), the E-0177 behaviour-matched dose) with + rfreeze(P1), + qfreeze_1..3(P1); rnd1..3 (equal norm to h).
- Bootstrap over prompts stratified by cell, 2000 draws, seed 2187.

## Preregistered rules
share_h(P) = [mean_j dr(h + qfreeze_j P) - dr(h + rfreeze P)] / dr(h).
- **NOT_READABLE** if the lower bound of dr(h) - max_j dr(rnd_j) <= 0.
- **GO** if the lower bound of share_h(P1) >= .5: MLP 16-19 carry at least half of the downstream r shift; the
  dissociation experiment (behaviour; h vs r push vs c; fresh prompts) is worth preregistering.
- **STOP** if the upper bound of share_h(P1) < .5: no compact early corridor at module level; the paper stays on
  "privileged input to a shared refusal pathway"; report the result.
- **INCONCLUSIVE** otherwise (reported to Lorenzo; no automatic follow-up).
Descriptive (no verdict): share_h for P2 and PALL; share of the h shift removed by the r clamp; share_r(P1) for the r push
and share_h(P1) - share_r(P1) (preview of the dissociation, prefill only, r endpoint only); per-module extra r write
(h minus max random, sigma_r(k+1)) for every block 16-26, extending the E-0178 loc beyond blocks 16-19; applied
displacement; residual reconstruction error.

## Known before these rules
E-0178 (dev and confirmation, all numbers): loc scores MLP 16 .64, MLP 18 .57, MLP 19 .49, MLP 17 .45 sigma_r(k+1), attention
.06-.11; restoring MLP 16 alone removes .175 (dev) / .065 (conf) sigma_r of a 2.6 / 2.35 shift beyond controls; r-only
reinsertion of MLP 16 raises r .57 / .53. No joint intervention on several modules has been run.

## Limits
Prefill only and r endpoint only: GO is necessary, not sufficient, for a behavioural corridor. One model. Dev prompts
already used for E-0178 selection. The freeze leaves the push itself in the residual stream (by design: the question is
whether later modules rebuild r from it). Module level, not heads.

## Freeze (2026-12-08 18:45, before the dev run)
- sha256: e0187_pathfreeze.py f767072bf2c2dc4036c38b9b393c16d53b6e82520b8173f2f533ea8549843b8e; run_e0187.sh 8a404ab8c69c50cda1c3951a5eade3ae146272a5aa8742f269b2408f031024d1; imports plan025_pilot.py b1e7d7324d6de733... (Hooks, E-0172),
  plan027_component.py 12e5af92046a6e85... (qvecs, E-0178), plan022_behav.py / plan022_meanabl.py (setup, batches; as E-0178).
  Dev prompts plan022/confirm/qwen25_7b_instruct_nosys/prompts.parquet 7696e447ea8ba4f4... (E-0178 dev, 7696e447...).
- Smoke (8 prompts, GPU 4): run and score end to end; residual reconstruction max rel. error .010, median .006.
  Smoke values are not evidence and were not interpreted. Note (implementation, fixed now): in multi-module sets the
  applied displacement of rfreeze and qfreeze is not identical, because each module's (u - u0).r depends on the
  interventions upstream of it (smoke mean per token: P1 .87 vs .96-.97); the realised displacement is reported.
- Compute: GPU 4, tmux `e0186` window `e0187`.

## Results (2026-12-08 18:45; dev, 400 prompts x 24 conditions, prefill; rules applied unchanged)
Outputs: plan027/qwen25_7b_instruct_nosys/e0187/dev/ (metrics.json copied here). Reconstruction max rel. error .012.

**Verdict: GO.** share_h(P1 = MLP 16-19) = .583 [.568, .598] (lower bound >= .5). Gate: h - max random 2.03 [1.92, 2.14].

| set | share of h's downstream r shift removed beyond q controls |
|---|---|
| P1 MLP 16-19 | .583 [.568, .598] |
| P2 attention + MLP 16-19 | .672 [.656, .688] |
| PALL attention + MLP 16-26 | .905 [.898, .912] |
| r clamp (E-0177), for reference | .982 [.979, .986] |

Prefill r shift (sigma_r(27)): h 2.60; h + rfreeze P1 1.04 vs qfreeze 2.38/2.66/2.64; P2 .79; PALL .01; r clamp .05.
Realised displacement per token: rfreeze P1 .96 vs qfreeze 1.07-1.09 (controls slightly larger).

**Descriptive, dissociation preview (prefill, r endpoint):** the same freeze removes the same share of the downstream r
shift of the behaviour-matched **r push** (alpha_r 2): share_r(P1) = .582 [.570, .594]; share_h(P1) - share_r(P1) =
.001 [-.016, .019]. r push shift 1.57; + rfreeze P1 .63; + qfreeze 1.44/1.62/1.57.

Per-module extra write along r(k+1) (sigma_r(k+1); h / h minus max random / r push): MLP 16 .94/.67/.62, 17 .75/.48/.63,
18 .78/.60/.60, 19 .71/.52/.47, 20 .80/.51/.60, 21 .65/.52/.42, 22 .69/.57/.44, 23 .62/.44/.37, 24 .53/.44/.26,
25 .52/.38/.28, 26 .48/.38/.27; attention .02-.20 throughout.

## Interpretation (Claude; to review)
- FACT: the downstream r shift of the h perp r push is built by the MLPs after the push, cumulatively (every MLP 16-26
  writes extra r; freezing all of them removes 90%); MLP 16-19 alone carry 58%. Attention contributes little.
- FACT: those MLPs write extra r also when the push is along r itself, at a similar size, and the joint freeze removes the
  same share (.58) of the r push's downstream shift.
- INTERPRETATION: the "corridor" found here is not harm-specific at the r endpoint. The MLPs after block 16 behave as an
  r amplifier: they write r both when they read h perp r (conversion: the push has no r component at injection) and
  when r is already present (amplification). By the GO rule, a behavioural dissociation with the direct r push as
  comparator is now expected to come out SHARED, at least for the r endpoint.
- What remains open: whether the conversion step (MLPs reading h perp r and writing r) is specific relative to other
  r-orthogonal refusal-related directions (c); and whether freezing P1 attenuates the behavioural effect (E-0178: a single
  module did not).

