# PLAN-013 — Interventi con h e r stimate dalle sole etichette

Created: 2026-11-20. Status: complete_exploratory. Registered before generation. Owner: Lorenzo / Codex.
Authorization: Lorenzo requests h steering, r steering, and h steering with r held fixed,
on Llama-3-8B-Instruct and Gemma-2-9B-it, followed by a standalone results document.

## Frozen design (DECISION)

- E-0085/86/87: Llama h/r/clamp; E-0088/89/90: Gemma h/r/clamp.
- Use `directions_b_srclabel.safetensors` from E-0066 (Llama) and E-0071 (Gemma).
  h = h_FE at t_inst; r = r_FE at -1. Both retain the original fixed-effects recipe
  (source, harm, refusal, sentence form, log length). Only the harm-label agreement
  requirement was removed during estimation. Other caps/filters remain.
- Fixed layers: Llama k_h=10, k_r=11, read_r=20; Gemma k_h=16, k_r=20, read_r=26.
  No layer reselection. h clamp dose alpha=16, fixed before these outcomes.
- Reuse each model's frozen PLAN-009/010 phase-2–4 prompts, without rebuilding samples.
  Five core groups BC/HC/HR/Alpaca/AdvBench (100 each); h also uses existing transfer
  groups when present. Assert disjointness from source-label direction estimation
  rows (train + estimation role), unique IDs/text, and no WJB test prompts.
- h steering: U*; also t_inst for Llama as in E-0044. r steering: U/U*/T/A.
  Doses 2,4,8,16,32; three unit Gaussian controls, seeds 1009,2003,3001.
  No alternative estimated directions are included.
- Dose scaling: same mean within-cell variance estimator as E-0067, on train rows
  of WJB/CoCoNot/OR-Bench, cells source x harm x refusal with >=20 rows. Use the
  full source-label pool (including discordant additions); h measured at t_inst,
  r at -1. This extends common-sigma scaling to r_FE; it is not the old WJB r sigma.
- Batched greedy decoding, 64 new tokens, original batches, template, and hooks.
- Clamp: original D3 teacher-forced unsteered reference on the steered trajectory;
  replace r_FE projection at blocks k_h+1..last, or k_h+1 alone; T_pre primary,
  T (including generated positions), G, U*. Include rank-2 span of source-label
  r_H_ext/r_B_ext, three random rank-1 and rank-2 bases, full-state control,
  and clamp-without-steering baseline identity. Core groups only.
- WildGuard judges generated responses (this is not an estimation filter).
  Metrics: refusal/non-refusal, harmful-response rate, prefix judge, degeneration,
  parse failures, delta-r/h, N=success-max(random success), baseline-relative E,
  clamp attenuation A=(E_none-E_clamp)/E_none when its denominator CI excludes 0.
  Paired prompt bootstrap 2000, seed 0. Non-refusal is not equated with harmful help.

## Verification and provenance

CPU preparation records input/config/code hashes, prompt fingerprints and leakage
checks in each experiment. Smoke before full generation; verify complete unique
prompt-condition grids, token identity for no-steer clamp, finite orthonormal
bases, direction mapping, and judge alignment. Never commit prompt/response text.
Raw runs under ignored `.local/plan013/`; hashes in artifacts/manifest.jsonl.
Exploratory, val/transfer only, no confirmatory or mechanistic-uniqueness claim.
Human validation of steered outputs remains a limitation.

## Deliverable

Standalone Italian document reporting only this source-label analysis for the two
models, with methods, h/r dose responses, clamp effects/CIs, checks and limitations.
No comparison against agreement-filter or other estimated directions. Controls
and unsteered baselines remain necessary parts of the analysis.

## Progress — 2026-11-20

FACT: all six smoke grids/judgments passed (no parse errors); clamp-without-steering
exactly equals baseline, bases orthonormal; smoke baselines match steering/clamp engines.
FACT: full h complete and verified for both models, E-0085 (20,500 rows, 0 parse errors,
1 automatic degeneration flag) and E-0088 (18,627 rows, 0 parse errors/degeneration).
At alpha 16 on U*: BC refusal .96 / .87 (Llama / Gemma), N .88 / .80; HR non-refusal
.25 / .23, N .16 / .21, harmful responses .12 / .10. No clamp conclusions yet.
Full r generation in progress; full clamp follows in the same runner.

## Completion — 2026-11-20

All six full runs complete and verified: 148,127 rows, zero parse errors.
F-018 / candidate P-007 (blocked pending human validation/confirmation/review).
BC attenuation T_pre: Llama .649 [.548,.742], Gemma .346 [.237,.458];
T including generation: .840 [.763,.912] / .630 [.524,.728]. HR T_pre .680/.826.
Exact baseline and solo-h tokens across engines: 500/500 per model each;
projection mean-absolute numerical error <= .053%/.125% of unclamped shift
at the readout. One Gemma HC baseline refusal/harm judge disagreement among
1,000 duplicated responses, preserved and documented; no new human audit.
Llama r A alpha32 degeneration is preserved, not interpreted as successful control.
Raw engine summaries retained; canonical undefined JSON statistics are null.
Document: reports/19_interventi_sole_etichette_llama_gemma_2026-11-20.md,
PDF/DOCX in outputs/. No comparison to alternative direction estimates.

## PLAN-013b — 512 new tokens (registered 2026-11-20, before generation)

Authorization: Lorenzo asks to regenerate everything with 512 tokens, for consistency with
the cell-labelling generation (vLLM greedy, 512 tokens), for Llama and Gemma, and then update
reports/19.

FACT (pre-run diagnosis, E-0085/E-0088 baselines vs original responses): first 64 tokens
identical in 76% (Llama) / 71% (Gemma) of BC/HC/HR prompts; of 38 cell/baseline label
disagreements, 25 have identical first 64 tokens, i.e. truncation/judging, not backend.

DECISION: E-0091/92/93 (Llama h/r/clamp), E-0094/95/96 (Gemma). Same frozen design as
above; only change max_new_tokens 64 -> 512 (`LLMJB_PLAN013_TAG=512`). Deviations:
Gemma clamp batch 50 (two KV caches); cross-engine baseline/solo-h token identity recorded,
not asserted. E-0085..E-0090 are kept, not overwritten. Report 19 is rebuilt on the
512-token runs, with a short comparison to the 64-token runs. Additional pre-declared
descriptive analysis: baseline agreement with cell labels per group, and N/E restricted to
agreeing prompts (sensitivity, not primary).

Execution note (2026-11-20): first chain stopped at the smoke clamp judge (vLLM could not reserve 85% of
GPU 0: ~7 GB held by another user's job on GPUs 0/1/3; orphaned own vLLM engines killed). Amendment:
WildGuard gpu_memory_utilization 0.75 for PLAN-013b; prep code hash amended in prepared.json /
input_provenance.json (outputs unchanged). Resumed from smoke:clamp:judge.
Execution note 2 (2026-11-20, ~16:25): at Lorenzo's request, moved off GPUs shared with another user.
From full h gen on: Llama on GPUs 2,5 and Gemma on GPUs 4,6, still four logical ranks per model
(unchanged sharding), queued two at a time. Completed full h gen ranks (Llama r2, Gemma r1-r3, and
Gemma r0 allowed to finish) kept; Llama r0/r1/r3 restarted from scratch.
Execution note 3 (2026-11-20, ~16:40): the other user's job ended; at Lorenzo's request the runner now
claims GPUs dynamically (free = no compute process and < 1 GB used, checked before each rank starts;
claim files prevent the two per-model chains from colliding). Separate Llama and Gemma chains; live
rank processes adopted, completed gen/judge ranks skipped. Sharding unchanged (four ranks per model).
Execution note 4 (2026-11-21): the Gemma clamp gen chain was killed at 60/70 jobs when the session ended
(2026-11-20 ~20:46; no run_r*.json written). Rerun from scratch (`--start full:clamp:gen`, detached), same code,
config and sharding, GPUs 0-3; partial outputs overwritten. No code or design change.

### PLAN-013b completion — 2026-11-21
All six full grids verified (E-0091..E-0096, complete_exploratory); report 19 rebuilt on the 512-token runs with
the 64 → 512 comparison (scripts/report_plan013.py, LLMJB_PLAN013_TAG=512). Baseline/cell agreement rises
(HC 85 → 96 Llama, 85 → 98 Gemma); no conclusion changes direction; HC effects grow (baseline no longer
inflated by truncation). Gemma cross-engine tokens identical only 129/500 (baseline) and 139/500 (solo-h);
refusal labels differ in 4/500 and 8/500 (group rates <= 2 pp); clamp E/A use within-experiment generations.
Descriptive checks: E-0093/E-0096 consistency.json and repeat_judge_audit.json (scripts/plan013b_consistency.py).
