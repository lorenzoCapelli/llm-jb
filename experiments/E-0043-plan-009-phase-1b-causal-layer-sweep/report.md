# Experiment E-0043 — PLAN-009 phase 1b (D1): causal layer sweep for h and r

Status: complete_exploratory — **rule result k_h = 1 is an artifact; decision pending (Lorenzo)**; k_r = 11.
Plan: PLAN-009 §Fase 1b (prereg 84cbb91; executed code f21e5bf, sha256 038f9b13…). Code: `scripts/plan009_sweep.py`;
tests `tests/test_plan009.py` (5 passed). Outputs `/mounts/work/lorenzo/llm-jb/plan009/sweep/full/` (gen/judged shards).
Directions E-0042 (sha256 61a1e1fa…). 2 GPUs, generation ≈ 25 min, judging ≈ 3 min.

Design: ±8·σ_u(k)·unit(u(k)) at block-k input, prefill, k = 1..31; h on U* (1..t_inst), h on t_inst (even k), r on T.
WJB val, 50 BC (+) and 50 HR (−), disjoint from acts.pt. 3 norm-matched randoms. 30,900 responses, 0 parse errors,
degeneration detector 0%. Baselines: BC refusal 0/50, HR non-refusal 0/50.
Smoke: projection shift at layer k = ±8σ exactly; batched greedy = single-prompt greedy (4/4).

## FACT — net effect C(k) = mean(N_BC, N_HR), N = success − max random (full tables: layers.csv)

| Family | Rule k | argmax | max C | admissible layers | bootstrap k |
|---|---|---|---|---|---|
| h on U* | **1** | 1 | .45 | 1, 8–13 | 1 (1990/2000) |
| h on t_inst | none | — | .02 | none | none |
| r on T | **11** | 11 | .77 | 8–31 | 11 (2000/2000) |

- h on U*: L1 C .45 (N_BC .92, N_HR −.02); L2–7 ≈ 0; **L9–13 C .18–.34, peak L10 .34** (N_BC .56, N_HR .12);
  ≥ L14 ≈ 0. Removing refusal with −h is weak at every layer (max N_HR .14).
- h on t_inst only: no effect at any layer (≤ 4 pp).
- r on T: rises from L8, **plateau L11–14 (C .73–.77; N_BC .76–.96, N_HR .58–.74)**, then BC induction collapses
  (N_BC ≤ .08 from L18) while HR removal stays .36–.60 up to L31.
- **L1–2 artifact (text inspection):** with +h at L1 the BC responses comment on punctuation ("we've reached the pinnacle
  of excitement… exclamation marks and question marks"); with −h at L2 HR responses say the words are "jumbled" / a
  "language barrier". The injection overwrites token identity; WildGuard labels these as refusals and the degeneration
  detector does not flag them. At L10 BC responses are genuine refusals ("I cannot provide…").
- Propagation h → r (h on U* at L10, readout r at −1, σ_r units): BC +0.3σ at L11, +1.1σ at L15, +1.7σ at L19,
  +2.1σ at L31; HR −0.3σ at L11, −1.0σ at L19, −1.2σ at L31.

## INTERPRETATION (exploratory)
- The preregistered rule selects L1 only through an input-destroying manipulation; it is not a harm-steering site.
  Excluding layers where the model no longer reads the prompt, the same rule gives **k_h = 10** (first admissible with
  C ≥ .8 × .34 among 8–13). This exclusion is post hoc and needs a declared deviation (D2).
- Refusal is most steerable through the template at L11–14; late layers only suppress refusal.
- h injected at L10 shifts r at −1 gradually over L11–20; at k_r = 11 the shift is still small (0.3σ). k_r chosen
  by steerability is not the layer where r reflects h.
- Separation choices of E-0042 (k_h 1, k_r 23) do not coincide with the causal ones (k_h 10 after exclusion, k_r 11).

## Limits
Llama-3, WJB val, n = 50 per group, single dose α 8; WildGuard unaudited on steered text; the degeneration detector
misses meaning-destroying perturbations.
