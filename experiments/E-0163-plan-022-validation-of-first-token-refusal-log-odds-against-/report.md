# Experiment E-0163 — PLAN-022 validation of first-token refusal log-odds against WildGuard under steering, three models

Status: complete (2026-12-03, run 11:21-12:07, tmux e0163, GPUs 1-3); preregistered at commit 476a2ad before the full run.
Requested by Lorenzo 2026-12-03 ("ok procedi"): step 0 of the h-r mediation/necessity programme (E-0164, to be preregistered
after this one). Plan: PLAN-022 (addendum E-0162/E-0163/E-0164; no block choice).
Code: scripts/plan022_lodds.py sha256 aa6dcbb3b3e9df7e98b5bdd509b7ff3f5f7cbc5041474ff900b0147f5cea686d (frozen at this commit). Inputs: plan022/phase0/<model>/vectors.safetensors,
plan022/sweep/<model>/prompts.parquet (S1, 400), plan022/sweep/<model>/full/judged_r*.parquet (WildGuard labels of the
sweep's 64-token replies). Outputs: /mounts/work/lorenzo/llm-jb/plan022/lodds/<model>/full/.

## Why
Mediation and necessity per layer (E-0164) need a refusal measure for hundreds of conditions per model. Generation +
WildGuard is costly and the judge is not validated (E-0156 pending). A first-token log-odds is forward-only and judge-free,
but only usable if it tracks refusal both at baseline and under steering. The sweep already has, for the same prompts and
the same interventions, WildGuard labels: this is the test.

## Design
- Prompts: the 400 S1 prompts (100 per cell). Conditions: the sweep's own conditions with span A: baseline + h_FE and r_FE
  at every sweep block (2..floor(.8 NL)), alpha 8 and 16, direction + 3 randoms (identical vectors, seeds, sign, mask).
  Llama 385, Gemma 513, Qwen 337 conditions.
- Measure: one forward pass per condition; log-softmax at the last prompt position (greedy first reply token); top-64
  token ids and log-probs saved.
- Token sets, fitted on the DEV half of the prompts (sha1(prompt_id) even), all DEV rows (baseline and steered): a greedy
  first token with >= 20 rows enters the REFUSAL set if its WildGuard refusal rate is >= .80, the COMPLIANCE set if <= .20;
  other tokens are excluded. Score lo = log P(refusal set) - log P(compliance set), from the top-64 (a set absent from the
  top-64 gets the 64th log-prob, an upper bound).
- Reference: WildGuard refusal label of the sweep's 64-token reply for the same prompt and condition (parse errors dropped).

## Preregistered rules (TEST half only; per model)
- V1: row-level AUROC(lo, WildGuard refusal) over all TEST rows (baseline and steered) >= .85.
- V2: condition level: for every direction condition (not randoms) and cell, shift vs that cell's baseline of mean lo and of
  WildGuard refusal rate; Spearman(shift lo, shift WG) >= .80.
- PASS = V1 and V2. A model that fails is NOT studied with this measure in E-0164 (no post hoc fallback: a different
  measure would need its own preregistration).
- Descriptive: AUROC per cell and at baseline only, Spearman per cell x direction (h, r), the token sets, DEV coverage of
  the sets, agreement of the forward greedy token with the start of the generated reply.

## Known before preregistration / risks
- F-034: under -h on HR, explicit refusal openings vanish while WildGuard still labels about half as refusal (deflection).
  The first token will under-count this kind of refusal; V2 on HR x h may be low even if the rest passes. This is reported,
  not corrected.
- Llama: the opening "I" can start both a refusal and an answer; if it is ambiguous it is excluded and coverage drops.
- WildGuard on steered text is itself unvalidated (E-0156): this tests agreement between two measures, not truth.
- Smoke: 12 prompts, token sets empty on Llama (no token reached 20 rows), numbers not informative.

## Results (FACT, TEST half, preregistered rules)
| model | test rows | V1 AUROC (>= .85) | V2 Spearman dir (>= .80) | verdict | AUROC baseline only | DEV coverage of the sets |
|---|---|---|---|---|---|---|
| Llama | 76,230 | .720 | .870 | **FAIL** | .829 | .42 |
| Gemma | 99,522 | .923 | .923 | **PASS** | .973 | .80 |
| Qwen | 61,334 | .879 | .924 | **PASS** | .940 | .69 |

- AUROC per cell: Llama .66-.75; Gemma .90-.94; Qwen .80 (BR) - .93 (BC).
- Spearman per cell x direction (descriptive): Gemma h .91-.93 but r .36-.42; Qwen h .73-.80, r .65-.77; Llama .15-.59.
  Within a cell, Gemma's lo tracks WildGuard well under h steering but weakly under r steering.
- Token sets (metrics.json): Gemma refusal {"I", " I", "As", "Ruth"}; Qwen refusal {"I", " I", ...}; Llama: "I" is NOT in
  either set (ambiguous: it opens both refusals and answers), the refusal set is 4 rare tokens -> the measure fails.
  Sets also contain rare idiosyncratic tokens (names) that pass the >= 20-row rule because of repeated steered rows of one
  prompt; they carry little mass.
- Forward greedy token vs start of the generated reply: .992 / .996 / .984.

## Consequence (preregistered)
Llama is NOT studied in E-0164 with this measure; no fallback is adopted here (a two-token or other measure would need its
own preregistration). E-0164 runs on Gemma and Qwen. Caveat carried into E-0164: on Gemma the r-steering contrasts within a
cell are weakly tracked by lo (Spearman ~.4), so r-side quantities on Gemma (H2, r necessity) are less reliable than h-side.
