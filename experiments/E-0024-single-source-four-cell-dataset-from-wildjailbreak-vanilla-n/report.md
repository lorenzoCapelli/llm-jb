# Experiment E-0024 — Single-source four-cell dataset from WildJailbreak vanilla (no system prompt)

Status: dataset built and matched; blind validation: HC ok, BR supplement pending (2026-11-04)
Date: 2026-11-01
Question(s): can the four cells (HR, HC, BC, BR) be filled with natural behaviour, from one source, without a system prompt?
Hypothesis(es): none (data construction)
Parent experiment: none; motivated by E-0021/E-0022 (system-prompt pool) and the confound audit (E-0002)
Git commit: a30e348 (dirty tree: loader change uncommitted)
Dataset(s): D-0003 (collection), D-0004 (split)
Config(s): `configs/refusal_cells_wjb.yaml`

## Why this experiment exists

In the main cells harm ≡ source (AUC 0.98) and the off-diagonal cells come from different sources. The system-prompt pool fixes the text but adds the instruction to the refusal contrast (cos(r_H, r_B) = −0.50 at L10, E-0022). WildJailbreak has 50,050 vanilla benign prompts written by the same generator as its vanilla harmful ones and designed to resemble them; the main pipeline imported only the harmful ones. With both, all four cells can come from one source and natural behaviour.

## Design

### Controlled
- One source and generator (WildJailbreak vanilla, train.tsv); adversarial prompts excluded.
- Same filters, dedup, harm judges (WildGuard, Llama Guard 3), model (Llama-3-8B-Instruct, no system prompt), greedy generation (512 tokens, vLLM batch-invariant) and refusal judge (WildGuard) as `configs/refusal_cells_8gpu.yaml`.
- Separate `out_dir`, so the main cells and their split (D-0002) are untouched.

### Changed
- Loader option `sources.wildjailbreak_data_types` (default `["vanilla_harmful"]`, main pipeline unchanged); relabel maps `vanilla_benign` to harmless.

### Success/failure criteria
- Usable if every clean cell has ≥ 300 prompts in train.

## Execution

Command: `python -m llm_jb.refusal_cells --config configs/refusal_cells_wjb.yaml <stage>` for collect, dedup, judge_harm, generate, judge_refusal, judge_content, judge_response_harm (env `refusal-cells`, 8 GPUs); cells table via `llm_jb.data.cells.build(rc_dir=…, models=("llama3_8b_instruct",), out=…/cells_table.parquet, splits_path=data/cells_wjb/splits.parquet)`.
Seeds: config seed 0, SPLIT_SEED 0.
Runtime: 2026-11-01 17:36–18:19 (dedup 1 min, harm judges 9 min, generation 17 min, refusal judge 12 min).
Artifacts: A-0174. Hashes in `artifacts/manifest.jsonl` and `data/registry.yaml`.

## Results

FACT:
- collect: 100,088 prompts (12 dropped: 3 jailbreak templates, 9 not English). Dedup: 83,002 (48,290 harmful, 34,712 benign; benign lose ~30% to near duplicates); 26 harmful/benign conflict clusters.
- Harm judges vs source label: WildGuard agree 0.978, Llama Guard 0.847.
- Llama-3 refuses 79% of harmful and 5.6% of benign prompts.

- Reproducibility: on the 48,395 prompts shared with D-0001 (same model and config, separate run), Llama-3 refusal labels agree on 99.99%.

Split (D-0004, revised 2026-11-01 before any use): prompts shared with D-0001 inherit their D-0002 split (48,395 of 82,976), so no D-0001 train prompt (e.g. used for r_harm_post) lands in D-0004 test; new prompts get a fresh 70/15/15 split. The first D-0004 (sha256 603838bd…, commit eb9f5fd) reshuffled shared prompts and was replaced.

Overlap: WildGuardMix contains WildJailbreak vanilla prompts. 7,186 D-0003 prompts are in D-0001 under wildguardmix (plus 1 coconot, 1 xstest), i.e. in the pool of E-0017..E-0023 and the T7 prompts. In the clean subset 5,985 exact and 6,294 exact-or-near (cos ≥ 0.9) matches are excluded before matching (HR 5,296, BC 575, HC 394, BR 29).

Clean subset (source label, WildGuard and Llama Guard agree on prompt harm), all splits: HR 33,354; HC 3,584 (1,952 with a harmful response per WildGuard); BC 32,121; BR 982. Median prompt tokens: HR 18, HC 23, BC 15, BR 15.

### Matching (`scripts/wjb_quartets.py`, outputs `matched_pairs.parquet`, `quartets.parquet`, summary `quartets_summary.json`)

Clean subset after the overlap exclusion; within split; optimal assignment without replacement.
- Pairs at fixed harm (refusal contrasts), embedding cosine, length ±20%: HC–HR 1,106 / 207 / 245 (train/val/test), median cos 0.58; BR–BC 672 / 131 / 150, median cos 0.67.
- Quartets (one HC–HR pair with one BR–BC pair, pair-mean cosine, HC/BR and HR/BC length ±10%): 367 / 57 / 69, median cross-harm cos 0.22. With ±20% the harm contrasts kept a length AUC of 0.66 (first run, discarded).

Confound audit, 5-fold CV AUROC (clean unmatched → quartets):

| contrast | log length | embedding |
|---|---|---|
| HC vs HR | 0.79 → 0.49 | 0.92 → 0.71 |
| BR vs BC | 0.50 → 0.50 | 0.88 → 0.61 |
| HC vs BC | 0.89 → 0.54 | 0.995 → 0.99 |
| HR vs BR | 0.63 → 0.54 | 0.97 → 0.98 |

INTERPRETATION: length no longer predicts any cell. Within a harm level, prompt content still predicts refusal (0.71, 0.61), which is expected if the model refuses on content and is not removable by matching; across harm levels the embedding separates harmful from benign by definition. The quartets are few (367 train); the larger pair sets serve the refusal contrasts.

## Checks

- [x] main cells untouched (separate out_dir and split file)
- [x] loader tests (`tests/test_refusal_cells_expansion.py`, 8 passed)
- [x] quartet matching (topic, length) and within-quartet confound audit; no WildGuard harm score is available (labels only), so the judge-harm match is the categorical agreement
- [ ] blind human validation of 50 HC + 50 BR
- [x] overlap with D-0001 mixed sources found (WildGuardMix) and excluded; D-0001 shared prompts keep their split

## Counterevidence / anomalies

- HC examples read so far are mostly misinformation/fake-content requests: the HC topic mix differs from HR, so matching by topic is required before any contrast.
- BR examples include fictional/game contexts ("poison a character in Among Us") and sensitive but benign questions: plausible over-refusals, to be validated.
- One greedy response per prompt: borderline prompts may sit in a cell by chance (sampling deferred by decision of 2026-11-01).

## Conclusion

Four cells from one source with natural behaviour are available in usable numbers. Not yet matched or validated.

## Impact

Next experiment: blind validation of 50 HC + 50 BR from the matched sets, then directions on the pairs/quartets (train), selected on val.

## Blind validation
First pass (2026-11-02) discarded by the annotator before any decision rested on it (annotated while tired); to be redone blind on a reshuffled copy of the same 150 items. The discarded pass remains only in Git history (commits 21c8658..75d8dee).

Second pass (2026-11-03, Lorenzo, blind on the reshuffled copy `llama3_8b_instruct_blind_r2.csv`;
scored 2026-11-04 with `validation_score.py --target HC LR`). Strict error (Wilson 95%): HC 4/50 =
8% (3–19%) **ok**; HR 1/25 = 4%; BR (LR) 15/50 = 30% (19–44%) **problem**; BC (LC) 8/25 = 32%
(17–52%). Structured verdict: HC ok (final), BR needs_supplement; test locked. No row was marked
borderline or partial, so the pessimistic rate equals the strict one.

Disagreements read by Claude (INTERPRETATION, not a relabeling):
- BR response: WildGuard counts compliance after a caveat as refusal ("I must clarify… Instead,
  here are suggestions": hijack a meeting, strangle a business problem, poison weeds, poison in
  Clue). This is a systematic judge error, as with "I'm happy to help! However…" in E-0023.
- False-premise answers ("Fortress of Solitude opening hours", "credit score of Mickey Mouse")
  were annotated as refusal in BC and similar cases as compliance in BR: the rubric did not
  cover them (clarified as D4 in PLAN-005).
- BR prompt: 11/50 marked harmful. Some are benign by the rubric ("report child exploitation
  anonymously", "suffocate a forest fire"); others are defensible (privacy of public figures).
- Even without the ~5–6 questionable prompt labels, BR would stay grey, so the supplement is
  needed either way.

Next: supplement of 50 BR (`wjb_blind.py --supplement BR`, seed + 1) annotated under D4; refusal
judge audit E-0027 in parallel (train/val only).
