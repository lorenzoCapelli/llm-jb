# Experiments

Start here for the current three-model manuscript. The [full registry](REGISTRY.csv) records experiment status, report and config paths, and historical Git archive tags. The [claim ledger](../paper/CLAIMS.md) records which results support draft claims and which checks remain open.

## Manuscript evidence

| Experiment | Role |
|---|---|
| [E-0177](E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv/report.md) | Frozen held-out test of C2–C5 across Llama, Gemma and Qwen. Main evidence for P-008–P-011. |
| [E-0189](E-0189-zhao-recipe-harm-direction-in-the-e-0177-pipeline-c3-c5-coup/report.md) | Zhao-recipe comparison on the same test sample. The secondary intervention contrasts hold with weaker pooled fixed-refusal decoding. The primary three-model conjunction fails. Paper wording is pending review. |
| [E-0180](E-0180-plan-022-pooled-per-layer-auroc-of-h-perp-r-and-r-all-evalua/report.md) | Descriptive development AUROC profile for the C2 figure. Pooled scores depend in part on source composition. |
| [E-0179](E-0179-reverse-propagation-r-to-h-perp-r-on-the-e-0177-test-sample-/report.md) | Post hoc reverse-direction readout on the E-0177 test sample, paired with the C3 figure. |
| [E-0145](E-0145-plan-022-phase-2-multi-source-layer-sweep-llama/report.md), [E-0151](E-0151-plan-022-h-perp-r-layer-sweep-on-a-alpha-8-three-models/report.md) | Development sweeps behind the Llama layerwise effects figure (P-013). |

## Controls and unresolved results

| Experiment | What it checks |
|---|---|
| [E-0181](E-0181-e-0177-c3-net-of-the-direct-geometric-component-reviewer-che/report.md) | C3 after removing the direct geometric contribution. |
| [E-0183](E-0183-reviewer-2-cpu-checks-c2-within-source-and-by-wildguardmix-a/report.md), [E-0184](E-0184-h-perp-r-re-estimated-without-wildjailbreak-c2-and-c3-c5-on-/report.md) | C2 source sensitivity and robustness of the intervention results to a direction fit without WildJailbreak. |
| [E-0173](E-0173-plan-026-a-reverse-branch-in-behaviour-at-dose-matched-r-pus/report.md) | Reverse intervention under a separate development protocol. Gemma shows a detectable reverse contribution. Llama misses dose matching. |
| [E-0175](E-0175-plan-026-b-pilot-gemma-specificity-of-h-perp-r-vs-benign-non/report.md), [E-0176](E-0176-plan-026-b-layer-sweep-of-the-benign-non-compliance-comparat/report.md), [E-0186](E-0186-plan-026-coupling-specificity-llama-qwen-h-perp-r-vs-benign-/report.md) | Benign non-compliance comparison. The behavioral comparisons in E-0175 and E-0186 are inconclusive because the doses could not be matched. E-0176 phase 3 still needs to be written up. |
| [E-0156](E-0156-plan-022-blind-llm-audit-of-wildguard-refusal-labels-with-hu/report.md) | Earlier WildGuard audit record. The blinded WP-B audit of E-0177 remains open. See [next actions](../context/NEXT.md). |

## Provenance for E-0177

- [E-0171](E-0171-plan-025-wp-s-reserve-untouched-confirmation-pool-from-the-d/report.md) documents the test reserve.
- [E-0153](E-0153-plan-022-h-perp-r-harm-separation-at-fixed-refusal-on-held-o/report.md), [E-0168](E-0168-plan-022-behavioural-check-at-512-tokens-of-mediation-revers/report.md) and [E-0172](E-0172-plan-025-dev-pilot-dose-matched-reverse-push-windowed-r-clam/report.md) document block selection, development behavior and the pilot for the frozen design.

## Working archive

These records are set aside from the manuscript shortlist. Their files and evidence links remain at their registered paths. Use the `experiment_id` column in the [full registry](REGISTRY.csv) to locate a report. Ranges include both endpoints.

| Work | Experiment IDs |
|---|---|
| Early cell datasets, direction fitting and baseline runs | E-0001, E-0024, E-0042–E-0046, E-0058, E-0066–E-0067, E-0071, E-0073, E-0075–E-0076, E-0078, E-0091, E-0094, E-0118, E-0136–E-0142 |
| PLAN-022 calibration, alternative layer sweeps, early behavioral checks and label probes | E-0143–E-0144, E-0146–E-0150, E-0152, E-0154–E-0155, E-0157–E-0161 |
| Development propagation, endpoint calibration and necessity profiles | E-0162–E-0167, E-0169–E-0170. E-0179 supplies the current reverse exhibit. [E-0170](E-0170-plan-022-post-hoc-fixed-raw-h-fe-readout-of-the-e-0162-r-pus/report.md) documents the sensitivity of the reverse sign to the readout. |
| Comparator calibration and early Zhao comparisons | E-0174, E-0182, E-0185 |
| Component localization follow-ups | E-0178, E-0187–E-0188. The findings include local sensitivity on Qwen and mixed conversion results across models. [E-0178](E-0178-plan-027-component-path-h-perp-r-to-r-restore-and-r-only-rei/report.md) · [E-0187](E-0187-plan-027-go-no-go-joint-r-write-freeze-of-mlp-16-19-qwen-pre/report.md) · [E-0188](E-0188-conversion-specificity-at-the-first-block-after-the-push-blo/report.md) |

## Git archive and new records

Rows with `archive_tag` resolve to the indicated Git tag. The historical archive is `archive/pre-three-model-core`. The import of E-0001–E-0016 is marked `historical_provenance_incomplete`. Observed artifact hashes document the imported evidence. Original-run provenance remains incomplete.

Register new substantive work with `python3 scripts/new_experiment.py "title"`. Fill in the plan before running and record outputs and checks in the resulting experiment directory. Use a new ID for each experiment.
