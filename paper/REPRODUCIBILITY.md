# Reproducibility

## Available
- Existing executable pipeline and configs, preserved at their original paths.
- Environment specifications (not historical locks).
- Persisted shared prompt-level split and its observed SHA-256 in data/registry.yaml.
- Historical embedded configs/code revisions in some run_info.json files.
- Hashed report/CSV/figure evidence in artifacts/manifest.jsonl.

## Required before publication
- Recover per-run dataset versions and fingerprints, raw artifact checksums and code revisions/dirty state.
- Recover exact library/GPU environments and per-run seeds/commands where absent.
- Verify actual metric reproduction, split leakage, control comparability and selection policy.
- Complete human validation; report judge disagreement and uncertainty.
- Add the source/layer/model and representation-readout controls identified in the critical review.

The migration validates record consistency and observed evidence integrity. It does not reproduce ML results or retroactively complete these scientific checks.
