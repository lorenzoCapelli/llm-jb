# Experiment registry

REGISTRY.csv assigns E-0001 through E-0016 to historical evidence groups imported on 2026-10-29. Each directory has an experiment.yaml (JSON syntax, valid YAML), report.md and metrics.json evidence index. Historical metrics remain in the original CSV/JSON reports; empty primary metric fields mean no new scalar was selected.

Every record is `historical_provenance_incomplete`. No original timestamps, datasets, dirty states or environment locks were invented. Observed hashes do not prove original-run provenance. New substantive experiments must use `python3 scripts/new_experiment.py "title"`, fill the plan before running, and update the record with actual outputs and checks. Do not reuse historical IDs.
