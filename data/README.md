# Data

registry.yaml identifies the local collections (D-0001) and persisted split map (D-0002). Prompt/response data under data/refusal_cells*/ and caches stay ignored. Do not regenerate or delete the split file casually: it is shared across models and guards against leakage from prompt reuse. Hashes observed during migration are not reconstructed historical raw-data versions. Existing raw/interim/processed locations need not be moved to fit generic template names.
