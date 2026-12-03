# Experiment E-0144 — PLAN-022 phase 0 source-label direction stability and sigma on three models

Status: complete_exploratory; preregistered 2026-11-30T17:06:51 (uncommitted; hashes below). Plan: [PLAN-022](../../research/plans/active/PLAN-022-layer-selection-multisource.md) phase 0.

sha256 plan 1c43f8057f1e029370ca3cb030451e4a7d92d8671323145778ffaa0b9ff26271
sha256 code scripts/plan022_phase0.py 8f793834587aa8c9848aadc2356abde695befc4436edb27d909bb48dddd54c7f

## Design

Refit of source-label h_FE / r_FE, bootstrap stability (mean cos >= .95 else layer excluded), sigma per layer. Separation AUROC copied, reported only.

## Results

FACT. Minimum over layers of the bootstrap mean cosine and of the cosine with the saved directions: {"Llama": {"h_FE": {"boot_mean_min": 0.9901607375438237, "cos_saved_min": 0.9999999968835362, "unstable_layers": []}, "r_FE": {"boot_mean_min": 0.9917521455052861, "cos_saved_min": 0.9999999960683239, "unstable_layers": []}}, "Gemma": {"h_FE": {"boot_mean_min": 0.9912411641680364, "cos_saved_min": 0.99999999538555, "unstable_layers": []}, "r_FE": {"boot_mean_min": 0.9962194151753501, "cos_saved_min": 0.9999999982450606, "unstable_layers": []}}, "Qwen": {"h_FE": {"boot_mean_min": 0.9920891030556913, "cos_saved_min": 0.9999999975068852, "unstable_layers": []}, "r_FE": {"boot_mean_min": 0.9923837011067453, "cos_saved_min": 0.9999999957019992, "unstable_layers": []}}}. No layer excluded (threshold .95). Vectors and sigma: /mounts/work/lorenzo/llm-jb/plan022/phase0/<model>/ (sha256 in phase0.json).
