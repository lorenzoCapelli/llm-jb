# State — 2026-11-30

## Scope (decision, Lorenzo, 2026-11-30)
Branch `three-model-core` keeps only what exists for Llama-3-8B-Instruct, Gemma-2-9B-it and Qwen2.5-7B-Instruct.
Everything else is in the local git tag `archive/pre-three-model-core` (restore: `git checkout archive/pre-three-model-core -- <path>`). REGISTRY.csv column
`archive_tag` marks the archived experiments; FINDINGS.md rows carry ARCHIVED / PARTLY ARCHIVED. Not pushed.

| phase | Llama | Gemma | Qwen |
|---|---|---|---|
| multi-source cells (D-0001) | E-0001 | E-0001 | E-0001 |
| WJB four cells | E-0024 | E-0058 | E-0136 |
| directions h, r, h_FE, r_FE | E-0042, E-0066 | E-0071 | E-0137 |
| causal layer sweep | E-0043 | E-0073 | E-0138 |
| harm steering | E-0044, E-0067 | E-0075 | E-0139 |
| r steering | E-0045 | E-0076 | E-0141 |
| r clamp under harm steering | E-0046 | E-0078 | E-0142 |
| all-val h vs random pushes | E-0118 (input E-0091) | E-0118 (input E-0094) | E-0140 |

All exploratory, validation only, WildGuard unaudited on steered text; findings F-016, F-033.

## Git history (decision, Lorenzo, 2026-12-03)
`main` was squashed to a few commits. The full pre-squash history (every `git_commit` SHA cited in experiment.yaml,
REGISTRY.csv and reports) is kept in the git tag `archive/pre-squash`; resolve a SHA with `git show <sha>` once that tag
is present locally (`git fetch origin tag archive/pre-squash` if it was pushed).

## Known non-uniformity
- Llama: `h_dir="p9"`; its sweep (E-0043) and clamp (E-0046) use the WJB h, Gemma and Qwen use h_FE. An h_FE clamp with
  source-label directions exists for Llama and Gemma only (E-0087/E-0090, E-0093/E-0096, archived).
- Directions at phases 1-4 are cell-derived; E-0118/E-0140 use source-label directions (512 tokens; phases 2-4: 64).
- Llama-only code branches remain inside shared scripts: Zhao/HARC, hTA and robustness variants in plan009_steer.py,
  plan009_clamp.py, asym014_pool_steer.py; plan011_fe.py reads Zhao references for Llama from /mounts/work.
- Generated data (.local, artifacts/, /mounts/work/lorenzo/llm-jb) untouched; manifest.jsonl kept whole.

Full history before this date: `git show archive/pre-three-model-core:context/STATE.md`.
