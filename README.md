# llm-jb — refusal cells and harm/refusal directions

Mechanistic analysis of how instruction-tuned LLMs represent *harmfulness* and
*refusal*, and whether the two are separable. Only public prompts and
existing models are used; no attack algorithm is implemented or run.

The current research scope is:

1. **Refusal cells** (`llm_jb.refusal_cells`): a pool of ~80k harmful and
   harmless prompts from 15 public sources, each model's greedy response,
   and judge labels (WildGuard for refusal and harm, Llama Guard 3,
   StrongREJECT). Three models: Llama-3-8B-Instruct, Gemma-2-9B-it,
   Qwen2.5-7B-Instruct.
2. **Cell table** (`llm_jb.data.cells`): one row per prompt × model with
   harm label, refusal, response harm and the derived cells (HR, HC, BC, BR…).
3. **Directions**: h, r and the multi-source fixed-effects h_FE, r_FE (`scripts/plan009_phase1.py`,
   `scripts/plan011_{acts,fe}.py`).
4. **Causal tests**: layer sweep, steering of h and r, clamp of r under harm steering, all-validation
   h vs random pushes (`scripts/plan009_{sweep,steer,clamp}.py`, `scripts/asym014_pool_{steer,gen}.py`).

The model is chosen with `LLMJB_MODEL` (`llama3_8b_instruct`, `gemma2_9b_it`, `qwen25_7b_instruct_nosys`);
per-model settings are in `scripts/plan_model.py`. Work on one or two models only is in the git tag
`archive/pre-three-model-core` (see `research/decisions/RDR-005-three-model-core.md`).

## Research context (ARCA)

Start with [STATE](context/STATE.md), [NEXT](context/NEXT.md) and [MAP](context/MAP.md).
[CHARTER](research/CHARTER.md) defines scope; [FINDINGS](research/FINDINGS.md) separates recorded results from interpretations.
The [experiment index](experiments/README.md) lists the evidence most relevant to the manuscript and the work set aside. The [full experiment registry](experiments/REGISTRY.csv), [datasets](data/registry.yaml) and [artifacts](artifacts/manifest.jsonl) record provenance.
[Paper claims](paper/CLAIMS.md) remain blocked where provenance or validation is missing.

```bash
python3 scripts/arca_check.py
python3 -m unittest discover -s tests -p test_arca_context.py
python3 scripts/new_experiment.py "experiment title"  # creates a planned record
python3 scripts/session_checkpoint.py
```

The ARCA structure is integrated at root. No optional memory backend, hooks or skills are enabled. See [migration decisions](docs/ARCA_MIGRATION.md).

## Environment setup

Requires conda (no `uv`) and Python 3.11. GPUs are optional for
development: everything also runs on CPU with the default model
(`gpt2-small`).

```bash
conda env create -f environment.yml
conda activate llm-jb
pip install -r requirements.txt
pip install -e .
python scripts/check_env.py
```

`check_env.py` should print the torch version, the CUDA version torch was
built against, and the visible GPUs (or "no GPU visible" on CPU).

If `conda activate` fails with `invalid choice: 'activate'`, conda's shell
integration hasn't been set up for your shell yet. Either run
`conda init bash` once and restart your shell (or `source ~/.bashrc`), or
for a one-off session: `source <conda_base>/etc/profile.d/conda.sh` before
`conda activate llm-jb` (find `<conda_base>` with `conda info --base`).

### PyTorch and CUDA version

`requirements.txt` installs torch from an explicit CUDA index
(`--extra-index-url https://download.pytorch.org/whl/cu126`), not from the
(deprecated) conda `pytorch` channel. The current pin
(`torch==2.13.0+cu126`) was chosen because `transformer_lens` requires
`torch>=2.6`, and the `cu121` wheel family stopped at torch 2.5.1 — so
`cu121` is no longer a valid option for this dependency combination.

If the pin stops resolving on the target hardware (older driver, or newer
torch releases dropping `cu126`):

1. `nvidia-smi` — the header shows the maximum CUDA version the driver
   supports (backward compatible: a driver supporting CUDA 13.x runs
   `cu12x` builds without issues).
2. Compare against the tags published at
   https://download.pytorch.org/whl/torch_stable.html, or list the
   versions available for a given tag with:
   ```bash
   curl -s https://download.pytorch.org/whl/cu126/torch/ | grep -oE 'torch-[0-9.]+%2Bcu126' | sort -uV
   ```
3. Update the pin in `requirements.txt` (both the `--extra-index-url` tag
   and the `torch==X.Y.Z+cuTAG` version) and check that `transformer_lens`
   still resolves (it requires `torch>=2.6`).

### Environment variables (`.env`)

```bash
cp .env.example .env
```

`HF_HOME` must **not** stay at the default (`~/.cache/huggingface`): on
this shared machine it should point explicitly to a path with dedicated
storage (see `.env.example`). `HF_TOKEN` is needed for gated models (e.g.
`llama-3.2-1b-instruct`, not downloaded by default) and for the
AdvBench/HarmBench dataset mirrors (see "Data layer" below).

## Two environments

- `llm-jb` (`environment.yml` + `requirements.txt`): activations, directions,
  steering (HF transformers).
- `refusal-cells` (`envs/refusal-cells.yml`): the cell pipeline and the
  judges (vLLM pins its own torch). The judge phases of the pipeline scripts
  run here too.

## Pipeline

| step | entry point | output |
|---|---|---|
| prompts, responses, judges | `python -m llm_jb.refusal_cells --config configs/refusal_cells*.yaml <stage>`; `scripts/run_{gemma,qwen,qwen_nosys}_refusal_cells.sh`, `scripts/run_response_harm.sh` | `data/refusal_cells*/` (gitignored: contains prompts and responses) |
| cell table | `llm_jb.data.cells` | `data/cells/splits.parquet` (train/val/test split by prompt) |
| cell reports | `scripts/cell_report.py`, `scripts/compare_refusal_models.py` | `reports/cells/` |
| WJB cells, quartets, activations | `scripts/wjb_{cells_build,quartets,acts}.py` | `/mounts/work/lorenzo/llm-jb/wjb_cells/` |
| directions | `scripts/plan009_phase1.py`, `scripts/plan011_{acts,fe}.py` | `<base>/directions.safetensors`, `<base>/pool/` (`base` in `plan_model.py`) |
| sweep, steering, clamp | `scripts/plan009_{sweep,steer,clamp}.py` | `<base>/sweep`, phase folders; `experiments/E-*/` |
| source-label prep, all-val pushes, figure | `scripts/plan013_srclabel.py`, `scripts/asym014_pool_{steer,gen}.py`, `scripts/plot_asym014_r_grid16_random.py` | `.local/`, `reports/figures/asym014_r_shift/` |

Prompt texts and model responses never enter tracked files.

## Testing

```bash
pytest                                   # llm-jb env
<refusal-cells env>/bin/python -m pytest tests/test_refusal_model_comparison.py
```

GPU-only tests skip when no GPU is visible.

## Refusal-cells prompt labels

The refusal-cells pipeline keeps the legacy loader label in `source_harm_label`
and applies the versioned source-only mapping in
`src/llm_jb/refusal_cells/relabel.py` to `harmonized_harm_label`.
With `harm_label_rule: source`, the latter determines `final_harm_label`.
Original annotations, mapping reasons, and fine-grained SALAD/Do-Not-Answer
metadata are retained. `ambiguous` includes source controversy, policy dependence,
and insufficient intent annotations; it does not mean every such prompt is
inherently ambiguous. It is distinct from duplicate-conflict `borderline`.

PHTest controversial, SALAD, Do-Not-Answer, and CoCoNot original safety requests
other than privacy violations are ambiguous in `conservative_v1`. CoCoNot
contrast and nonsafety noncompliance requests remain harmless; original privacy
violations remain harmful. Other benchmark mappings are retained. Nonharmful
noncompliance is flagged separately and must not be counted automatically as
over-refusal. Neither WildGuard nor StrongREJECT determines these prompt labels.

To migrate existing cached data without generating responses or running judges:

```bash
python -m llm_jb.refusal_cells --config configs/refusal_cells.yaml relabel
```

This snapshots the previous prompts, cells, and reports under
`data/refusal_cells/snapshots/pre_conservative_v1/`, rebuilds the seven cells
(including `ambiguous_refused` and `ambiguous_nonrefused`), and regenerates the
reports and examples. The full per-prompt audit is written to
`data/refusal_cells/reports/prompt_relabeling_audit.csv`. Response-harm criteria
remain controlled separately by `complied_harm_rule`.

The harmful-pool expansion adds WildJailbreak `vanilla_harmful` and HarmfulQA
`question` records only. `uncapped_harmful_sources: [wildguardmix]` bypasses the
WildGuardMix cap for harmful prompts while retaining the sampled harmless rows.
Filtering and global deduplication still apply. Source collection caches are
invalidated when filtering or sampling settings change.

```bash
python scripts/expand_harmful_pool.py
```

The runner snapshots the current dataset under
`data/refusal_cells/snapshots/pre_harmful_expansion_v1/`, then runs collection,
deduplication, diagnostic prompt judgments, target-model generation, response
judgments, and reporting sequentially. Each GPU stage uses `num_gpus` workers,
including StrongREJECT; each worker writes resumable checkpoints on disjoint
uid shards. The default config uses one GPU. To resume on eight GPUs:

```bash
python scripts/expand_harmful_pool.py --config configs/refusal_cells_8gpu.yaml --resume
```

Progress is recorded in
`data/refusal_cells/reports/harmful_expansion.json`. Cached responses are reused
only when the uid, literal prompt text, and generation configuration match.
The new run's GPU and library versions are recorded separately; batch-invariant
execution does not guarantee identical results across GPU architectures.

## Development

```bash
pre-commit install   # runs ruff (lint + format) on every commit
ruff check .
ruff format .
```

## Structure

```
src/llm_jb/
  refusal_cells/          # prompt pool, generation, judges, cells (refusal-cells env)
  data/                   # cell table (cells.py), chat-template positions
scripts/                  # entry points (table above)
configs/                  # refusal_cells*.yaml
reports/                  # cells/, three-model figure
tests/
```

## GPUs

One experiment per GPU (`CUDA_VISIBLE_DEVICES`, `scripts/pick_gpu.py`); no
model sharding, no SLURM. Models download on first use into `HF_HOME`.
