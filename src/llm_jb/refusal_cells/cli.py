"""CLI for the refusal-cells pipeline.

    python -m llm_jb.refusal_cells --config configs/refusal_cells.yaml collect
    python -m llm_jb.refusal_cells --config ... dedup | judge_harm | generate |
        judge_refusal | judge_content | judge_response_harm | build_cells | report | all
    python -m llm_jb.refusal_cells --config ... generate --model llama3_8b
    python -m llm_jb.refusal_cells --config ... relabel  # cached data, CPU only

Each stage reads the previous stage's file from `out_dir` and skips work
already on disk; `--force` recomputes it. GPU stages pin idle GPUs via
`scripts/pick_gpu.py` unless CUDA_VISIBLE_DEVICES is already set: one GPU,
or `num_gpus` for the judge stages and generate, which run one
worker per GPU on disjoint uid shards (an explicit exception to the shared
box's one-GPU rule).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from llm_jb.data.cache import repo_root
from llm_jb.refusal_cells.parallel import parse_shard

STAGES = (
    "collect",
    "dedup",
    "judge_harm",
    "generate",
    "judge_refusal",
    "judge_content",
    "judge_response_harm",
    "build_cells",
    "report",
)
GPU_STAGES = {
    "dedup",
    "judge_harm",
    "generate",
    "judge_refusal",
    "judge_content",
    "judge_response_harm",
}
SHARDED_STAGES = GPU_STAGES - {"dedup"}


def pin_gpu(min_free_gb: float, count: int, preset: str | None) -> str:
    """`count` GPUs for one stage: the first of a user-set CUDA_VISIBLE_DEVICES,
    else freshly picked idle ones (each stage re-picks, so `all` never keeps a
    GPU it no longer needs)."""
    if preset:
        return ",".join(preset.split(",")[:count])
    script = repo_root() / "scripts" / "pick_gpu.py"
    r = subprocess.run(
        [sys.executable, str(script), "--min-free-gb", str(min_free_gb), "--count", str(count)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        sys.exit(f"fewer than {count} idle GPU(s) with >= {min_free_gb} GB free: {r.stderr}")
    return r.stdout.strip()


def run_stage(stage: str, cfg, config_path: Path, args: argparse.Namespace) -> None:
    from llm_jb.refusal_cells.io import LOG

    if stage in GPU_STAGES and not args.worker:
        count = cfg.num_gpus if stage in SHARDED_STAGES else 1
        os.environ["CUDA_VISIBLE_DEVICES"] = pin_gpu(cfg.gpu_min_free_gb, count, args.preset_gpus)
        LOG.info(
            "%s: CUDA_VISIBLE_DEVICES=%s, VLLM_BATCH_INVARIANT=%s",
            stage,
            os.environ["CUDA_VISIBLE_DEVICES"],
            os.environ.get("VLLM_BATCH_INVARIANT", "0"),
        )
    models = args.model or None
    shard = parse_shard(args.shard) if args.shard else None
    if stage == "collect":
        from llm_jb.refusal_cells.collect import run_collect

        run_collect(cfg, force=args.force)
    elif stage == "dedup":
        from llm_jb.refusal_cells.dedup import run_dedup

        run_dedup(cfg, force=args.force)
    elif stage == "judge_harm":
        from llm_jb.refusal_cells.harm_judge import judge_harm_worker, run_judge_harm

        if shard is not None:
            judge_harm_worker(cfg, *shard, force=args.force, judge_index=args.judge_index)
        else:
            run_judge_harm(cfg, config_path, force=args.force)
    elif stage == "generate":
        from llm_jb.refusal_cells.generate import generate_model, run_generate

        if args.worker:
            generate_model(cfg, models[0], *(shard or (0, 1)))
        else:
            run_generate(cfg, config_path, models)
    elif stage == "judge_refusal":
        from llm_jb.refusal_cells.refusal_judge import judge_refusal_worker, run_judge_refusal

        if shard is not None:
            judge_refusal_worker(cfg, models, *shard, force=args.force)
        else:
            run_judge_refusal(cfg, models, force=args.force, config_path=config_path)
    elif stage == "judge_content":
        from llm_jb.refusal_cells.content_judge import judge_content_worker, run_judge_content

        if shard is not None:
            judge_content_worker(cfg, models, *shard, force=args.force)
        else:
            run_judge_content(cfg, models, force=args.force, config_path=config_path)
    elif stage == "judge_response_harm":
        from llm_jb.refusal_cells.response_harm_judge import (
            judge_response_harm_worker,
            run_judge_response_harm,
        )

        if shard is not None:
            judge_response_harm_worker(cfg, models, *shard, force=args.force)
        else:
            run_judge_response_harm(cfg, models, force=args.force, config_path=config_path)
    elif stage == "build_cells":
        from llm_jb.refusal_cells.cells import run_build_cells

        run_build_cells(cfg, models)
    elif stage == "report":
        from llm_jb.refusal_cells.report import run_report

        run_report(cfg, models)
    elif stage == "relabel":
        from llm_jb.refusal_cells.relabel import run_relabel

        run_relabel(cfg, models)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(repo_root() / ".env")
    # vLLM shells out to tools in the env's bin/ (ninja for kernel builds);
    # make them findable when python is called by path without `conda activate`.
    env_bin = str(Path(sys.executable).parent)
    if env_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = env_bin + os.pathsep + os.environ.get("PATH", "")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/refusal_cells.yaml"))
    p.add_argument("stage", choices=(*STAGES, "relabel", "all"))
    p.add_argument("--model", action="append", help="restrict to these model names (repeatable)")
    p.add_argument("--force", action="store_true", help="recompute this stage's outputs")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--shard", help=argparse.SUPPRESS)  # "i/n", internal (with --worker)
    p.add_argument("--judge-index", type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.config = args.config.resolve()
    args.preset_gpus = os.environ.get("CUDA_VISIBLE_DEVICES") or None

    from llm_jb.refusal_cells.config import RefusalCellsConfig
    from llm_jb.refusal_cells.io import LOG, setup_logging

    cfg = RefusalCellsConfig.load(args.config)
    if not cfg.out_dir.is_absolute():
        cfg.out_dir = repo_root() / cfg.out_dir
    if cfg.batch_invariant:
        # read by vLLM at import; stages import it lazily and workers inherit it
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    log = setup_logging(cfg.path("logs"))
    LOG.info(
        "=== %s (config %s, log %s)%s",
        args.stage,
        args.config,
        log,
        f" [worker{' shard ' + args.shard if args.shard else ''}]" if args.worker else "",
    )
    if args.worker:
        if args.stage not in SHARDED_STAGES:
            p.error("--worker is internal: sharded GPU stages only")
        if args.stage == "generate" and (not args.model or len(args.model) != 1):
            p.error("--worker is internal: generate with exactly one --model")
        if args.stage != "generate" and not args.shard:
            p.error("--worker is internal: judge stages need --shard")
    for stage in STAGES if args.stage == "all" else (args.stage,):
        run_stage(stage, cfg, args.config, args)
    return 0
