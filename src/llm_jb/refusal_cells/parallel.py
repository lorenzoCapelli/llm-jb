"""Data-parallel GPU stages: one worker process per GPU, each on a disjoint
shard of the prompts (by uid), writing its own shard file that the parent
merges. Used only when `num_gpus > 1`; with one GPU the stages run as before.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.io import LOG


def visible_gpus() -> list[str]:
    return [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]


def parse_shard(spec: str) -> tuple[int, int]:
    """`"i/n"` -> (i, n) with 0 <= i < n."""
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec!r}")
    return i, n


def shard_mask(uids: pd.Series, shard: int, num: int) -> pd.Series:
    """Stable split by uid (hex), so a resumed run gives each worker the same rows."""
    return uids.map(lambda u: int(u, 16) % num == shard).astype(bool)


def shard_path(path: Path, shard: int, num: int) -> Path:
    return path.with_name(f"{path.stem}.shard{shard}of{num}{path.suffix}")


def shard_files(path: Path) -> list[Path]:
    pat = re.compile(rf"{re.escape(path.stem)}\.shard\d+of\d+{re.escape(path.suffix)}")
    return sorted(p for p in path.parent.glob(f"{path.stem}.shard*") if pat.fullmatch(p.name))


def run_workers(
    config_path: Path, stage: str, gpus: list[str], extra: list[str] | None = None
) -> None:
    """Run `stage --worker --shard i/n` on each GPU concurrently, one GPU per
    process; raise if any worker fails (after all have exited)."""
    procs = []
    for i, gpu in enumerate(gpus):
        cmd = [
            sys.executable,
            "-m",
            "llm_jb.refusal_cells",
            "--config",
            str(config_path),
            stage,
            "--worker",
            "--shard",
            f"{i}/{len(gpus)}",
            *(extra or []),
        ]
        LOG.info("%s: launching shard %d/%d on GPU %s", stage, i, len(gpus), gpu)
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"{stage}: worker exit codes {codes}")
