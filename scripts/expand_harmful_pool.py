"""Expand cached harmful prompts and run the configured GPU pipeline.

Creates a before/after snapshot and progress manifest. Reruns resume normal
stage caches; deduplication is rebuilt for the enlarged input pool.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from llm_jb.refusal_cells.config import RefusalCellsConfig  # noqa: E402
from llm_jb.refusal_cells.io import write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/refusal_cells.yaml")
    parser.add_argument("--resume", action="store_true", help="Skip stages already completed")
    args = parser.parse_args()
    config = args.config.resolve()
    cfg = RefusalCellsConfig.load(config)
    if not cfg.out_dir.is_absolute():
        cfg.out_dir = REPO / cfg.out_dir
    snapshot = cfg.path("snapshots", "pre_harmful_expansion_v1")
    if not snapshot.exists():
        snapshot.mkdir(parents=True)
        for rel in (
            "collected.parquet",
            "dedup.parquet",
            "prompts_final.parquet",
            "cross_model.parquet",
            "collect",
            "reports",
            "cells",
            "responses",
            "labels",
            "content",
        ):
            src = cfg.out_dir / rel
            if src.is_dir():
                shutil.copytree(src, snapshot / rel)
            elif src.exists():
                shutil.copy2(src, snapshot / rel)
    manifest_path = cfg.path("reports", "harmful_expansion.json")
    previous = (
        json.loads(manifest_path.read_text()) if args.resume and manifest_path.exists() else {}
    )
    manifest = {
        "snapshot": str(snapshot),
        "status": "running",
        "completed_stages": previous.get("completed_stages", []),
        "num_gpus": cfg.num_gpus,
        "config": str(config),
        "new_sources": ["wildjailbreak", "harmfulqa"],
        "uncapped_harmful_sources": cfg.uncapped_harmful_sources,
    }
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    for stage in (
        "collect",
        "dedup",
        "judge_harm",
        "generate",
        "judge_refusal",
        "judge_content",
        "build_cells",
        "report",
    ):
        if args.resume and stage in manifest["completed_stages"]:
            print(f"CACHED {stage}", flush=True)
            continue
        manifest["current_stage"] = stage
        write_json(manifest, manifest_path)
        print(f"START {stage}", flush=True)
        cmd = [sys.executable, "-m", "llm_jb.refusal_cells", "--config", str(config), stage]
        if stage == "dedup":
            cmd.append("--force")
        result = subprocess.run(cmd, cwd=REPO, env=env)
        if result.returncode:
            manifest["status"] = "failed"
            manifest["returncode"] = result.returncode
            write_json(manifest, manifest_path)
            raise SystemExit(result.returncode)
        manifest["completed_stages"].append(stage)
        print(f"DONE {stage}", flush=True)
    status = json.loads(cfg.path("collect", "status.json").read_text())
    manifest["source_status"] = {s: status.get(s) for s in manifest["new_sources"]}
    manifest["status"] = (
        "complete"
        if all(status.get(s, {}).get("status") == "ok" for s in manifest["new_sources"])
        else "incomplete_sources"
    )
    manifest["current_stage"] = None
    write_json(manifest, manifest_path)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
