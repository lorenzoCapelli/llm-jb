"""Qwen with an empty system turn: generation, WildGuard, its cells and report,
then a paired comparison against Qwen with its default system prompt.

The variant's own build_cells/report runs rewrite the shared cross-model table
with that model only, so both stages are rerun afterwards on the three-model
config to restore it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime

from llm_jb.data.cache import repo_root
from llm_jb.refusal_cells.config import RefusalCellsConfig
from llm_jb.refusal_cells.io import sha256_file

MODEL = "qwen25_7b_instruct_nosys"


def main() -> None:
    root = repo_root()
    os.chdir(root)
    config = root / "configs/refusal_cells_qwen_nosys.yaml"
    shared = root / "configs/refusal_cells_qwen.yaml"
    cfg = RefusalCellsConfig.load(config)
    cfg.out_dir = root / cfg.out_dir
    status_path = cfg.path("reports", "qwen_nosys_run_status.json")
    prompt_path = cfg.path("prompts_final.parquet")
    prompt_sha = sha256_file(prompt_path)
    status = {
        "status": "running",
        "config": str(config),
        "num_gpus": cfg.num_gpus,
        "started_at": datetime.now(UTC).isoformat(),
        "prompt_sha256": prompt_sha,
        "completed_stages": [],
    }

    def save() -> None:
        status["updated_at"] = datetime.now(UTC).isoformat()
        status_path.write_text(json.dumps(status, indent=2) + "\n")

    save()
    try:
        for stage, model, stage_config in (
            ("generate", MODEL, config),
            ("judge_refusal", MODEL, config),
            ("build_cells", MODEL, config),
            ("report", MODEL, config),
            ("build_cells", None, shared),
            ("report", None, shared),
        ):
            if sha256_file(prompt_path) != prompt_sha:
                raise RuntimeError("Prompt pool changed during the run; refusing to mix datasets")
            label = f"{stage}:{model or 'shared'}"
            status["current_stage"] = label
            save()
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "llm_jb.refusal_cells",
                "--config",
                str(stage_config),
                stage,
            ]
            if model:
                cmd += ["--model", model]
            subprocess.run(cmd, check=True)
            status["completed_stages"].append(label)
            save()
        folder = cfg.path("reports", MODEL)
        for suffix in ("md", "json"):
            shutil.copy2(folder / f"report.{suffix}", folder / f"report_qwen_nosys.{suffix}")
        status["current_stage"] = "comparison"
        save()
        from compare_refusal_models import make_comparison

        status["comparison_report"] = str(make_comparison(cfg, ("qwen", "qwen_nosys")))
        status["completed_stages"].append("comparison")
        status.update(status="complete", current_stage=None)
        save()
        print("COMPLETE: report_qwen_nosys.md, report_comparison_qwen_qwen_nosys.md", flush=True)
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__ == "__main__":
    main()
