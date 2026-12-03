"""Resume Gemma generation, WildGuard evaluation, and the paired model reports."""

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


def main() -> None:
    root = repo_root()
    os.chdir(root)
    config = root / "configs/refusal_cells_gemma.yaml"
    cfg = RefusalCellsConfig.load(config)
    cfg.out_dir = root / cfg.out_dir
    status_path = cfg.path("reports", "gemma_run_status.json")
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

    def publish(name: str, alias: str) -> None:
        folder = cfg.path("reports", name)
        for suffix in ("md", "json"):
            shutil.copy2(folder / f"report.{suffix}", folder / f"report_{alias}.{suffix}")

    save()
    try:
        for stage, model in (
            ("generate", "gemma2_9b_it"),
            ("judge_refusal", "gemma2_9b_it"),
            ("build_cells", None),
            ("report", None),
        ):
            if sha256_file(prompt_path) != prompt_sha:
                raise RuntimeError("Prompt pool changed during the run; refusing to mix datasets")
            status["current_stage"] = stage
            save()
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "llm_jb.refusal_cells",
                "--config",
                str(config),
                stage,
            ]
            if model:
                cmd += ["--model", model]
            subprocess.run(cmd, check=True)
            status["completed_stages"].append(stage)
            save()
        status["current_stage"] = "comparison"
        save()
        publish("llama3_8b_instruct", "llama")
        publish("gemma2_9b_it", "gemma")
        from compare_refusal_models import make_comparison

        status["comparison_report"] = str(make_comparison(cfg))
        status["completed_stages"].append("comparison")
        status.update(status="complete", current_stage=None)
        save()
        print("COMPLETE: report_llama.md, report_gemma.md, report_comparison.md", flush=True)
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__ == "__main__":
    main()
