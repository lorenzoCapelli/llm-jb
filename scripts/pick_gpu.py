"""Print the index of one idle GPU (or `--count N` comma-separated), or exit 1.

The machine's 4 A100s are shared, so a run must never land on a GPU someone
else is using. A GPU counts as busy if any of these holds:

- it has a compute process (`nvidia-smi --query-compute-apps`) — other users'
  processes are not always listed, so this alone is not enough;
- more than `--max-used-gb` of its memory is in use;
- its utilization exceeds `--max-util` at any of `--samples` readings taken
  `--interval` seconds apart (utilization is instantaneous, one reading can
  miss a bursty job);
- it has less than `--min-free-gb` free.

Among idle GPUs, the one with the least memory used wins (ties: lowest
utilization). `--count N` returns the N best idle GPUs, or fails if fewer are
idle; the default is one GPU, and more is an explicit exception to the
shared box's one-GPU rule. Stdlib only, so it runs from any env:

    export CUDA_VISIBLE_DEVICES=$(python scripts/pick_gpu.py --min-free-gb 40) || exit 1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def _query(args: list[str]) -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def gpu_status(samples: int, interval: float) -> list[dict]:
    gpus: dict[str, dict] = {}
    for i in range(samples):
        if i:
            time.sleep(interval)
        for idx, uuid, used, total, util in _query(
            ["--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu"]
        ):
            g = gpus.setdefault(uuid, {"index": int(idx), "used_mb": 0, "total_mb": int(total),
                                       "max_util": 0, "procs": 0})
            g["used_mb"] = max(g["used_mb"], int(used))
            g["max_util"] = max(g["max_util"], int(util))
    for row in _query(["--query-compute-apps=gpu_uuid,pid"]):
        if row and row[0] in gpus:
            gpus[row[0]]["procs"] += 1
    return sorted(gpus.values(), key=lambda g: g["index"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--min-free-gb", type=float, default=40.0)
    p.add_argument("--max-used-gb", type=float, default=1.0)
    p.add_argument("--max-util", type=int, default=5, help="percent")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--interval", type=float, default=1.0, help="seconds")
    p.add_argument("--count", type=int, default=1, help="number of GPUs to return")
    a = p.parse_args()

    idle = []
    for g in gpu_status(a.samples, a.interval):
        free_gb = (g["total_mb"] - g["used_mb"]) / 1024
        busy = (g["procs"] > 0 or g["used_mb"] / 1024 > a.max_used_gb
                or g["max_util"] > a.max_util or free_gb < a.min_free_gb)
        print(f"gpu {g['index']}: used {g['used_mb'] / 1024:.1f} GB, max util {g['max_util']}%, "
              f"procs {g['procs']} -> {'busy' if busy else 'idle'}", file=sys.stderr)
        if not busy:
            idle.append(g)
    if len(idle) < a.count:
        print(f"only {len(idle)} idle GPU(s), need {a.count}", file=sys.stderr)
        return 1
    best = sorted(idle, key=lambda g: (g["used_mb"], g["max_util"], g["index"]))[: a.count]
    print(",".join(str(g["index"]) for g in best))
    return 0


if __name__ == "__main__":
    sys.exit(main())
