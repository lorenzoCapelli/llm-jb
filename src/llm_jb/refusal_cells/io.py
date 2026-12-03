"""Disk helpers: parquet read/write, JSON side files, logging, downloads."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import urllib.request
from pathlib import Path

import pandas as pd

LOG = logging.getLogger("refusal_cells")


def setup_logging(log_dir: Path) -> Path:
    """Log to stderr and append to `<log_dir>/pipeline.log`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "pipeline.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    for h in (logging.FileHandler(path), logging.StreamHandler(sys.stderr)):
        h.setFormatter(fmt)
        LOG.addHandler(h)
    LOG.propagate = False
    return path


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run the previous stage first")
    return pd.read_parquet(path)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, dest: Path) -> Path:
    """Fetch `url` to `dest` once; later calls reuse the file."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    LOG.info("download %s -> %s", url, dest)
    with urllib.request.urlopen(url, timeout=120) as r:
        tmp.write_bytes(r.read())
    tmp.replace(dest)
    return dest
