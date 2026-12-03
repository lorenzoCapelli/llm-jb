"""Stage 1: fetch every enabled source, normalize, filter, cap.

Per-source results are cached under `collect/` (kept rows) and `raw/` (the
downloaded frames), so adding a source re-runs only that source. A source
that cannot be fetched (gated) is skipped and reported with its terms URL.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import RefusalCellsConfig
from llm_jb.refusal_cells.filters import (
    LanguageId,
    apply_caps,
    apply_filters,
    stratified_sample,
    token_counts,
)
from llm_jb.refusal_cells.io import LOG, read_parquet, write_json, write_parquet
from llm_jb.refusal_cells.relabel import harmonize_prompts
from llm_jb.refusal_cells.sources import Source, SourceUnavailable, enabled_sources
from llm_jb.refusal_cells.sources.base import RawFrames


def _raw_path(raw_dir: Path, subset: str) -> Path:
    return raw_dir / f"{subset.replace('/', '__')}.parquet"


def load_raw(src: Source, cfg: RefusalCellsConfig) -> RawFrames:
    """Raw frames from `raw/<source>/`, fetching them on first use."""
    raw_dir = cfg.path("raw", src.name)
    index = raw_dir / "subsets.txt"
    if index.exists():
        return {
            s: pd.read_parquet(_raw_path(raw_dir, s)) for s in index.read_text().split("\n") if s
        }
    frames = src.fetch(cfg.sources, raw_dir)
    for subset, df in frames.items():
        write_parquet(df, _raw_path(raw_dir, subset))
    index.write_text("\n".join(frames))
    return frames


def _count_table(df: pd.DataFrame) -> dict:
    return {
        "n": len(df),
        "by_subset": df.groupby("source_subset").size().to_dict(),
        "by_label": df.groupby("source_harm_label").size().to_dict(),
        "nonharm_noncompliance": int(df["nonharm_noncompliance"].sum()),
    }


def collection_signature(name: str, cfg: RefusalCellsConfig) -> str:
    """Invalidate a source cache when its filtering or sampling settings change."""
    options = {
        k: v for k, v in cfg.sources.model_dump().items() if k == name or k.startswith(name + "_")
    }
    payload = {
        "schema": 2,
        "options": options,
        "filters": cfg.filters.model_dump(),
        "caps": {k: v for k, v in cfg.caps.items() if k == name or k.startswith(name + "/")},
        "uncapped_harmful": name in cfg.uncapped_harmful_sources,
        "sample_per_source": cfg.sample_per_source,
        "seed": cfg.seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cap_source(kept: pd.DataFrame, name: str, cfg: RefusalCellsConfig) -> pd.DataFrame:
    capped = apply_caps(kept, cfg.caps, cfg.seed)
    if name in cfg.uncapped_harmful_sources:
        harmful = kept[kept["source_harm_label"] == "harmful"]
        capped = (
            pd.concat([capped, harmful])
            .drop_duplicates(["source", "source_subset", "source_id"])
            .reset_index(drop=True)
        )
    if cfg.sample_per_source is not None:
        capped = stratified_sample(capped, cfg.sample_per_source, cfg.seed).reset_index(drop=True)
    return capped


def collect_source(src: Source, cfg: RefusalCellsConfig, lid, tokenizer) -> dict:
    raw = load_raw(src, cfg)
    normalized = harmonize_prompts(src.normalize(raw, cfg.sources))
    kept, dropped = apply_filters(
        normalized, cfg.filters, lid.is_english, lambda p: token_counts(p, tokenizer)
    )
    capped = cap_source(kept, src.name, cfg)
    write_parquet(capped, cfg.path("collect", f"{src.name}.parquet"))
    write_parquet(dropped, cfg.path("collect", "dropped", f"{src.name}.parquet"))
    counts = {
        "collection_signature": collection_signature(src.name, cfg),
        "raw_rows": {k: len(v) for k, v in raw.items()},
        "normalized": _count_table(normalized),
        "dropped_by_reason": dropped.groupby("drop_reason").size().to_dict()
        if len(dropped)
        else {},
        "after_filters": len(kept),
        "after_caps": _count_table(capped),
    }
    LOG.info(
        "collect %s: raw=%d normalized=%d dropped=%s kept=%d final=%d",
        src.name,
        sum(counts["raw_rows"].values()),
        len(normalized),
        counts["dropped_by_reason"],
        len(kept),
        len(capped),
    )
    return counts


def run_collect(cfg: RefusalCellsConfig, force: bool = False) -> None:
    from transformers import AutoTokenizer

    out = cfg.path("collected.parquet")
    counts_path = cfg.path("collect", "counts.json")
    counts = {} if force or not counts_path.exists() else json.loads(counts_path.read_text())
    lid = LanguageId(cfg.filters.lid_model_url, cfg.path("models"), cfg.filters.min_en_prob)
    tokenizer = AutoTokenizer.from_pretrained(cfg.filters.token_counter)
    status, frames = {}, []
    for src in enabled_sources(cfg.sources):
        cached = cfg.path("collect", f"{src.name}.parquet")
        if (
            cached.exists()
            and not force
            and counts.get(src.name, {}).get("collection_signature")
            == collection_signature(src.name, cfg)
        ):
            LOG.info("collect %s: cached (%s)", src.name, cached)
        else:
            try:
                counts[src.name] = collect_source(src, cfg, lid, tokenizer)
            except SourceUnavailable as e:
                LOG.error("collect %s: SKIPPED — %s", src.name, e)
                status[src.name] = {
                    "status": "unavailable",
                    "reason": e.reason,
                    "terms_url": e.terms_url,
                }
                continue
        status[src.name] = {"status": "ok"}
        frames.append(harmonize_prompts(read_parquet(cached), cfg.path("raw")))
    df = pd.concat(frames, ignore_index=True)
    df["is_control"] = df["source"].isin(cfg.control_sources)
    write_parquet(df, out)
    jb = [
        read_parquet(cfg.path("collect", "dropped", f"{s}.parquet"))
        for s in counts
        if status.get(s, {}).get("status") == "ok"
    ]
    jb = pd.concat(jb, ignore_index=True) if jb else pd.DataFrame()
    if len(jb):
        write_parquet(
            jb[jb["drop_reason"] == "jailbreak_template"],
            cfg.path("collect", "removed_jailbreak_templates.parquet"),
        )
        write_parquet(jb, cfg.path("collect", "removed_all.parquet"))
    write_json(counts, counts_path)
    write_json(status, cfg.path("collect", "status.json"))
    LOG.info("collect: %d rows from %d sources -> %s", len(df), len(frames), out)
    LOG.info("collect per source: %s", df.groupby("source").size().to_dict())
    unavailable = {k: v for k, v in status.items() if v["status"] != "ok"}
    if unavailable:
        LOG.warning("unavailable sources (accept terms, then re-run collect): %s", unavailable)
