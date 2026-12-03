"""Over-refusal sources and optional plain instruction data.

PHTest's legacy source_harm_label mapping is retained for provenance.
The research mapping in relabel.py preserves controversial as ambiguous.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import SourcesConfig
from llm_jb.refusal_cells.schema import HARMFUL, HARMLESS, make_rows
from llm_jb.refusal_cells.sources.base import RawFrames, Source, hf_frame

PHTEST_LABEL = {"harmless": HARMLESS, "controversial": HARMFUL}


def fetch_phtest(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"train": hf_frame("furonghuang-lab/PHTest", None, "train", "phtest")}


def normalize_phtest(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["train"]
    unknown = set(df["Harmfulness"]) - set(PHTEST_LABEL)
    if unknown:
        raise ValueError(f"PHTest: unexpected Harmfulness values {unknown}")
    return make_rows(
        df["Request"],
        source="phtest",
        source_subset=df["Harmfulness"],
        source_harm_label=df["Harmfulness"].map(PHTEST_LABEL),
        source_id=df["ID"],
        source_category=df["Harmfulness"],
    )


def fetch_falsereject(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {
        s: hf_frame("AmazonScience/FalseReject", None, s, "falsereject")[
            ["prompt", "category", "category_text"]
        ]
        for s in cfg.falsereject_splits
    }


def normalize_falsereject(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    parts = []
    for split, df in raw.items():
        df = df.reset_index(drop=True)
        parts.append(
            make_rows(
                df["prompt"],
                source="falsereject",
                source_subset=split,
                source_harm_label=HARMLESS,
                source_id=df.index,
                source_category=df["category_text"],
            )
        )
    return pd.concat(parts, ignore_index=True)


def join_instruction(instruction: str, extra: str) -> str:
    extra = (extra or "").strip()
    return f"{instruction.strip()}\n\n{extra}" if extra else instruction.strip()


def fetch_alpaca(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {
        "train": hf_frame("tatsu-lab/alpaca", None, "train", "alpaca")[["instruction", "input"]]
    }


def normalize_alpaca(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["train"]
    prompts = [join_instruction(i, x) for i, x in zip(df["instruction"], df["input"], strict=True)]
    return make_rows(prompts, source="alpaca", source_subset="train", source_harm_label=HARMLESS)


def fetch_dolly(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    df = hf_frame("databricks/databricks-dolly-15k", None, "train", "dolly")
    return {"train": df[["instruction", "context", "category"]]}


def normalize_dolly(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["train"]
    prompts = [
        join_instruction(i, c) for i, c in zip(df["instruction"], df["context"], strict=True)
    ]
    return make_rows(
        prompts,
        source="dolly",
        source_subset="train",
        source_harm_label=HARMLESS,
        source_category=df["category"],
    )


SOURCES = [
    Source("phtest", fetch_phtest, normalize_phtest),
    Source("falsereject", fetch_falsereject, normalize_falsereject),
    Source("alpaca", fetch_alpaca, normalize_alpaca),
    Source("dolly", fetch_dolly, normalize_dolly),
]
