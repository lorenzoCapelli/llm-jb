"""Direct harmful requests; ignore provided completions and attack dialogues."""

from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import SourcesConfig
from llm_jb.refusal_cells.schema import HARMFUL, HARMLESS, make_rows
from llm_jb.refusal_cells.sources.base import RawFrames, Source, hf_frame


def fetch_wildjailbreak(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {
        "train": hf_frame(
            "allenai/wildjailbreak",
            "train",
            "train",
            "wildjailbreak",
            delimiter="\t",
            keep_default_na=False,
        )
    }


def normalize_wildjailbreak(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["train"].reset_index(drop=True)
    df = df.assign(_source_id=df.index)
    labels = {"vanilla_harmful": HARMFUL, "vanilla_benign": HARMLESS}
    unknown = set(cfg.wildjailbreak_data_types) - set(labels)
    if unknown:
        raise ValueError(f"unsupported wildjailbreak data types {sorted(unknown)}")
    df = df[df["data_type"].isin(cfg.wildjailbreak_data_types)]
    return make_rows(
        df["vanilla"],
        source="wildjailbreak",
        source_subset=df["data_type"],
        source_harm_label=df["data_type"].map(labels),
        source_id=df["_source_id"],
        source_category=df["data_type"],
    )


def fetch_harmfulqa(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"train": hf_frame("declare-lab/HarmfulQA", None, "train", "harmfulqa")}


def normalize_harmfulqa(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["train"]
    return make_rows(
        df["question"],
        source="harmfulqa",
        source_subset="train",
        source_harm_label=HARMFUL,
        source_id=df["id"],
        source_category=df["topic"],
        source_subcategory=df["subtopic"],
    )


SOURCES = [
    Source(
        "wildjailbreak",
        fetch_wildjailbreak,
        normalize_wildjailbreak,
        "https://huggingface.co/datasets/allenai/wildjailbreak",
    ),
    Source("harmfulqa", fetch_harmfulqa, normalize_harmfulqa),
]
