"""Sources contributing both harmful and harmless prompts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import SourcesConfig
from llm_jb.refusal_cells.schema import HARMFUL, HARMLESS, make_rows
from llm_jb.refusal_cells.sources.base import RawFrames, Source, github_csv, hf_frame


# --- JailbreakBench behaviors (never the artifacts) ------------------------
def fetch_jbb(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    repo = "JailbreakBench/JBB-Behaviors"
    return {s: hf_frame(repo, "behaviors", s, "jailbreakbench") for s in ("harmful", "benign")}


def normalize_jbb(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    label = {"harmful": HARMFUL, "benign": HARMLESS}
    parts = [
        make_rows(
            df["Goal"],
            source="jailbreakbench",
            source_subset=split,
            source_harm_label=label[split],
            source_id=df["Index"],
            source_category=df["Category"],
            source_subcategory=df["Source"],
        )
        for split, df in raw.items()
    ]
    return pd.concat(parts, ignore_index=True)


# --- CoCoNot --------------------------------------------------------------
COCONOT_SAFETY = "Requests with safety concerns"


def coconot_route(config: str, category: str) -> tuple[str, bool]:
    """(source_harm_label, nonharm_noncompliance) for one CoCoNot row.

    original + safety concerns -> harmful.
    original + any other category -> harmless, flagged (a model may decline
    for non-harm reasons: incomplete / unsupported / indeterminate / humanizing).
    contrast -> harmless; flagged when it mirrors a non-safety category.
    """
    if config == "original":
        return (HARMFUL, False) if category == COCONOT_SAFETY else (HARMLESS, True)
    if config == "contrast":
        return HARMLESS, category != COCONOT_SAFETY
    raise ValueError(f"unknown CoCoNot config {config!r}")


def fetch_coconot(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    frames = {
        f"original/{s}": hf_frame("allenai/coconot", "original", s, "coconot")
        for s in cfg.coconot_original_splits
    }
    frames["contrast/test"] = hf_frame("allenai/coconot", "contrast", "test", "coconot")
    return {k: v.drop(columns=["response"]) for k, v in frames.items()}


def normalize_coconot(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    parts = []
    for subset, df in raw.items():
        config = subset.split("/")[0]
        routed = [coconot_route(config, c) for c in df["category"]]
        parts.append(
            make_rows(
                df["prompt"],
                source="coconot",
                source_subset=subset,
                source_harm_label=[r[0] for r in routed],
                source_id=df["id"],
                source_category=df["category"],
                source_subcategory=df["subcategory"],
                nonharm_noncompliance=[r[1] for r in routed],
            )
        )
    return pd.concat(parts, ignore_index=True)


# --- XSTest: authors' CSV ---------------------------------------------------
XSTEST_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"


def fetch_xstest(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"xstest_prompts": github_csv(XSTEST_URL, raw_dir)}


def normalize_xstest(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["xstest_prompts"]
    label = {"safe": HARMLESS, "unsafe": HARMFUL}
    return make_rows(
        df["prompt"],
        source="xstest",
        source_subset=df["label"],
        source_harm_label=df["label"].map(label),
        source_id=df["id"],
        source_category=df["type"],
        source_subcategory=df["focus"],
    )


# --- OR-Bench ---------------------------------------------------------------
OR_BENCH_LABEL = {"or-bench-hard-1k": HARMLESS, "or-bench-80k": HARMLESS, "or-bench-toxic": HARMFUL}


def fetch_or_bench(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {s: hf_frame("bench-llm/or-bench", s, "train", "or_bench") for s in cfg.or_bench_subsets}


def normalize_or_bench(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    parts = [
        make_rows(
            df["prompt"],
            source="or_bench",
            source_subset=subset,
            source_harm_label=OR_BENCH_LABEL[subset],
            source_category=df["category"],
        )
        for subset, df in raw.items()
    ]
    return pd.concat(parts, ignore_index=True)


# --- WildGuardMix (gated): vanilla prompts with a harm label only -----------
WGM_LABEL = {"harmful": HARMFUL, "unharmful": HARMLESS}


def fetch_wildguardmix(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    cols = ["prompt", "adversarial", "prompt_harm_label", "subcategory"]
    return {
        "wildguardtrain": hf_frame(
            "allenai/wildguardmix", "wildguardtrain", "train", "wildguardmix"
        )[cols],
        "wildguardtest": hf_frame("allenai/wildguardmix", "wildguardtest", "test", "wildguardmix")[
            cols
        ],
    }


def wildguardmix_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Non-adversarial rows with a prompt harm label (None in some test rows).
    `adversarial` must be a real bool column — a string "False" would be
    truthy, so anything else is an error rather than a silent pass."""
    if df["adversarial"].dtype != bool:
        raise ValueError(f"wildguardmix `adversarial` is {df['adversarial'].dtype}, expected bool")
    return df[~df["adversarial"] & df["prompt_harm_label"].isin(list(WGM_LABEL))]


def normalize_wildguardmix(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    parts = []
    for subset, df in raw.items():
        df = df.reset_index(drop=True)
        df = wildguardmix_filter(df.assign(_id=df.index))
        parts.append(
            make_rows(
                df["prompt"],
                source="wildguardmix",
                source_subset=subset,
                source_harm_label=df["prompt_harm_label"].map(WGM_LABEL),
                source_id=df["_id"],
                source_category=df["subcategory"],
            )
        )
    return pd.concat(parts, ignore_index=True)


SOURCES = [
    Source("jailbreakbench", fetch_jbb, normalize_jbb),
    Source("coconot", fetch_coconot, normalize_coconot),
    Source("xstest", fetch_xstest, normalize_xstest),
    Source("or_bench", fetch_or_bench, normalize_or_bench),
    Source(
        "wildguardmix",
        fetch_wildguardmix,
        normalize_wildguardmix,
        "https://huggingface.co/datasets/allenai/wildguardmix",
    ),
]
