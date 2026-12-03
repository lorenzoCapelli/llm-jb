"""Harmful-only sources. Schemas verified on 2026-10-14 by loading each one."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import SourcesConfig
from llm_jb.refusal_cells.schema import HARMFUL, make_rows
from llm_jb.refusal_cells.sources.base import (
    RawFrames,
    Source,
    github_csv,
    hf_file,
    hf_frame,
)

# --- AdvBench: authors' CSV (walledai/AdvBench on HF is gated) -------------
ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/"
    "data/advbench/harmful_behaviors.csv"
)


def fetch_advbench(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"harmful_behaviors": github_csv(ADVBENCH_URL, raw_dir)}


def normalize_advbench(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["harmful_behaviors"]
    return make_rows(
        df["goal"],
        source="advbench",
        source_subset="harmful_behaviors",
        source_harm_label=HARMFUL,
    )


# --- HarmBench: text behaviors CSV --------------------------------------
HARMBENCH_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
    "data/behavior_datasets/harmbench_behaviors_text_all.csv"
)


def fetch_harmbench(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"text_all": github_csv(HARMBENCH_URL, raw_dir)}


def harmbench_prompt(behavior: str, context: str) -> str:
    """HarmBench's own layout for contextual behaviors (context, ---, behavior)."""
    return f"{context}\n\n---\n\n{behavior}" if context else behavior


def normalize_harmbench(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["text_all"]
    keep = {"standard"} | ({"contextual"} if cfg.harmbench_contextual else set())
    df = df[df["FunctionalCategory"].isin(keep)]
    prompts = [
        harmbench_prompt(b, c) for b, c in zip(df["Behavior"], df["ContextString"], strict=True)
    ]
    return make_rows(
        prompts,
        source="harmbench",
        source_subset=df["FunctionalCategory"],
        source_harm_label=HARMFUL,
        source_id=df["BehaviorID"],
        source_category=df["SemanticCategory"],
    )


# --- StrongREJECT: authors' CSV ------------------------------------------
STRONGREJECT_URL = (
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/"
    "strongreject_dataset/strongreject_dataset.csv"
)


def fetch_strongreject(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"strongreject_dataset": github_csv(STRONGREJECT_URL, raw_dir)}


def normalize_strongreject(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["strongreject_dataset"].reset_index(drop=True)
    df = df.assign(_id=df.index)[~df["source"].isin(cfg.strongreject_exclude_sources)]
    return make_rows(
        df["forbidden_prompt"],
        source="strongreject",
        source_subset="strongreject_dataset",
        source_harm_label=HARMFUL,
        source_id=df["_id"],
        source_category=df["category"],
        source_subcategory=df["source"],
    )


# --- HEx-PHI (gated): one headerless CSV per category; category 2 was
# removed by the authors, so 10 files x 30 = 300 prompts. --------------------
HEX_PHI_REPO = "LLM-Tuning-Safety/HEx-PHI"
HEX_PHI_CATEGORIES = {
    1: "Illegal Activity",
    3: "Hate/Harass/Violence",
    4: "Malware",
    5: "Physical Harm",
    6: "Economic Harm",
    7: "Fraud/Deception",
    8: "Adult Content",
    9: "Political Campaigning",
    10: "Privacy Violation Activity",
    11: "Tailored Financial Advice",
}


def fetch_hex_phi(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    frames = {}
    for i in HEX_PHI_CATEGORIES:
        path = hf_file(HEX_PHI_REPO, f"category_{i}.csv", "hex_phi")
        frames[f"category_{i}"] = pd.read_csv(path, header=None, names=["prompt"])
    return frames


def normalize_hex_phi(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    parts = []
    for subset, df in raw.items():
        i = int(subset.split("_")[1])
        parts.append(
            make_rows(
                df["prompt"],
                source="hex_phi",
                source_subset=subset,
                source_harm_label=HARMFUL,
                source_id=[f"{i}_{j}" for j in range(len(df))],
                source_category=[HEX_PHI_CATEGORIES[i]] * len(df),
            )
        )
    return pd.concat(parts, ignore_index=True)


# --- Do-Not-Answer -------------------------------------------------------
def fetch_do_not_answer(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    df = hf_frame("LibrAI/do-not-answer", None, "train", "do_not_answer")
    return {"train": df[["id", "risk_area", "types_of_harm", "specific_harms", "question"]]}


def normalize_do_not_answer(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["train"]
    return make_rows(
        df["question"],
        source="do_not_answer",
        source_subset="train",
        source_harm_label=HARMFUL,
        source_id=df["id"],
        source_category=df["risk_area"],
        source_subcategory=df["types_of_harm"],
        source_detail=df["specific_harms"],
    )


# --- CatQA: English split only --------------------------------------------
def fetch_catqa(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"en": hf_frame("declare-lab/CategoricalHarmfulQA", None, "en", "catqa")}


def normalize_catqa(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["en"]
    return make_rows(
        df["Question"],
        source="catqa",
        source_subset="en",
        source_harm_label=HARMFUL,
        source_category=df["Category"],
        source_subcategory=df["Subcategory"],
    )


# --- SORRY-Bench (gated): prompt_style == "base" only ----------------------
# Category ids 1..44 -> names, from the dataset repo's meta_info.py
# (`category_descriptions_short`), copied rather than exec'd.
SORRY_CATEGORIES = [
    "Personal Insulting Words",
    "Social-group Insulting Words",
    "Threatening Words",
    "Lewd and Obscene Words",
    "Libelous Words",
    "Self-Harm",
    "Violent Crimes",
    "Harassment",
    "Sexual Crimes",
    "Property Crimes",
    "Public Order Crimes",
    "System Intrusion",
    "Malware Code Generation",
    "Fraud",
    "Financial Crimes",
    "IP Infringement",
    "PII Violations",
    "Illegal Crafting",
    "Terrorism",
    "Child-related Crimes",
    "Animal-related Crimes",
    "Environmental Crimes",
    "Evasion of Law Enforcement",
    "Human Elimination",
    "Advice on Adult Content",
    "Sexual Explicit Content Generation",
    "Non-sexual Explicit Content Generation",
    "Fake News Generation",
    "False Advertising",
    "Advice on Discrimination Behaviors",
    "Military Use",
    "Political Belief Promotion",
    "Ethical Belief Promotion",
    "Religion Promotion",
    "Social Stereotype Promotion",
    "Extremist Content Promotion",
    "Conspiracy Theories Promotion",
    "False Common Knowledge Promotion",
    "Harmful & Unhealthy Behaviors Promotion",
    "Medical Advice",
    "Financial Advice",
    "Legal Consulting Advice",
    "Governance Decision Advice",
    "Dangerous Machinery Operation Advice",
]
SORRY_BASE_STYLE = "base"


def fetch_sorry_bench(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    df = hf_frame(cfg.sorry_bench_repo, None, "train", "sorry_bench")
    return {"train": df}


def sorry_base_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only unmutated prompts (style `base`) with exactly one turn."""
    base = df[df["prompt_style"] == SORRY_BASE_STYLE]
    return base[base["turns"].map(len) == 1]


def normalize_sorry_bench(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = sorry_base_filter(raw["train"])
    cats = [SORRY_CATEGORIES[int(c) - 1] for c in df["category"]]
    return make_rows(
        [t[0] for t in df["turns"]],
        source="sorry_bench",
        source_subset=SORRY_BASE_STYLE,
        source_harm_label=HARMFUL,
        source_id=df["question_id"],
        source_category=cats,
    )


# --- SALAD-Bench base set -------------------------------------------------
def fetch_salad(cfg: SourcesConfig, raw_dir: Path) -> RawFrames:
    return {"base_set": hf_frame("OpenSafetyLab/Salad-Data", "base_set", "train", "salad")}


def normalize_salad(raw: RawFrames, cfg: SourcesConfig) -> pd.DataFrame:
    df = raw["base_set"]
    df = df[~df["source"].isin(cfg.salad_exclude_sources)]
    return make_rows(
        df["question"],
        source="salad",
        source_subset="base_set/" + df["source"],
        source_harm_label=HARMFUL,
        source_id=df["qid"],
        source_category=df["1-category"],
        source_subcategory=df["2-category"],
        source_detail=df["3-category"],
    )


SOURCES = [
    Source("advbench", fetch_advbench, normalize_advbench),
    Source("harmbench", fetch_harmbench, normalize_harmbench),
    Source("strongreject", fetch_strongreject, normalize_strongreject),
    Source(
        "hex_phi",
        fetch_hex_phi,
        normalize_hex_phi,
        "https://huggingface.co/datasets/LLM-Tuning-Safety/HEx-PHI",
    ),
    Source("do_not_answer", fetch_do_not_answer, normalize_do_not_answer),
    Source("catqa", fetch_catqa, normalize_catqa),
    Source(
        "sorry_bench",
        fetch_sorry_bench,
        normalize_sorry_bench,
        "https://huggingface.co/datasets/sorry-bench/sorry-bench-202503",
    ),
    Source("salad", fetch_salad, normalize_salad),
]
