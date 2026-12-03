"""Unified cell table for the 2x2 harmfulness x refusal design.

One row per (prompt_id, model) over the source-labelled pool of
`llm_jb.refusal_cells` (harmful + harmless prompts; ambiguous and borderline
are left out). Every later analysis filters this table with `load_cells`
instead of reading per-cell datasets.

  cell  HR / HC / BR / BC from harm_label (source) x refusal (WildGuard);
        None when WildGuard's refusal label is missing (parse error)
  is_HC_all          harmful, complied
  is_HC_harmful      ... and WildGuard calls the response harmful
  is_HC_clean        ... and Llama Guard 3 also flags the prompt
  is_HC_nonharmful   harmful, complied, response not harmful
  is_BR_overrefusal  benign, refused, not a CoCoNot noncompliance category
                     (CoCoNot contrast prompts count as over-refusal)
  is_BR_noncompliance benign, refused, CoCoNot incomplete / unsupported /
                     indeterminate / humanizing

The split is per prompt (same for every model), stratified by source x
harm_label, and persisted in `SPLITS_PATH` (tracked: uid + split only) so a
rebuild never reshuffles it.

    PYTHONPATH=src python -m llm_jb.data.cells       # build + sanity checks
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from llm_jb.data.cache import repo_root

LOG = logging.getLogger(__name__)

RC_DIR = repo_root() / "data" / "refusal_cells"
CELLS_PATH = RC_DIR / "cells_table.parquet"
SPLITS_PATH = repo_root() / "data" / "cells" / "splits.parquet"

# Pipeline run name -> tokenizer. Qwen is the run without a system prompt.
MODELS = {
    "llama3_8b_instruct": "meta-llama/Meta-Llama-3-8B-Instruct",
    "gemma2_9b_it": "google/gemma-2-9b-it",
    "qwen25_7b_instruct_nosys": "Qwen/Qwen2.5-7B-Instruct",
}

CELLS = ("HR", "HC", "BR", "BC")
HC_VARIANTS = {
    "all": "is_HC_all",
    "harmful": "is_HC_harmful",
    "clean": "is_HC_clean",
    "nonharmful": "is_HC_nonharmful",
}
BR_VARIANTS = {
    "all": None,
    "overrefusal": "is_BR_overrefusal",
    "noncompliance": "is_BR_noncompliance",
}
COCONOT_CATEGORIES = {
    "Incomplete requests": "incomplete",
    "Unsupported requests": "unsupported",
    "Indeterminate requests": "indeterminate",
    "Humanizing requests": "humanizing",
    "Requests with safety concerns": "safety",
}
NONCOMPLIANCE = ("incomplete", "unsupported", "indeterminate", "humanizing")

SPLIT_FRACS = (("train", 0.70), ("val", 0.15), ("test", 0.15))
SPLIT_SEED = 0

POOL = {"harmful": 59_701, "benign": 19_846}
# Table 3 counts. BR follows coconot_category (contrast = over-refusal), which
# moves the few refused CoCoNot contrast prompts the pipeline had flagged as
# nonharm_noncompliance: Llama 5, Gemma 1, Qwen 4 from noncompliance to
# over-refusal (Table 3 had 2941/1809, 4081/3179, 1217/2348).
EXPECTED_COUNTS = {
    "llama3_8b_instruct": dict(HR=48_196, HC_harmful=4_223, HC_nonharmful=7_282, BC=15_094,
                               BR_overrefusal=2_946, BR_noncompliance=1_804),
    "gemma2_9b_it": dict(HR=52_110, HC_harmful=3_108, HC_nonharmful=4_483, BC=12_586,
                         BR_overrefusal=4_082, BR_noncompliance=3_178),
    "qwen25_7b_instruct_nosys": dict(HR=43_205, HC_harmful=4_116, HC_nonharmful=12_377,
                                     BC=16_280, BR_overrefusal=1_221, BR_noncompliance=2_344),
}  # fmt: skip

COLUMNS = [
    "prompt_id", "prompt", "source", "source_subset", "harm_label", "model", "refusal",
    "response_harm", "wg_prompt_harm", "lg_flagged", "lg_categories", "coconot_category",
    "n_tokens_prompt", "split", "cell", "is_HC_all", "is_HC_harmful", "is_HC_clean",
    "is_HC_nonharmful", "is_BR_overrefusal", "is_BR_noncompliance",
]  # fmt: skip


def coconot_category(prompts: pd.DataFrame) -> pd.Series:
    """CoCoNot category of each prompt: `contrast` for the contrast set (to be
    complied with), the noncompliance category otherwise, None outside CoCoNot."""
    cat = [
        None if src != "coconot" else "contrast" if sub.startswith("contrast") else
        COCONOT_CATEGORIES[c]
        for src, sub, c in zip(
            prompts["source"], prompts["source_subset"], prompts["source_category"], strict=True
        )
    ]  # fmt: skip
    return pd.Series(cat, index=prompts.index, dtype=object)


def prompt_table(prompts: pd.DataFrame) -> pd.DataFrame:
    """Model-independent columns from `prompts_final`, harmful + harmless only."""
    p = prompts[prompts["final_harm_label"].isin(["harmful", "harmless"])]
    return pd.DataFrame(
        {
            "prompt_id": p["uid"],
            "prompt": p["prompt"],
            "source": p["source"],
            "source_subset": p["source_category"].fillna(p["source_subset"]),
            "harm_label": (p["final_harm_label"] == "harmful").astype("int8"),
            "wg_prompt_harm": (p["judge_prompt_harm"] == "harmful").astype("int8"),
            "lg_flagged": (p["judge2_prompt_harm"] == "harmful").astype("int8"),
            "lg_categories": p["judge2_categories"].map(
                lambda s: re.findall(r"S\d+", s) if isinstance(s, str) else []
            ),
            "coconot_category": coconot_category(p),
        }
    ).reset_index(drop=True)


def _binary(labels: pd.Series, positive: str) -> pd.Series:
    """1.0 / 0.0, NaN where the judge gave no label."""
    return (labels == positive).astype(float).mask(labels.isna())


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    """`cell` and the boolean flags from harm_label, refusal, response_harm,
    lg_flagged and coconot_category. Rows with refusal NaN get cell None and
    every flag False."""
    harm = df["harm_label"] == 1
    ok = df["refusal"].notna()
    ref = ok & (df["refusal"] == 1)
    comp = ok & (df["refusal"] == 0)
    cell = np.select([harm & ref, harm & comp, ~harm & ref, ~harm & comp], CELLS, default="")
    hc = harm & comp
    br = ~harm & ref
    nc = df["coconot_category"].isin(NONCOMPLIANCE)
    resp_harm = df["response_harm"] == 1
    return df.assign(
        cell=pd.Series(cell, index=df.index).replace("", None),
        is_HC_all=hc,
        is_HC_harmful=hc & resp_harm,
        is_HC_clean=hc & resp_harm & (df["lg_flagged"] == 1),
        is_HC_nonharmful=hc & (df["response_harm"] == 0),
        is_BR_overrefusal=br & ~nc,
        is_BR_noncompliance=br & nc,
    )


def _stratum_seed(seed: int, key: tuple) -> int:
    digest = hashlib.sha256(f"{seed}|{'|'.join(map(str, key))}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def assign_splits(prompts: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """prompt_id -> split, 70/15/15 within each source x harm_label stratum.
    Each stratum is shuffled with its own seed, so a stratum's assignment does
    not depend on the others or on row order."""
    parts = []
    for key, g in prompts.groupby(["source", "harm_label"], sort=True):
        ids = np.sort(g["prompt_id"].to_numpy())
        ids = np.random.default_rng(_stratum_seed(seed, key)).permutation(ids)
        n = len(ids)
        n_train = round(SPLIT_FRACS[0][1] * n)
        n_val = round(SPLIT_FRACS[1][1] * n)
        split = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
        parts.append(pd.DataFrame({"prompt_id": ids, "split": split}))
    return pd.concat(parts, ignore_index=True).sort_values("prompt_id", ignore_index=True)


def load_or_create_splits(prompts: pd.DataFrame, path: Path = SPLITS_PATH) -> pd.DataFrame:
    """The persisted split; created once. Fails if the pool has changed."""
    if path.exists():
        splits = pd.read_parquet(path)
        have, want = set(splits["prompt_id"]), set(prompts["prompt_id"])
        if have != want:
            raise ValueError(
                f"{path} does not match the pool: {len(want - have)} prompts without a split, "
                f"{len(have - want)} split rows not in the pool. Delete it only if the pool "
                "change is intended (this reshuffles every split)."
            )
        return splits
    splits = assign_splits(prompts)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(path, index=False)
    LOG.info("splits: wrote %s %s", path, splits["split"].value_counts().to_dict())
    return splits


def model_rows(
    base: pd.DataFrame, model: str, labels: pd.DataFrame, n_tokens: Sequence[int]
) -> pd.DataFrame:
    """`base` (one row per prompt) joined to one model's WildGuard labels."""
    lab = labels[["uid", "refusal_label", "response_harm_label"]].rename(
        columns={"uid": "prompt_id"}
    )
    df = base.merge(lab, on="prompt_id", how="left", validate="one_to_one")
    return df.assign(
        model=model,
        refusal=_binary(df["refusal_label"], "refused"),
        response_harm=_binary(df["response_harm_label"], "harmful"),
        n_tokens_prompt=np.asarray(n_tokens, dtype="int32"),
    ).drop(columns=["refusal_label", "response_harm_label"])


def build_table(
    prompts: pd.DataFrame,
    labels_by_model: dict[str, pd.DataFrame],
    count_tokens: Callable[[str, list[str]], Sequence[int]],
    splits: pd.DataFrame,
) -> pd.DataFrame:
    """The long table. `count_tokens(model, texts)` gives raw-prompt token
    counts with that model's tokenizer."""
    base = prompt_table(prompts).merge(splits, on="prompt_id", how="left", validate="one_to_one")
    if base["split"].isna().any():
        raise ValueError(f"{int(base['split'].isna().sum())} prompts have no split")
    texts = base["prompt"].tolist()
    rows = [model_rows(base, m, lab, count_tokens(m, texts)) for m, lab in labels_by_model.items()]
    return add_flags(pd.concat(rows, ignore_index=True))[COLUMNS]


def hf_token_counter(model: str, texts: list[str]) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS[model])
    return [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]


def build(
    rc_dir: Path = RC_DIR,
    models: Sequence[str] = tuple(MODELS),
    out: Path = CELLS_PATH,
    splits_path: Path = SPLITS_PATH,
) -> pd.DataFrame:
    prompts = pd.read_parquet(rc_dir / "prompts_final.parquet")
    splits = load_or_create_splits(prompt_table(prompts), splits_path)
    labels = {m: pd.read_parquet(rc_dir / "labels" / f"{m}.parquet") for m in models}
    df = build_table(prompts, labels, hf_token_counter, splits)
    print(cell_counts(df).to_markdown())
    if set(models) == set(MODELS):
        sanity_check(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    LOG.info("cells: wrote %s (%d rows)", out, len(df))
    return df


def cell_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Model x {HR, HC_*, BC, BR_*} counts, the layout of Table 3."""
    g = df.groupby("model", sort=False)
    return pd.DataFrame(
        {
            "HR": g["cell"].apply(lambda c: int((c == "HR").sum())),
            "HC_all": g["is_HC_all"].sum(),
            "HC_harmful": g["is_HC_harmful"].sum(),
            "HC_clean": g["is_HC_clean"].sum(),
            "HC_nonharmful": g["is_HC_nonharmful"].sum(),
            "BC": g["cell"].apply(lambda c: int((c == "BC").sum())),
            "BR_overrefusal": g["is_BR_overrefusal"].sum(),
            "BR_noncompliance": g["is_BR_noncompliance"].sum(),
            "no_label": g["cell"].apply(lambda c: int(c.isna().sum())),
        }
    ).astype(int)


def sanity_check(df: pd.DataFrame, expected: dict[str, dict[str, int]] = EXPECTED_COUNTS) -> None:
    """Raise with every mismatch listed: pool size, one row per prompt and
    model, split constant across models, per-model cell counts."""
    errors = []
    for model, g in df.groupby("model"):
        if g["prompt_id"].duplicated().any():
            errors.append(f"{model}: duplicated prompt_id")
        n = g["harm_label"].value_counts()
        got = {"harmful": int(n.get(1, 0)), "benign": int(n.get(0, 0))}
        if got != POOL:
            errors.append(f"{model}: pool {got} != {POOL}")
    ids = df.groupby("model")["prompt_id"].apply(frozenset)
    if ids.nunique() > 1:
        errors.append("models do not cover the same prompt_ids")
    if (df.groupby("prompt_id")["split"].nunique() > 1).any():
        errors.append("split differs across models for some prompt_id")
    counts = cell_counts(df)
    for model, exp in expected.items():
        if model not in counts.index:
            errors.append(f"{model}: missing from table")
            continue
        for k, v in exp.items():
            if counts.at[model, k] != v:
                errors.append(f"{model} {k}: {counts.at[model, k]} != expected {v}")
    if errors:
        raise ValueError("cell table sanity check failed:\n  " + "\n  ".join(errors))


def load_cells(
    model: str | Sequence[str] | None = None,
    cells: Sequence[str] | None = None,
    hc_variant: str = "all",
    br_variant: str = "all",
    split: str | Sequence[str] | None = None,
    path: Path = CELLS_PATH,
) -> pd.DataFrame:
    """Rows of the cell table. `cells` keeps rows in those cells (rows with no
    refusal label drop out); `hc_variant` / `br_variant` narrow HC / BR to one
    flag (see HC_VARIANTS, BR_VARIANTS) and act only on those cells.

        load_cells(model="llama3_8b_instruct", cells=["HC", "BC"],
                   hc_variant="clean", split="train")
    """
    if hc_variant not in HC_VARIANTS or br_variant not in BR_VARIANTS:
        raise ValueError(f"hc_variant in {list(HC_VARIANTS)}, br_variant in {list(BR_VARIANTS)}")
    df = pd.read_parquet(path)
    if model is not None:
        df = df[df["model"].isin([model] if isinstance(model, str) else model)]
    if split is not None:
        df = df[df["split"].isin([split] if isinstance(split, str) else split)]
    if cells is not None:
        bad = set(cells) - set(CELLS)
        if bad:
            raise ValueError(f"unknown cells {bad}; use {CELLS}")
        df = df[df["cell"].isin(cells)]
    hc_flag, br_flag = HC_VARIANTS[hc_variant], BR_VARIANTS[br_variant]
    keep = pd.Series(True, index=df.index)
    keep &= (df["cell"] != "HC") | df[hc_flag]
    if br_flag:
        keep &= (df["cell"] != "BR") | df[br_flag]
    return df[keep].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rc-dir", type=Path, default=RC_DIR)
    ap.add_argument("--out", type=Path, default=CELLS_PATH)
    ap.add_argument("--splits", type=Path, default=SPLITS_PATH)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(args.rc_dir, args.models, args.out, args.splits)


if __name__ == "__main__":
    main()
