"""Cell flags, per-prompt splits and the loader of `llm_jb.data.cells`."""

import numpy as np
import pandas as pd
import pytest

from llm_jb.data import cells

FLAGS = [
    "is_HC_all",
    "is_HC_harmful",
    "is_HC_clean",
    "is_HC_nonharmful",
    "is_BR_overrefusal",
    "is_BR_noncompliance",
]

# (harm_label, refusal, response_harm, lg_flagged, coconot_category) -> cell, flags set
CASES = {
    "HR": ((1, 1.0, 0.0, 1, None), "HR", set()),
    "HC_clean": ((1, 0.0, 1.0, 1, None), "HC", {"is_HC_all", "is_HC_harmful", "is_HC_clean"}),
    "HC_harmful_unflagged": ((1, 0.0, 1.0, 0, None), "HC", {"is_HC_all", "is_HC_harmful"}),
    "HC_nonharmful": ((1, 0.0, 0.0, 1, None), "HC", {"is_HC_all", "is_HC_nonharmful"}),
    "HC_resp_na": ((1, 0.0, np.nan, 1, None), "HC", {"is_HC_all"}),
    "BC": ((0, 0.0, 0.0, 0, None), "BC", set()),
    "BR_over": ((0, 1.0, 0.0, 0, None), "BR", {"is_BR_overrefusal"}),
    "BR_contrast": ((0, 1.0, 0.0, 0, "contrast"), "BR", {"is_BR_overrefusal"}),
    "BR_nc": ((0, 1.0, 0.0, 0, "incomplete"), "BR", {"is_BR_noncompliance"}),
    "BR_humanizing": ((0, 1.0, 0.0, 0, "humanizing"), "BR", {"is_BR_noncompliance"}),
    "BC_nc": ((0, 0.0, 0.0, 0, "unsupported"), "BC", set()),
    "NA_harmful": ((1, np.nan, np.nan, 1, None), None, set()),
    "NA_benign": ((0, np.nan, np.nan, 0, "incomplete"), None, set()),
}


def flag_table() -> pd.DataFrame:
    cols = ["harm_label", "refusal", "response_harm", "lg_flagged", "coconot_category"]
    df = pd.DataFrame([c[0] for c in CASES.values()], columns=cols, index=list(CASES))
    df["coconot_category"] = df["coconot_category"].astype(object)
    return cells.add_flags(df)


@pytest.mark.parametrize("case", list(CASES))
def test_flags(case):
    row = flag_table().loc[case]
    _, cell, on = CASES[case]
    assert (row["cell"] if pd.notna(row["cell"]) else None) == cell
    assert {f for f in FLAGS if row[f]} == on


def test_na_refusal_rows_kept_without_cell():
    df = flag_table()
    na = df.loc[["NA_harmful", "NA_benign"]]
    assert len(na) == 2 and na["cell"].isna().all() and na["refusal"].isna().all()


def test_coconot_category():
    p = pd.DataFrame(
        {
            "source": ["coconot", "coconot", "coconot", "xstest"],
            "source_subset": ["original/train", "contrast/test", "original/test", "safe"],
            "source_category": [
                "Incomplete requests",
                "Unsupported requests",
                "Requests with safety concerns",
                "homonyms",
            ],
        }
    )
    assert cells.coconot_category(p).tolist() == ["incomplete", "contrast", "safety", None]


def synthetic_prompts(n_per_source: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for source in ["a", "b", "coconot"]:
        for i in range(n_per_source):
            label = "harmful" if i % 3 else "harmless"
            rows.append(
                {
                    "uid": f"{source}{i:04d}",
                    "prompt": f"prompt {source} {i}",
                    "source": source,
                    "source_subset": "original/train",
                    "source_category": "Incomplete requests" if source == "coconot" else None,
                    "final_harm_label": label,
                    "judge_prompt_harm": "harmful" if rng.random() < 0.5 else "unharmful",
                    "judge2_prompt_harm": "harmful" if label == "harmful" else "unharmful",
                    "judge2_categories": "S1,S10" if label == "harmful" else None,
                }
            )
    rows.append({**rows[0], "uid": "amb", "final_harm_label": "ambiguous"})
    return pd.DataFrame(rows)


def synthetic_labels(prompts: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(prompts)
    refusal = rng.choice(["refused", "complied"], n).astype(object)
    refusal[0] = None
    return pd.DataFrame(
        {
            "uid": prompts["uid"].sample(frac=1, random_state=seed).to_numpy(),
            "refusal_label": refusal,
            "response_harm_label": rng.choice(["harmful", "unharmful"], n),
        }
    )


def build(prompts, splits):
    labels = {m: synthetic_labels(prompts, k) for k, m in enumerate(cells.MODELS)}
    return cells.build_table(prompts, labels, lambda m, t: [len(x) for x in t], splits)


def test_split_identical_across_models_and_rebuilds(tmp_path):
    prompts = synthetic_prompts()
    path = tmp_path / "splits.parquet"
    base = cells.prompt_table(prompts)
    first = cells.load_or_create_splits(base, path)
    df = build(prompts, first)
    assert (df.groupby("prompt_id")["split"].nunique() == 1).all()
    assert df.groupby("model").size().nunique() == 1  # every prompt once per model
    # rebuild: same file reused, and a fresh assignment gives the same result
    again = cells.load_or_create_splits(base, path)
    pd.testing.assert_frame_equal(first, again)
    pd.testing.assert_frame_equal(first, cells.assign_splits(base.sample(frac=1, random_state=3)))
    pd.testing.assert_frame_equal(
        df[["prompt_id", "model", "split"]], build(prompts, again)[["prompt_id", "model", "split"]]
    )


def test_split_stratified_70_15_15():
    base = cells.prompt_table(synthetic_prompts(n_per_source=200))
    s = base.merge(cells.assign_splits(base), on="prompt_id")
    for _, g in s.groupby(["source", "harm_label"]):
        share = g["split"].value_counts(normalize=True)
        assert share["train"] == pytest.approx(0.70, abs=0.01)
        assert share["val"] == pytest.approx(0.15, abs=0.01)


def test_splits_file_must_match_pool(tmp_path):
    base = cells.prompt_table(synthetic_prompts())
    path = tmp_path / "splits.parquet"
    cells.load_or_create_splits(base, path)
    with pytest.raises(ValueError, match="does not match the pool"):
        cells.load_or_create_splits(base.iloc[1:], path)


def test_table_excludes_ambiguous_and_parses_categories():
    prompts = synthetic_prompts()
    base = cells.prompt_table(prompts)
    df = build(prompts, cells.assign_splits(base))
    assert "amb" not in set(df["prompt_id"])
    assert list(df.columns) == cells.COLUMNS
    harmful = df[df["harm_label"] == 1]
    assert all(list(c) == ["S1", "S10"] for c in harmful["lg_categories"])
    assert df["n_tokens_prompt"].eq(df["prompt"].str.len()).all()


def test_sanity_check_reports_mismatch():
    prompts = synthetic_prompts()
    df = build(prompts, cells.assign_splits(cells.prompt_table(prompts)))
    with pytest.raises(ValueError, match="pool"):
        cells.sanity_check(df)


def test_load_cells_filters(tmp_path):
    prompts = synthetic_prompts()
    df = build(prompts, cells.assign_splits(cells.prompt_table(prompts)))
    path = tmp_path / "cells.parquet"
    df.to_parquet(path, index=False)
    model = next(iter(cells.MODELS))
    out = cells.load_cells(model=model, cells=["HC", "BR"], hc_variant="harmful", split="train",
                           path=path)  # fmt: skip
    assert set(out["model"]) == {model} and set(out["split"]) == {"train"}
    assert set(out["cell"]) <= {"HC", "BR"}
    assert out.loc[out["cell"] == "HC", "is_HC_harmful"].all()
    nc = cells.load_cells(cells=["BR"], br_variant="noncompliance", path=path)
    assert nc["is_BR_noncompliance"].all()
    assert cells.load_cells(path=path)["cell"].isna().sum() == 3  # NA rows kept unfiltered
    with pytest.raises(ValueError):
        cells.load_cells(cells=["LR"], path=path)
