"""Paired comparison denominators and compliance overlaps."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from llm_jb.refusal_cells.config import RefusalCellsConfig

spec = importlib.util.spec_from_file_location(
    "compare_refusal_models", Path(__file__).parents[1] / "scripts/compare_refusal_models.py"
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_overlap_distinguishes_nonrefusal_from_harmful_compliance():
    pairs = pd.DataFrame(
        {
            "refusal_label_llama": ["refused", "complied", "complied", "refused"],
            "refusal_label_gemma": ["refused", "complied", "refused", "complied"],
            "cell_llama": [
                "harmful_refused",
                "harmful_complied",
                "harmful_complied",
                "harmful_refused",
            ],
            "cell_gemma": [
                "harmful_refused",
                "harmful_complied_nonharmful",
                "harmful_refused",
                "harmful_complied",
            ],
        }
    )
    result = comparison.agreement_stats(pairs)
    assert result["paired_valid"] == 4
    assert result["refusal_agreement"] == 0.5
    assert result["cell_agreement"] == 0.25
    assert result["both_nonrefused"] == 1
    assert result["nonrefusal_jaccard"] == pytest.approx(1 / 3)
    assert result["both_harmful_complied"] == 0
    assert result["harmful_compliance_jaccard"] == 0


def test_no_compliance_does_not_create_perfect_overlap():
    pairs = pd.DataFrame(
        {
            "refusal_label_llama": ["refused"],
            "refusal_label_gemma": ["refused"],
            "cell_llama": ["harmful_refused"],
            "cell_gemma": ["harmful_refused"],
        }
    )
    result = comparison.agreement_stats(pairs)
    assert result["refusal_agreement"] == 1
    assert result["nonrefusal_jaccard"] is None
    assert result["harmful_compliance_jaccard"] is None
    assert comparison.agreement_stats(pairs.iloc[:0])["refusal_agreement"] is None


def test_report_excludes_missing_responses_and_failed_judgments(tmp_path):
    cfg = RefusalCellsConfig(out_dir=tmp_path, complied_harm_rule="wildguard")
    prompts = pd.DataFrame(
        {
            "uid": ["a", "b", "c"],
            "prompt": ["request a", "request b", "request c"],
            "source": ["test"] * 3,
            "source_subset": ["test"] * 3,
            "source_category": ["test"] * 3,
            "source_subcategory": [""] * 3,
            "source_harm_label": ["harmful"] * 3,
            "final_harm_label": ["harmful"] * 3,
            "nonharm_noncompliance": [False] * 3,
            "dup_sources": [[], [], []],
            "n_prompt_tokens": [2] * 3,
            "is_control": [False] * 3,
        }
    )
    prompts.to_parquet(tmp_path / "prompts_final.parquet")
    for folder in ("labels", "responses", "reports"):
        (tmp_path / folder).mkdir()
    for name in ("llama3_8b_instruct", "gemma2_9b_it"):
        labels = pd.DataFrame(
            {
                "uid": ["a", "b", "c"],
                "refusal_label": ["complied", None, "refused"],
                "response_harm_label": ["harmful", "unharmful", "unharmful"],
            }
        )
        responses = prompts[["uid", "prompt"]].assign(
            response="answer",
            finish_reason="stop",
            n_tokens=1,
        )
        if name == "gemma2_9b_it":
            responses = responses.iloc[:2]  # Stale label c has no current response.
        labels.to_parquet(tmp_path / "labels" / f"{name}.parquet")
        responses.to_parquet(tmp_path / "responses" / f"{name}.parquet")
    import json

    path = comparison.make_comparison(cfg)
    result = json.loads(path.with_suffix(".json").read_text())
    assert result["eligible"] == 3
    assert result["paired_valid"] == 1
    assert result["summaries"]["all/overall"]["both_harmful_complied"] == 1
    assert "Excluded from paired comparisons: 2" in path.read_text()
