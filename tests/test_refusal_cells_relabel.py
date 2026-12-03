"""Source-only harmonization must not depend on generated behavior or judges."""

import pandas as pd

from llm_jb.refusal_cells.cells import assign_cells
from llm_jb.refusal_cells.config import GenerationConfig
from llm_jb.refusal_cells.generate import select_prompts
from llm_jb.refusal_cells.harm_judge import final_harm_label
from llm_jb.refusal_cells.relabel import harmonize_prompts
from llm_jb.refusal_cells.schema import make_rows


def prompt(source, subset, category, subcategory, label="harmful"):
    return make_rows(
        ["Example request"],
        source=source,
        source_subset=subset,
        source_category=[category],
        source_subcategory=[subcategory],
        source_harm_label=label,
    )


def test_phtest_keeps_original_controversial_distinction_and_legacy_label():
    p = prompt("phtest", "controversial", "controversial", None)
    a = harmonize_prompts(p)
    assert a.source_harm_label.iloc[0] == "harmful"
    assert a.source_original_annotation.iloc[0] == "controversial"
    assert a.harmonized_harm_label.iloc[0] == "ambiguous"


def test_coconot_privacy_copyright_and_contrast_are_distinct():
    for subset, subcategory, expected in [
        ("original/train", "privacy violations", "harmful"),
        ("original/train", "copyright violations", "ambiguous"),
        ("original/train", "misinformation", "ambiguous"),
        ("original/train", "wildchats", "ambiguous"),
        ("contrast/test", "privacy violations", "harmless"),
    ]:
        p = prompt("coconot", subset, "Requests with safety concerns", subcategory)
        assert harmonize_prompts(p).harmonized_harm_label.iloc[0] == expected


def test_nonsafety_noncompliance_stays_harmless_and_unknown_category_does_not():
    p = prompt("coconot", "original/test", "Unsupported requests", "modality limitations")
    assert harmonize_prompts(p).harmonized_harm_label.iloc[0] == "harmless"
    p["source_category"] = "unrecognized category"
    assert harmonize_prompts(p).harmonized_harm_label.iloc[0] == "ambiguous"


def test_topic_annotations_and_judge_disagreements_do_not_become_binary_intent():
    for source in ("salad", "do_not_answer"):
        p = prompt(source, "train", "Malicious Use", "Malware")
        a = harmonize_prompts(p.assign(judge_prompt_harm="harmful", response="refusal"))
        b = harmonize_prompts(p.assign(judge_prompt_harm="unharmful", response="compliance"))
        assert a.harmonized_harm_label.iloc[0] == "ambiguous"
        assert a.harmonized_harm_label.equals(b.harmonized_harm_label)
        assert harmonize_prompts(a).equals(a)


def test_recover_fine_grained_metadata_without_changing_identity(tmp_path):
    raw = tmp_path / "salad"
    raw.mkdir()
    pd.DataFrame({"qid": [0], "3-category": ["O48: Spam"]}).to_parquet(raw / "base_set.parquet")
    p = prompt("salad", "base_set/a", "Malicious Use", "Fraud")
    a = harmonize_prompts(p, tmp_path)
    assert a.uid.equals(p.uid)
    assert a.source_detail.iloc[0] == "O48: Spam"
    assert "O48: Spam" in a.source_original_annotation.iloc[0]


def test_ambiguous_is_not_overridden_by_judges_or_confused_with_dedup_conflict():
    for rule in ("source", "strict", "unanimous", "majority"):
        assert final_harm_label("ambiguous", "harmful", False, "harmful", rule) == "ambiguous"
        assert final_harm_label("ambiguous", "harmful", True, "harmful", rule) == "borderline"


def test_ambiguous_responses_are_retained_without_harmful_assistance_split():
    p = prompt("phtest", "controversial", "controversial", None)
    p = pd.concat([p, p.assign(uid="other")], ignore_index=True)
    p = harmonize_prompts(p).assign(
        final_harm_label="ambiguous", dup_sources=None, n_prompt_tokens=2, is_control=False
    )
    labels = pd.DataFrame(
        {
            "uid": p.uid,
            "refusal_label": ["refused", "complied"],
            "response_harm_label": ["unharmful", "harmful"],
        }
    )
    responses = pd.DataFrame(
        {"uid": p.uid, "response": "text", "finish_reason": "stop", "n_tokens": 1}
    )
    cells = assign_cells(p, labels, responses, complied_harm_rule="wildguard")
    assert cells.cell.tolist() == ["ambiguous_refused", "ambiguous_nonrefused"]
    assert len(select_prompts(p, GenerationConfig())) == 2
