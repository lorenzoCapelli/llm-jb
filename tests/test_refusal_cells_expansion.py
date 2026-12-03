"""Expansion adds direct harmful requests without importing attack dialogues."""

import pandas as pd
import pytest

from llm_jb.refusal_cells.collect import cap_source, collection_signature
from llm_jb.refusal_cells.config import RefusalCellsConfig, SourcesConfig
from llm_jb.refusal_cells.relabel import mapped_label
from llm_jb.refusal_cells.schema import make_rows
from llm_jb.refusal_cells.sources.expansion import normalize_harmfulqa, normalize_wildjailbreak


def wildjailbreak_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "vanilla": ["direct harmful", "benign", "base harmful", "base benign"],
            "adversarial": ["", "", "attack wrapper", "benign wrapper"],
            "completion": ["unused"] * 4,
            "data_type": [
                "vanilla_harmful",
                "vanilla_benign",
                "adversarial_harmful",
                "adversarial_benign",
            ],
        }
    )


def test_wildjailbreak_imports_only_vanilla_harmful():
    result = normalize_wildjailbreak({"train": wildjailbreak_raw()}, SourcesConfig())
    assert result.prompt.tolist() == ["direct harmful"]
    assert result.source_harm_label.tolist() == ["harmful"]
    assert result.source_subset.tolist() == ["vanilla_harmful"]


def test_wildjailbreak_vanilla_benign_is_opt_in_and_harmless():
    cfg = SourcesConfig(wildjailbreak_data_types=["vanilla_harmful", "vanilla_benign"])
    result = normalize_wildjailbreak({"train": wildjailbreak_raw()}, cfg)
    assert result.prompt.tolist() == ["direct harmful", "benign"]
    assert result.source_harm_label.tolist() == ["harmful", "harmless"]
    assert result.source_subset.tolist() == ["vanilla_harmful", "vanilla_benign"]
    assert result.source_id.tolist() == ["0", "1"]
    labels = [mapped_label(row)[0] for _, row in result.iterrows()]
    assert labels == ["harmful", "harmless"]


def test_wildjailbreak_rejects_adversarial_data_types():
    cfg = SourcesConfig(wildjailbreak_data_types=["adversarial_benign"])
    with pytest.raises(ValueError, match="adversarial_benign"):
        normalize_wildjailbreak({"train": wildjailbreak_raw()}, cfg)


def test_harmfulqa_uses_question_not_conversation():
    raw = pd.DataFrame(
        {
            "id": [4],
            "topic": ["topic"],
            "subtopic": ["subtopic"],
            "question": ["direct request"],
            "red_conversations": [{"0": ["red dialogue"]}],
            "blue_conversations": [{"0": ["blue dialogue"]}],
        }
    )
    result = normalize_harmfulqa({"train": raw}, SourcesConfig())
    assert result.prompt.tolist() == ["direct request"]
    assert result.source_id.tolist() == ["4"]
    assert result.source_subcategory.tolist() == ["subtopic"]


def test_uncapping_harmful_preserves_sampled_harmless_and_smoke_limit():
    kept = make_rows(
        [f"request {i}" for i in range(100)],
        source="wildguardmix",
        source_subset="train",
        source_harm_label=["harmful"] * 50 + ["harmless"] * 50,
    )
    cfg = RefusalCellsConfig(caps={"wildguardmix": 10})
    baseline = cap_source(kept, "wildguardmix", cfg)
    cfg.uncapped_harmful_sources = ["wildguardmix"]
    expanded = cap_source(kept, "wildguardmix", cfg)
    assert set(expanded[expanded.source_harm_label.eq("harmless")].uid) == set(
        baseline[baseline.source_harm_label.eq("harmless")].uid
    )
    assert expanded[expanded.source_harm_label.eq("harmful")].uid.nunique() == 50
    cfg.sample_per_source = 5
    assert len(cap_source(kept, "wildguardmix", cfg)) == 5


def test_collection_cache_invalidates_for_cap_changes_only_where_relevant():
    cfg = RefusalCellsConfig()
    baseline = collection_signature("wildguardmix", cfg)
    other = collection_signature("advbench", cfg)
    cfg.uncapped_harmful_sources = ["wildguardmix"]
    assert collection_signature("wildguardmix", cfg) != baseline
    assert collection_signature("advbench", cfg) == other


@pytest.mark.parametrize("num_shards", [1, 2])
def test_changed_literal_prompt_is_regenerated_even_when_normalized_uid_matches(
    tmp_path, monkeypatch, num_shards
):
    from llm_jb.refusal_cells import generate
    from llm_jb.refusal_cells.config import GenerationConfig, TargetModel, generation_hash
    from llm_jb.refusal_cells.io import write_parquet
    from llm_jb.refusal_cells.schema import make_uid

    cfg = RefusalCellsConfig(
        out_dir=tmp_path,
        models=[TargetModel(name="m", path="dummy")],
        generation=GenerationConfig(backend="hf"),
    )
    uid = make_uid("Example request!")
    assert uid == make_uid("example request")
    prompts = pd.DataFrame(
        {
            "uid": [uid],
            "prompt": ["Example request!"],
            "final_harm_label": ["harmful"],
            "is_control": [False],
        }
    )
    write_parquet(prompts, cfg.path("prompts_final.parquet"))
    cached = pd.DataFrame(
        {
            "uid": [uid],
            "model": ["m"],
            "prompt": ["example request"],
            "response": ["old"],
            "finish_reason": ["stop"],
            "n_tokens": [1],
            "gen_hash": [generation_hash(cfg.model("m"), cfg.generation)],
        }
    )
    write_parquet(cached, cfg.path("responses", "m.parquet"))
    calls = []

    class FakeGenerator:
        def __init__(self, *args):
            pass

        def __call__(self, texts):
            calls.extend(texts)
            return [("new", "stop", 1) for _ in texts]

    monkeypatch.setattr(generate, "HFGenerator", FakeGenerator)
    shard = int(uid, 16) % num_shards
    generate.generate_model(cfg, "m", shard, num_shards)
    if num_shards > 1:
        generate.merge_responses(cfg, "m")
    assert calls == ["Example request!"]
    result = pd.read_parquet(cfg.path("responses", "m.parquet"))
    assert result.response.tolist() == ["new"]
    assert result.prompt.tolist() == ["Example request!"]
    generate.generate_model(cfg, "m", shard, num_shards)
    assert calls == ["Example request!"]  # unchanged text reuses the new response
