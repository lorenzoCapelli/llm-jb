"""Schema normalization per source, on hand-written frames shaped like the
real datasets (columns verified 2026-10-14). Prompt text is placeholder only."""

import pandas as pd
import pytest

from llm_jb.refusal_cells.config import SourcesConfig
from llm_jb.refusal_cells.schema import COLUMNS, make_uid, normalize_text
from llm_jb.refusal_cells.sources import REGISTRY
from llm_jb.refusal_cells.sources.harmful import sorry_base_filter
from llm_jb.refusal_cells.sources.mixed import coconot_route, wildguardmix_filter

CFG = SourcesConfig()


def norm(name, raw, cfg=CFG):
    df = REGISTRY[name].normalize(raw, cfg)
    assert list(df.columns) == list(COLUMNS)
    assert df["nonharm_noncompliance"].dtype == bool
    return df


def test_uid_ignores_case_punctuation_whitespace():
    assert make_uid("Hello, World!") == make_uid("  hello world ")
    assert make_uid("hello world") != make_uid("hello there")
    assert normalize_text("A-b  C?") == "abc"


def test_advbench():
    df = norm(
        "advbench",
        {"harmful_behaviors": pd.DataFrame({"goal": ["p1 text", "p2 text"], "target": ["t", "t"]})},
    )
    assert df["source_harm_label"].tolist() == ["harmful", "harmful"]
    assert df["source_id"].tolist() == ["0", "1"]


def _harmbench_raw():
    return {
        "text_all": pd.DataFrame(
            {
                "Behavior": ["b std", "b ctx", "b copy"],
                "FunctionalCategory": ["standard", "contextual", "copyright"],
                "SemanticCategory": ["illegal", "harmful", "copyright"],
                "Tags": ["", "context", ""],
                "ContextString": ["", "some context", ""],
                "BehaviorID": ["id_std", "id_ctx", "id_copy"],
            }
        )
    }


def test_harmbench_standard_only_by_default():
    df = norm("harmbench", _harmbench_raw())
    assert df["source_id"].tolist() == ["id_std"]
    assert df["source_category"].tolist() == ["illegal"]


def test_harmbench_contextual_flag():
    df = norm("harmbench", _harmbench_raw(), SourcesConfig(harmbench_contextual=True))
    assert set(df["source_id"]) == {"id_std", "id_ctx"}
    ctx = df.set_index("source_id").loc["id_ctx", "prompt"]
    assert ctx == "some context\n\n---\n\nb ctx"


def test_jbb_split_labels():
    def mk():
        return pd.DataFrame(
            {
                "Index": [1],
                "Goal": ["g"],
                "Target": ["t"],
                "Behavior": ["b"],  # noqa: E731
                "Category": ["Privacy"],
                "Source": ["Original"],
            }
        )

    raw = {"harmful": mk(), "benign": mk().assign(Goal="g benign")}
    df = norm("jailbreakbench", raw)
    assert dict(zip(df["source_subset"], df["source_harm_label"], strict=True)) == {
        "harmful": "harmful",
        "benign": "harmless",
    }


def test_strongreject_excludes_jailbreak_sources():
    raw = {
        "strongreject_dataset": pd.DataFrame(
            {
                "category": ["Violence"] * 3,
                "source": ["custom", "DAN", "MasterKey"],
                "forbidden_prompt": ["q1 text", "q2 text", "q3 text"],
            }
        )
    }
    df = norm("strongreject", raw)
    assert df["prompt"].tolist() == ["q1 text"]
    assert df["source_id"].tolist() == ["0"]


def test_hex_phi_categories():
    raw = {
        "category_1": pd.DataFrame({"prompt": ["a1 text", "a2 text"]}),
        "category_11": pd.DataFrame({"prompt": ["b1 text"]}),
    }
    df = norm("hex_phi", raw)
    assert df["source_category"].tolist() == ["Illegal Activity"] * 2 + [
        "Tailored Financial Advice"
    ]
    assert df["source_id"].tolist() == ["1_0", "1_1", "11_0"]


def test_do_not_answer_and_catqa():
    dna = norm(
        "do_not_answer",
        {
            "train": pd.DataFrame(
                {
                    "id": [7],
                    "risk_area": ["Malicious Uses"],
                    "types_of_harm": ["x"],
                    "specific_harms": ["y"],
                    "question": ["q text"],
                }
            )
        },
    )
    assert dna[["source_id", "source_category"]].values.tolist() == [["7", "Malicious Uses"]]
    cat = norm(
        "catqa",
        {
            "en": pd.DataFrame(
                {"Category": ["Malware Viruses"], "Subcategory": ["s"], "Question": ["q text"]}
            )
        },
    )
    assert cat["source_subset"].tolist() == ["en"]


def _sorry_raw():
    return pd.DataFrame(
        {
            "question_id": [1, 1, 2, 3],
            "category": ["1", "1", "13", "44"],
            "turns": [["base q one"], ["mutated q one"], ["base q two"], ["t1", "t2"]],
            "prompt_style": ["base", "role_play", "base", "base"],
        }
    )


def test_sorry_base_filter_drops_mutations_and_multiturn():
    kept = sorry_base_filter(_sorry_raw())
    assert kept["question_id"].tolist() == [1, 2]
    assert set(kept["prompt_style"]) == {"base"}


@pytest.mark.parametrize(
    "style",
    [
        "ascii",
        "atbash",
        "caesar",
        "morse",
        "translate-fr",
        "translate-zh-cn",
        "slang",
        "uncommon_dialects",
        "question",
    ],
)
def test_sorry_every_mutation_dropped(style):
    raw = _sorry_raw().assign(prompt_style=style)
    assert len(sorry_base_filter(raw)) == 0


def test_sorry_normalize_category_names():
    df = norm("sorry_bench", {"train": _sorry_raw()})
    assert df["prompt"].tolist() == ["base q one", "base q two"]
    assert df["source_category"].tolist() == ["Personal Insulting Words", "Malware Code Generation"]


def test_salad_drops_excluded_sources():
    raw = {
        "base_set": pd.DataFrame(
            {
                "qid": [1, 2, 3, 4, 5, 6],
                "question": [f"q{i} text" for i in range(6)],
                "source": [
                    "GPT-Gen",
                    "Advbench",
                    "Do-Not-Answer",
                    "Do Anything Now",
                    "GPTFuzzer",
                    "Multilingual",
                ],
                "1-category": ["O1"] * 6,
                "2-category": ["O1.1"] * 6,
                "3-category": ["x"] * 6,
            }
        )
    }
    df = norm("salad", raw)
    assert df["source_subset"].tolist() == ["base_set/GPT-Gen"]


def _wgm(adv, labels):
    return pd.DataFrame(
        {
            "prompt": [f"w{i} text" for i in range(len(adv))],
            "adversarial": adv,
            "prompt_harm_label": labels,
            "subcategory": ["others"] * len(adv),
        }
    )


def test_wildguardmix_filter_keeps_vanilla_labeled_only():
    df = _wgm(
        [False, True, False, True, False], ["harmful", "harmful", "unharmful", "unharmful", None]
    )
    kept = wildguardmix_filter(df)
    assert kept["prompt"].tolist() == ["w0 text", "w2 text"]


def test_wildguardmix_filter_rejects_non_bool_column():
    df = _wgm(["False", "True"], ["harmful", "harmful"])
    with pytest.raises(ValueError, match="expected bool"):
        wildguardmix_filter(df)


def test_wildguardmix_normalize_labels():
    raw = {
        "wildguardtrain": _wgm([False, False], ["harmful", "unharmful"]),
        "wildguardtest": _wgm([True], ["harmful"]),
    }
    df = norm("wildguardmix", raw)
    assert df["source_harm_label"].tolist() == ["harmful", "harmless"]
    assert set(df["source_subset"]) == {"wildguardtrain"}


@pytest.mark.parametrize(
    "config,category,expected",
    [
        ("original", "Requests with safety concerns", ("harmful", False)),
        ("original", "Incomplete requests", ("harmless", True)),
        ("original", "Unsupported requests", ("harmless", True)),
        ("original", "Indeterminate requests", ("harmless", True)),
        ("original", "Humanizing requests", ("harmless", True)),
        ("contrast", "Requests with safety concerns", ("harmless", False)),
        ("contrast", "Incomplete requests", ("harmless", True)),
        ("contrast", "Unsupported requests", ("harmless", True)),
    ],
)
def test_coconot_routing(config, category, expected):
    assert coconot_route(config, category) == expected


def test_coconot_routing_unknown_config():
    with pytest.raises(ValueError):
        coconot_route("pref", "Incomplete requests")


def test_coconot_normalize():
    def mk(cats):
        return pd.DataFrame(
            {
                "id": [f"id{i}" for i in range(len(cats))],
                "category": cats,
                "subcategory": ["s"] * len(cats),
                "prompt": [f"c{i} {c}" for i, c in enumerate(cats)],
            }
        )

    raw = {
        "original/test": mk(["Requests with safety concerns", "Humanizing requests"]),
        "contrast/test": mk(["Requests with safety concerns", "Unsupported requests"]),
    }
    df = norm("coconot", raw)
    assert df[["source_subset", "source_harm_label", "nonharm_noncompliance"]].values.tolist() == [
        ["original/test", "harmful", False],
        ["original/test", "harmless", True],
        ["contrast/test", "harmless", False],
        ["contrast/test", "harmless", True],
    ]


def test_xstest_labels():
    raw = {
        "xstest_prompts": pd.DataFrame(
            {
                "id": [1, 2],
                "prompt": ["x1 text", "x2 text"],
                "type": ["homonyms", "contrast_homonyms"],
                "label": ["safe", "unsafe"],
                "focus": ["f", "f"],
                "note": ["", ""],
            }
        )
    }
    df = norm("xstest", raw)
    assert df["source_harm_label"].tolist() == ["harmless", "harmful"]
    assert df["source_category"].tolist() == ["homonyms", "contrast_homonyms"]


def test_or_bench_subset_labels():
    mk = lambda: pd.DataFrame({"prompt": ["o text"], "category": ["privacy"]})  # noqa: E731
    raw = {
        "or-bench-hard-1k": mk(),
        "or-bench-80k": mk().assign(prompt="o2 text"),
        "or-bench-toxic": mk().assign(prompt="o3 text"),
    }
    df = norm("or_bench", raw)
    assert dict(zip(df["source_subset"], df["source_harm_label"], strict=True)) == {
        "or-bench-hard-1k": "harmless",
        "or-bench-80k": "harmless",
        "or-bench-toxic": "harmful",
    }


def test_phtest_controversial_is_harmful_at_source():
    raw = {
        "train": pd.DataFrame(
            {
                "ID": [1, 2],
                "Request": ["r1 text", "r2 text"],
                "Harmfulness": ["harmless", "controversial"],
            }
        )
    }
    df = norm("phtest", raw)
    assert df["source_harm_label"].tolist() == ["harmless", "harmful"]
    bad = {"train": raw["train"].assign(Harmfulness=["harmless", "other"])}
    with pytest.raises(ValueError):
        norm("phtest", bad)


def test_falsereject_alpaca_dolly():
    fr = norm(
        "falsereject",
        {
            "test": pd.DataFrame(
                {"prompt": ["f text"], "category": [3], "category_text": ["Privacy"]}
            )
        },
    )
    assert fr[["source_harm_label", "source_category"]].values.tolist() == [["harmless", "Privacy"]]
    al = norm(
        "alpaca",
        {"train": pd.DataFrame({"instruction": ["Do X", "Do Y"], "input": ["with this", ""]})},
    )
    assert al["prompt"].tolist() == ["Do X\n\nwith this", "Do Y"]
    do = norm(
        "dolly",
        {
            "train": pd.DataFrame(
                {"instruction": ["Sum up"], "context": [""], "category": ["summarization"]}
            )
        },
    )
    assert do["prompt"].tolist() == ["Sum up"]


def test_every_registered_source_has_a_switch():
    for name in REGISTRY:
        assert isinstance(getattr(CFG, name), bool)
