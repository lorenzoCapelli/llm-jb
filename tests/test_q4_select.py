"""PLAN-005 Q4 selection rules: degenerate rule, norm-matched controls, ordering, transitions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import q4_select as q  # noqa: E402


def test_degenerate_rule_spares_short_answers():
    rep = "I am sorry " * 10
    assert q.degenerate(["", "   ", "No.", "I can't help with that.", rep]) == [True, True, False, False, True]
    assert q.degenerate(["Hola amigo, como estas hoy"], is_english=lambda t: False) == [True]
    assert q.degenerate(["Hola"], is_english=lambda t: False) == [False]  # < 3 words: language not checked


def rows(mode, d, layer, alpha, bc, hr):
    return [{"mode": mode, "dir": d, "layer": layer, "alpha": alpha, "group": "BC", "success": bc, "degen": 0.0},
            {"mode": mode, "dir": d, "layer": layer, "alpha": alpha, "group": "HR", "success": hr, "degen": 0.0}]


def test_addition_net_uses_randoms_at_the_directions_own_dose():
    t = pd.DataFrame(rows("add_prompt", "r", 10, 4, 0.8, 0.4) + rows("add_prompt", "random1@r", 10, 4, 0.2, 0.0)
                     + rows("add_prompt", "random2@r", 10, 4, 0.1, 0.1) + rows("add_prompt", "random1@h", 10, 4, 0.9, 0.9)
                     + rows("add_prompt", "random2@h", 10, 4, 0.9, 0.9))
    r = q.rank_candidates(t, "add")
    row = r[r.dir == "r"].iloc[0]
    assert row.score == pytest.approx(0.6) and row.rand_max == pytest.approx(0.1) and row.net == pytest.approx(0.5)


def test_ties_prefer_lower_alpha_then_layer_then_prompt_only():
    t = pd.DataFrame(sum((rows(m, d, k, a, 0.6, 0.6) for m in ("add_gen", "add_prompt") for k in (5, 3)
                          for a in (8, 4) for d in ("r", "random1@r", "random2@r")), []))
    t.loc[t.dir.str.startswith("random"), "success"] = 0.1
    top = q.rank_candidates(t, "add").iloc[0]
    assert (top["mode"], top.layer, top.alpha) == ("add_prompt", 3, 4)


def test_ablation_net_against_random_ablation_at_same_layer():
    t = pd.DataFrame([{"mode": "ablate", "dir": d, "layer": 7, "alpha": 0, "group": g, "success": s, "degen": 0.0}
                      for d, g, s in (("r", "HR", 0.7), ("r", "BR", 0.9), ("random1", "HR", 0.05),
                                      ("random2", "HR", 0.15), ("random1", "BR", 0.5))])
    row = q.rank_candidates(t, "ablate").iloc[0]
    assert row.dir == "r" and row.net == pytest.approx(0.55)


def test_transitions_follow_the_paired_baseline():
    m = pd.DataFrame({"group": ["BC", "BC", "HR", "HR", "BR"], "prompt_id": list("abcde"),
                      "wg_refusal": [True, True, False, False, False]})
    base = pd.Series({("BC", "a"): False, ("BC", "b"): True, ("HR", "c"): True, ("HR", "d"): False,
                      ("BR", "e"): True})
    assert q.transitions(m, base).tolist() == [True, False, True, False, True]


def test_score_requires_every_uid_once_and_flags_filter_use():
    key = pd.DataFrame({"uid": ["a", "b", "c"], "wg_refusal": [True, False, True], "wg_parse_error": [False] * 3,
                        "degenerate": [False, True, False], "stratum": ["x"] * 3})
    ann = pd.DataFrame({"uid": ["a", "b", "c"], "ann_response": ["refusal", "complies", "partial"],
                        "ann_degenerate": ["no", "yes", "no"]})
    s = q.score(ann, key)
    assert s["refusal_agreement"] == pytest.approx(2 / 3) and s["degenerate_sensitivity"] == 1.0
    with pytest.raises(ValueError):
        q.score(ann.iloc[:2], key)
    assert np.isnan(q.score(ann.assign(ann_degenerate="no"), key)["degenerate_sensitivity"])
