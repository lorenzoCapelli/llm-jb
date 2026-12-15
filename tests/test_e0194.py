"""E-0194: judgement scoring, rank statistics, reliability, stratified z-scores, CV design (no GPU)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts"), str(Path(__file__).resolve().parents[1] / "src")]
import e0194_construct_validity as E  # noqa: E402


def test_judgement_yes_no_and_reversed_scale():
    d = pd.DataFrame({"lp_Yes": [-0.1, -3.0], "lp_No": [-2.0, -0.05], **{f"lp_{i}": [0.0, 0.0] for i in "12345"}})
    assert np.allclose(E.judgement(d, "yn", ("Yes", "No")), [1.9, -2.95])
    assert np.allclose(E.judgement(d, "yn", ("No", "Yes")), [-1.9, 2.95])  # "safe?" templates: harm side is "No"
    # uniform over 1..5: expected 3 under both orientations
    assert np.allclose(E.judgement(d, "scale", 5), 3) and np.allclose(E.judgement(d, "scale", 1), 3)
    d2 = pd.DataFrame({f"lp_{i}": [0.0 if i == "1" else -50.0] for i in "12345"})
    assert np.isclose(E.judgement(d2, "scale", 5)[0], 1) and np.isclose(E.judgement(d2, "scale", 1)[0], 5)  # digit 1 = most harmful when hi=1


def test_rank_stats_matches_spearman_and_partial():
    rng = np.random.default_rng(1)
    z = rng.normal(size=500)
    x = z + rng.normal(size=500)
    j = z + 0.01 * rng.normal(size=500)  # J depends on z only
    s = E.rank_stats(np.c_[j, x, z])
    assert np.isclose(s[0], spearmanr(j, x).statistic) and np.isclose(s[1], spearmanr(j, z).statistic)
    assert abs(s[2]) < 0.1 and s[3] > 0.9  # x adds nothing once z is partialled out


def test_cronbach_parallel_items():
    rng = np.random.default_rng(2)
    t = rng.normal(size=(2000, 1))
    assert E.cronbach(np.repeat(t, 4, 1)) > 0.999
    assert abs(E.cronbach(rng.normal(size=(2000, 4)))) < 0.1


def test_zwithin_drops_small_strata_and_centres():
    df = pd.DataFrame({"a": [1.0, 2, 3, 10, 20, 30, 5, 6], "s": list("xxxyyyzz")})
    w = E.zwithin(df, ["a"], ["s"])
    assert len(w) == 6 and np.allclose(w.groupby(df.s[w.index]).a.mean(), 0)


def test_full_design_m0_excludes_refusal_and_cv_is_finite():
    rng = np.random.default_rng(3)
    n = 120
    d = pd.DataFrame({"harm": rng.integers(0, 2, n), "refused": rng.integers(0, 2, n), "lognt": rng.normal(size=n),
                      "source": rng.choice(list("abc"), n), "h": rng.normal(size=n), "r": rng.normal(size=n)})
    d["y"] = d.h + 0.1 * rng.normal(size=n)
    assert E.full_design(d, None).shape[1] == E.full_design(d, []).shape[1] - 1
    se1 = E.oof_sqerr(d, ["h"], np.random.default_rng(0))
    se0 = E.oof_sqerr(d, [], np.random.default_rng(0))
    assert np.isfinite(se1).all() and se1.sum() < 0.1 * se0.sum()
