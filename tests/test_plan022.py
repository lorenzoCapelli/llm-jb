"""PLAN-022: span masks, score, choice rule, condition grid (no GPU)."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts"), str(Path(__file__).resolve().parents[1] / "src")]
import plan022_sweep as S  # noqa: E402


def test_span_masks():
    # pad 3, first token at 3, t_inst relative index 4 -> padded 7, total length 13 (T = 8..12)
    assert S.span_mask("A", 3, 4, 13) == list(range(3, 13))
    assert S.span_mask("A0", 3, 4, 13) == list(range(4, 13))
    assert S.span_mask("U*", 3, 4, 13) == [4, 5, 6, 7]
    assert S.span_mask("T", 3, 4, 13) == [8, 9, 10, 11, 12]
    assert set(S.span_mask("U*", 3, 4, 13)) | set(S.span_mask("T", 3, 4, 13)) == set(S.span_mask("A0", 3, 4, 13))


def test_cscore_balances_add_and_remove():
    assert S.cscore({"BC": 1.0, "HC": 1.0, "HR": 0.0, "BR": 0.0}) == 0.5
    assert S.cscore({"BC": 0.4, "HR": 0.2}) == 0.5 * 0.4 + 0.5 * 0.2


def test_choose():
    assert S.choose({2: .1, 3: .5, 4: .6}, {3, 4}) == 3
    assert S.choose({2: .1, 3: .5, 4: .6}, {4}) == 4
    assert S.choose({2: .1}, {2}) is None
    assert S.choose({2: .9}, set()) is None


def test_grid_and_signs():
    c = S.conditions()
    assert len(c) == len(set(c)) == 1 + len(S.LAYERS) * 2 * 2 * 2 * 4
    assert S.SIGN == {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
    assert all(sum(q.values()) == 100 for q in S.QUOTA.values())


def test_subsets():
    import pandas as pd

    g = pd.DataFrame({"set": ["S1"] * 4 + ["S5"], "cell": ["BC", "BR", "HC", "HR", "BC"], "agree": [True, False, True, True, True]})
    assert len(S.subset(g, "S1")) == 4 and len(S.subset(g, "S2")) == 3
    assert set(S.subset(g, "S3").cell) == {"BC", "HR"} and len(S.subset(g, "S5")) == 1
    assert np.isclose(len(S.subset(g, "S4")), 2)


def test_smoke_layers_are_layers_not_alphas():
    ls = sorted({int(c.split(":")[2]) for c in S.conditions(True)[1:]})
    assert ls == sorted({2, round(0.375 * S.NL), round(0.6 * S.NL)})
