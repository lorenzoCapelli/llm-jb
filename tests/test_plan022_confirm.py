"""PLAN-022 phase 4: clamp geometry and condition grids (no GPU)."""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts"), str(Path(__file__).resolve().parents[1] / "src")]
import plan022_confirm as C  # noqa: E402


def test_clamp():
    torch.manual_seed(0)
    x, ref = torch.randn(2, 9, 16), torch.randn(2, 9, 16)
    r, z = C.rand_unit(1, 16), C.rand_unit(2, 16)
    att = torch.ones(2, 9)
    att[0, :2] = 0
    f = lambda how: C.clamp(x, how, r, z, ref[:, -3:], ref @ r, 3, att)  # noqa: E731
    y = f("rT")
    assert torch.allclose(y[:, -3:] @ r, ref[:, -3:] @ r, atol=1e-5) and torch.equal(y[:, :-3], x[:, :-3])
    d = y - x
    assert torch.allclose(d, (d @ r)[..., None] * r, atol=1e-5)
    a = f("rA")
    assert torch.allclose((a @ r)[att.bool()], (ref @ r)[att.bool()], atol=1e-5) and torch.equal(a[0, :2], x[0, :2])
    assert torch.allclose(f("rnd0")[:, -3:] @ z, ref[:, -3:] @ z, atol=1e-5)
    assert torch.allclose((f("mrnd0") - x).norm(dim=-1), (y - x).norm(dim=-1), atol=1e-4)
    assert torch.equal(f("full")[:, -3:], ref[:, -3:])


def test_grid():
    for k in ("confirm", "clamp"):
        c = C.conditions(k)
        assert len(c) == len(set(c))
    assert len(C.conditions("confirm")) == 1 + 18 * len(C.BLOCKS) and len(C.conditions("clamp")) == 1 + 21 * len(C.BLOCKS)
