"""PLAN-022 / E-0162 figure: net propagation N(l, m) for h perp r -> r (A) and r -> h perp r (B), three models.

Heatmaps l (injection block) x m (readout block), net of the max of 3 norm-matched randoms and of the direct component,
in baseline SD of the read direction; pairs whose 95% CI includes 0 are hatched out (drawn faded). One colour scale for
all panels. Inputs: /mounts/work/lorenzo/llm-jb/plan022/propgrid/<model>/full/grid.csv.

    <llm-jb env>/bin/python scripts/plot_plan022_propgrid.py [--alpha 8] [--pos last]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/mounts/work/lorenzo/llm-jb/plan022/propgrid")
OUT = ROOT / "reports/figures/plan022_propgrid"
MODELS = [("llama3_8b_instruct", "Llama-3-8B"), ("gemma2_9b_it", "Gemma-2-9B"), ("qwen25_7b_instruct_nosys", "Qwen2.5-7B")]
PANELS = [("h", "r", "A: push h⊥r(l), read r(m)"), ("r", "hp", "B: push r(l), read h⊥r(m)")]
INK, INK2 = "#191919", "#666666"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--pos", default="last")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g = {m: pd.read_csv(SRC / m / "full/grid.csv") for m, _ in MODELS}
    sel = {m: d[(d.alpha == a.alpha) & (d.pos == a.pos) & d.admitted_m] for m, d in g.items()}
    lim = max(float(np.nanpercentile(np.abs(d.N), 99)) for d in sel.values())
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.2), constrained_layout=True)
    rows = []
    for j, (m, name) in enumerate(MODELS):
        for i, (src, rd, title) in enumerate(PANELS):
            d = sel[m][(sel[m].src == src) & (sel[m].read == rd)]
            rows.append(d.assign(model=m))
            ls, ms = sorted(d.l.unique()), sorted(d.m.unique())
            Z = np.full((len(ls), len(ms)), np.nan)
            sig = np.zeros_like(Z, dtype=bool)
            for r in d.itertuples():
                Z[ls.index(r.l), ms.index(r.m)] = r.N
                sig[ls.index(r.l), ms.index(r.m)] = r.lo > 0 or r.hi < 0
            x = ax[i, j]
            x.set_facecolor("#f0f0f0")
            ext = (ms[0] - .5, ms[-1] + .5, ls[-1] + .5, ls[0] - .5)
            x.imshow(np.where(sig, np.nan, Z), cmap="RdBu_r", norm=norm, extent=ext, aspect="auto", alpha=.25, interpolation="nearest")
            im = x.imshow(np.where(sig, Z, np.nan), cmap="RdBu_r", norm=norm, extent=ext, aspect="auto", interpolation="nearest")
            x.set_title(f"{name} · {title}", fontsize=11.5, color=INK)
            x.set_xlabel("readout block m", color=INK2)
            x.set_ylabel("injection block l", color=INK2)
            x.tick_params(colors=INK2, labelsize=9)
            x.xaxis.set_major_locator(MaxNLocator(integer=True))
            x.yaxis.set_major_locator(MaxNLocator(integer=True))
            for s in x.spines.values():
                s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=.6, pad=.01)
    cb.set_label("net shift N (baseline SD), faded = 95% CI includes 0", color=INK2)
    fig.suptitle(f"E-0162 · propagation h⊥r ↔ r · α {a.alpha:g} · readout at {a.pos} token · net of randoms and direct push",
                 fontsize=13, color=INK)  # fmt: skip
    tag = f"a{a.alpha:g}_{a.pos}"
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"propgrid_{tag}.{e}", dpi=160)
    pd.concat(rows).to_csv(OUT / f"propgrid_{tag}.csv", index=False)
    print(OUT / f"propgrid_{tag}.png")


if __name__ == "__main__":
    main()
