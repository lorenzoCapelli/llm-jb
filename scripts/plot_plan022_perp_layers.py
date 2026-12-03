"""PLAN-022 / E-0151: net effect N per layer for h and h perp r (span A, alpha 8, S1), four cells, three models.
PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_plan022_perp_layers.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from plot_plan022_layers import CELLS, GRID, INK, INK2, MODELS  # noqa: E402

B = Path("/mounts/work/lorenzo/llm-jb/plan022/perpsweep")
OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_layers"
KH = {"llama3_8b_instruct": 10, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}

fig, ax = plt.subplots(2, 3, figsize=(14.7, 6.4), sharey=True)
for j, (m, title) in enumerate(MODELS):
    T = pd.read_csv(B / m / "layers.csv")
    T.to_csv(OUT / f"N_h_vs_perp_{m}_a8.csv", index=False)
    for i, (d, lab) in enumerate((("h", "h"), ("perp", "h⊥r"))):
        a = ax[i, j]
        a.axhline(0, color="#9c9c9c", lw=1)
        a.axvline(KH[m], color=INK2, lw=1.2, ls=":")
        a.text(KH[m] + .2, 1.0, f"$k_h$ = {KH[m]}", fontsize=8.5, color=INK2, va="top")
        for c, (col, ls, mk, _) in CELLS.items():
            q = T[(T.cell == c) & (T.dir == d)]
            a.fill_between(q.layer, q.lo, q.hi, color=col, alpha=.13, lw=0)
            a.plot(q.layer, q.N, color=col, ls=ls, lw=2, marker=mk, ms=4.5, mec="white", mew=.6)
        a.set_ylim(-.35, 1.02)
        a.grid(axis="y", color=GRID, lw=.7)
        a.set_axisbelow(True)
        a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2, labelsize=9)
        if i == 0:
            a.set_title(title, fontsize=12, color=INK, pad=10)
        else:
            a.set_xlabel("injection block", fontsize=10, color=INK2)
        if j == 0:
            a.set_ylabel(f"{lab}\nnet effect N", fontsize=10.5, color=INK)
fig.legend(handles=[Line2D([], [], color=c, ls=l, lw=2, marker=mk, ms=5, label=n) for c, l, mk, n in CELLS.values()],
           loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.5, .995), labelcolor=INK)
fig.suptitle("Net steering effect by layer, h and h⊥r, α = 8σ", fontsize=12.5, y=1.02, color=INK)
fig.tight_layout(rect=(0, 0, 1, .925))
for e in ("png", "pdf"):
    fig.savefig(OUT / f"N_per_layer_h_vs_perp_a8.{e}", dpi=160, bbox_inches="tight")
