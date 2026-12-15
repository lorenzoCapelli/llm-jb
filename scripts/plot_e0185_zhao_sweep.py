"""E-0185 figure: net steering effect N by injection block, Llama, Zhao directions (left) vs paper directions (right).

Left: E-0185 (r_Z and h_Z perp r_Z, S1 subsample 50 per cell). Right: paper Fig. plan022-llama-layer-sweep (r_FE: E-0145,
h perp r: E-0151; full S1, 100 per cell). Same alpha 8, span A, 3 norm-matched randoms, 64 tokens, WildGuard; bands = 95%
paired prompt bootstrap. Output in the E-0185 experiment folder.

    <llm-jb env>/bin/python scripts/plot_e0185_zhao_sweep.py
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from plot_paper_e0177 import CELLS, style  # noqa: E402
from plot_paper_layer_sweep import BLOCK, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / "experiments").glob("E-0185-*"))
Z_CSV = Path("/mounts/work/lorenzo/llm-jb/e0185/llama3_8b_instruct/full/layers.csv")


def main():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "text.color": "#172638",
                         "axes.labelcolor": "#172638", "xtick.labelcolor": "#172638", "ytick.labelcolor": "#172638",
                         "pdf.fonttype": 42})  # fmt: skip
    z = pd.read_csv(Z_CSV)
    ours = load()
    panels = [
        (z[z.dir == "r"], r"Zhao: steer $r_Z$"), (ours["r"], r"Paper: steer $r$"),
        (z[z.dir == "perp"], r"Zhao: steer $h_Z \perp r_Z$"), (ours["perp"], r"Paper: steer $h_\perp$"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, (d, title) in zip(axes.flat, panels):
        ax.axhline(0, color="#9BA3AC", linewidth=0.8)
        ax.axvline(BLOCK, color="#626970", linestyle=":", linewidth=1)
        for cell, (color, ls) in CELLS.items():
            x = d[d.cell == cell].sort_values("layer")
            ax.fill_between(x.layer, x.lo, x.hi, color=color, alpha=0.12, linewidth=0)
            ax.plot(x.layer, x.N, color=color, linestyle=ls, linewidth=1.4)
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylim(-0.4, 1.0)
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
        ax.xaxis.set_major_locator(MultipleLocator(5))
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Net effect $N$")
    for ax in axes[1]:
        ax.set_xlabel("Injection block")
    handles = [Line2D([], [], color=c, linestyle=ls, linewidth=1.4, label=cell) for cell, (c, ls) in CELLS.items()]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False, handlelength=2.2)
    fig.text(0.0, -0.04, "Llama-3-8B-Instruct, alpha 8, span A. Left: E-0185, 50 prompts per cell. "
             "Right: E-0145 / E-0151, 100 prompts per cell (same S1 pool).", fontsize=6.5, color="#626970")
    for ext in ("pdf", "png"):
        fig.savefig(EXP / f"zhao_layer_sweep.{ext}", dpi=300, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
    print(EXP / "zhao_layer_sweep.png")


if __name__ == "__main__":
    main()
