"""Paper §5.2 figure: net behavioural steering effect N by injection block, Llama-3-8B-Instruct, r and h perp r.

N = refusal change toward the opposite behaviour minus the best of 3 norm-matched random directions (development set S1,
100 prompts per cell, alpha 8, span A, 64 new tokens); bands = 95% paired prompt bootstrap.
Sources: r from E-0145 (reports/figures/plan022_layers/N_per_layer_llama3_8b_instruct_a8.csv, u == r, span A);
h perp r from E-0151 (plan022/perpsweep/llama3_8b_instruct/layers.csv, dir == perp; h minus its same-block r component).
Dotted line: block 11, the injection block used in Table 1 and Fig. 3 (first block admitted by E-0162, see E-0168).

    <llm-jb env>/bin/python scripts/plot_paper_layer_sweep.py
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from plot_paper_e0177 import CELLS, FIGURES, H_PERP, export, style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R_CSV = ROOT / "reports/figures/plan022_layers/N_per_layer_llama3_8b_instruct_a8.csv"
P_CSV = Path("/mounts/work/lorenzo/llm-jb/plan022/perpsweep/llama3_8b_instruct/layers.csv")
BLOCK = 11
STEM = "plan022-llama-layer-sweep"


def load():
    r = pd.read_csv(R_CSV)
    r = r[(r.u == "r") & (r.span == "A") & (r.alpha == 8)].rename(columns={"k": "layer"})
    p = pd.read_csv(P_CSV)
    p = p[p.dir == "perp"]
    return {"r": r[["cell", "layer", "N", "lo", "hi"]], "perp": p[["cell", "layer", "N", "lo", "hi"]]}


def main():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "text.color": "#172638",
                         "axes.labelcolor": "#172638", "xtick.labelcolor": "#172638", "ytick.labelcolor": "#172638",
                         "pdf.fonttype": 42})  # fmt: skip
    data = load()
    fig, axes = plt.subplots(2, 1, figsize=(3.1, 3.3), sharex=True, sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, (("r", r"Steer $r$"), ("perp", f"Steer {H_PERP}"))):
        d = data[key]
        ax.axhline(0, color="#9BA3AC", linewidth=0.8)
        ax.axvline(BLOCK, color="#626970", linestyle=":", linewidth=1)
        for cell, (color, ls) in CELLS.items():
            x = d[d.cell == cell].sort_values("layer")
            ax.fill_between(x.layer, x.lo, x.hi, color=color, alpha=0.12, linewidth=0)
            ax.plot(x.layer, x.N, color=color, linestyle=ls, linewidth=1.4)
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("Net effect $N$")
        ax.set_ylim(-0.25, 1.0)
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
        ax.xaxis.set_major_locator(MultipleLocator(5))
        style(ax)
    axes[1].set_xlabel("Injection block")
    handles = [Line2D([], [], color=c, linestyle=ls, linewidth=1.4, label=cell) for cell, (c, ls) in CELLS.items()]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False, handlelength=2.2)
    export(fig, STEM)
    for key, d in data.items():
        d.assign(direction=key).to_csv(FIGURES / f"{STEM}-{key}.csv", index=False)


if __name__ == "__main__":
    main()
