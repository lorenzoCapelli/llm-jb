"""PLAN-022 / E-0148: r projection before / after h steering (span A, alpha 8, chosen layers), cells x models.
Standardised with mean and SD of the 400 S1 baseline values of the model (four cells pooled). Boxes: WildGuard refusal rate
of the same prompts in the sweep (h; mean of the three randoms). PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_plan022_rshift.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

B = Path("/mounts/work/lorenzo/llm-jb/plan022")
OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_rshift"
MODELS = [("llama3_8b_instruct", "Llama-3-8B"), ("gemma2_9b_it", "Gemma-2-9B"), ("qwen25_7b_instruct_nosys", "Qwen2.5-7B")]
ROWS = [("BC", "+"), ("HC", "+"), ("HR", "−"), ("BR", "−")]
H, R, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def gaussian_kde(v):
    """Gaussian KDE, Scott bandwidth (as scipy's default)."""
    v = np.asarray(v, float)
    bw = v.std(ddof=1) * len(v) ** (-1 / 5)
    return lambda x: np.exp(-0.5 * ((x[:, None] - v) / bw) ** 2).mean(1) / (bw * np.sqrt(2 * np.pi))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(4, 3, figsize=(13, 9.6), squeeze=False)
    for j, (m, title) in enumerate(MODELS):
        d = pd.read_parquet(B / f"rshift/{m}.parquet")
        meta = json.loads((B / f"rshift/{m}.json").read_text())
        base = d[d.cond == "baseline"]
        mu, sd = base.r.mean(), base.r.std()
        d["z"] = (d.r - mu) / sd
        g = pd.concat([pd.read_parquet(f, columns=["prompt_id", "cell", "set", "cond", "wg_refusal"]) for f in sorted((B / f"sweep/{m}/full").glob("judged_r*.parquet"))])
        g = g[g.set == "S1"]
        lo, hi = np.percentile(d.z, [.2, 99.8])
        x = np.linspace(lo - .5, hi + .5, 400)
        for i, (c, s) in enumerate(ROWS):
            a = ax[i, j]
            q = d[d.cell == c]
            b, h, rn = q[q.cond == "baseline"].z, q[q.cond == "dir"].z, q[q.cond.str.startswith("rnd")].z
            a.fill_between(x, gaussian_kde(b)(x), color="#9c9c9c", alpha=.35, lw=0)
            a.plot(x, gaussian_kde(b)(x), color="#9c9c9c", lw=1.6)
            a.plot(x, gaussian_kde(rn)(x), color=R, lw=2)
            a.plot(x, gaussian_kde(h)(x), color=H, lw=2)
            w = g[g.cell == c]
            rh = w[w.cond == f"h:A:{meta['k_h']}:8:dir"].wg_refusal.mean()
            rr = np.mean([w[w.cond == f"h:A:{meta['k_h']}:8:rnd{n}"].wg_refusal.mean() for n in (1, 2, 3)])
            a.legend(handles=[Line2D([], [], color=H, lw=2.5, label=f"{rh:.0%}"), Line2D([], [], color=R, lw=2.5, label=f"{rr:.0%}")],
                     title="refusal", loc="upper left", fontsize=8.5, title_fontsize=8.5, frameon=False, handlelength=1.2,
                     labelcolor=INK2, ncol=2, columnspacing=1.0, borderaxespad=.1)  # fmt: skip
            a.set_yticks([])
            a.set_ylim(0, a.get_ylim()[1] * 1.35)
            for sp in ("top", "right", "left"):
                a.spines[sp].set_visible(False)
            a.grid(axis="x", color=GRID, lw=.7)
            a.set_axisbelow(True)
            a.tick_params(colors=INK2, labelsize=8.5)
            if i == 0:
                a.set_title(title, fontsize=12, color=INK)
            if j == 0:
                a.set_ylabel(f"{c} {s}", fontsize=12, color=INK)
            if i == 3:
                a.set_xlabel(f"standardized projection on r (block {meta['readout']}; h at {meta['k_h']})", fontsize=9, color=INK2)
    fig.legend(handles=[Line2D([], [], color="#9c9c9c", lw=2, label="before"), Line2D([], [], color=H, lw=2, label="h"),
                        Line2D([], [], color=R, lw=2, label="random")], loc="upper center", ncol=3, frameon=False, fontsize=10.5, labelcolor=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, .965))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"r_shift_h_a8.{e}", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
