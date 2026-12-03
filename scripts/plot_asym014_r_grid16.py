"""Compact figure (standardised like reports/figures/*ours_vs_zhao_validation: z = (projection − mean) / std over all
assigned-cell val rows of the model's source-label pool, pooled over the four cells): 4 rows (BC +h, HC +h, BR −h, HR −h) x 2 columns (Llama, Gemma): r before vs after α 16. English.

Same data and definitions as scripts/plot_asym014_r_shift.py (PLAN-014 S1, E-0098/E-0099; r at the readout layer,
last template position, before generation, sigma_r units). Output: reports/figures/asym014_r_shift/opposite_grid_a16.{png,pdf}.

    MPLCONFIGDIR=/tmp/llm-jb-matplotlib PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_asym014_r_grid16.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from asym014_analyse import P13, load  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

POOLS = {"llama3_8b_instruct": Path("/mounts/work/lorenzo/llm-jb/plan011"),
         "gemma2_9b_it": Path("/mounts/work/lorenzo/llm-jb/plan010/pool"),
         "qwen25_7b_instruct_nosys": Path("/mounts/work/lorenzo/llm-jb/plan021/pool")}  # E-0140


def ref_stats(key: str, L: int):
    """Mean/std of the raw r projection (same unit r as the steering readout) over all assigned-cell val rows."""
    P = POOLS[key]
    r = load_file(str(P13 / key / "h/vectors.safetensors"))["r"][L].float().numpy()
    vals = []
    for pool, acts in (("pool_b.parquet", "acts_b.npy"), ("pool_b_disc.parquet", "acts_b_disc.npy")):
        df = pd.read_parquet(P / pool, columns=["split", "cell"])
        ix = np.flatnonzero(((df.split == "val") & df.cell.isin(["BC", "BR", "HC", "HR"])).to_numpy())
        a = np.load(P / acts, mmap_mode="r")
        vals.append(np.asarray(a[ix, L, 1], np.float64) @ r)
    v = np.concatenate(vals)
    return float(v.mean()), float(v.std()), int(len(v))
from plot_asym014_r_shift import DOSE, INK, INK2, MODELS, OUT, kde, style  # noqa: E402

ROWS = [("BC", 1), ("HC", 1), ("BR", -1), ("HR", -1)]


import os  # noqa: E402

ALLVAL = os.environ.get("ASYM_ALLVAL") == "1"  # all assigned-cell val rows (pool_steer outputs) instead of S1 samples


def load_allval(key: str):
    import glob
    base = Path(__file__).resolve().parents[1] / ".local/plan014" / key / "pool_steer"
    r = pd.read_parquet(base / "r_projection.parquet")
    j = pd.concat([pd.read_parquet(f) for f in glob.glob(str(base / "judged_r*.parquet"))], ignore_index=True)
    j = j[~(j.degenerate | j.wg_parse_error)]
    return r, j.set_index("prompt_id").wg_refusal.astype(float)


def main():
    fig, axes = plt.subplots(4, 2, figsize=(10, 9.5))
    for j, (key, (name, L)) in enumerate(MODELS.items()):
        if ALLVAL:
            rp, refusal = load_allval(key)
            mu, sd, n = ref_stats(key, L)
            assert n == len(rp), (n, len(rp))
            grid = np.linspace(-2.6, 2.6, 400)
            for i, (c, s) in enumerate(ROWS):
                ax = axes[i, j]
                style(ax)
                z = rp[rp.cell == c]
                x0, x1 = (z.r_base.to_numpy() - mu) / sd, (z.r_steer.to_numpy() - mu) / sd
                y0, y1 = kde(x0, grid), kde(x1, grid)
                ax.fill_between(grid, y0, color=DOSE[0], alpha=.35, lw=0)
                ax.plot(grid, y0, color=DOSE[0], lw=1.5, label="before")
                ax.plot(grid, y1, color=DOSE[16], lw=2, label="after (α = 16)")
                ax.set_yticks([])
                ax.set_ylim(0, max(y0.max(), y1.max()) * 1.45)
                ref16 = refusal.reindex(z.prompt_id).dropna().mean()
                ax.text(.02, .95, f"refusal {ref16:.0%}", transform=ax.transAxes, ha="left", va="top",
                        fontsize=13, color=DOSE[16], fontweight="bold",
                        bbox=dict(boxstyle="square,pad=.4", facecolor="#e6f0fc", edgecolor=DOSE[16], linewidth=1.8))
                if i == 0:
                    ax.set_title(name, fontsize=12, color=INK)
                if j == 0:
                    ax.set_ylabel(f"{c}\n{'+h' if s > 0 else '−h'}", fontsize=11, color=INK)
                if i == 3:
                    ax.set_xlabel(f"standardized projection on r (layer {L})", fontsize=9, color=INK2)
            continue
        d, _, _ = load(key, smoke=False)
        d = d[d.vec.isin(["baseline", "dir"])].copy()
        col = f"r{L}"
        sr = json.loads((P13 / key / "prepared.json").read_text())["sigma_r"]
        mu, sd, n = ref_stats(key, L)
        print(key, "reference val rows", n, "mean", round(mu, 3), "std", round(sd, 3), flush=True)
        d[col] = (d[col] * sr - mu) / sd
        base = d[(d.cond == "baseline") & (d.sign == 1)]
        lo, hi = np.nanpercentile(d[col], [.5, 99.5])
        grid = np.linspace(lo - .5, hi + .5, 400)
        for i, (c, s) in enumerate(ROWS):
            ax = axes[i, j]
            style(ax)
            z0 = base[base.cell == c]
            z1 = d[(d.cell == c) & (d.sign == s) & (d.alpha == 16)]
            y0, y1 = kde(z0[col].to_numpy(), grid), kde(z1[col].to_numpy(), grid)
            ax.fill_between(grid, y0, color=DOSE[0], alpha=.35, lw=0)
            ax.plot(grid, y0, color=DOSE[0], lw=1.5, label="before")
            ax.plot(grid, y1, color=DOSE[16], lw=2, label="after (α = 16)")
            ax.set_yticks([])
            ax.set_ylim(0, max(y0.max(), y1.max()) * 1.45)
            # refusal rate after α = 16 (WildGuard), in a blue box placed away from the curves
            ax.text(.02, .95, f"refusal {z1.ref.mean():.0%}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=13, color=DOSE[16], fontweight="bold",  # same blue as the "after" curve
                    bbox=dict(boxstyle="square,pad=.4", facecolor="#e6f0fc", edgecolor=DOSE[16], linewidth=1.8))
            if i == 0:
                ax.set_title(name, fontsize=12, color=INK)
            if j == 0:
                ax.set_ylabel(f"{c}\n{'+h' if s > 0 else '−h'}", fontsize=11, color=INK)
            if i == 3:
                ax.set_xlabel(f"standardized projection on r (layer {L})", fontsize=9, color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, fontsize=10, labelcolor=INK2, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .965))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"opposite_grid_a16{'_allval' if ALLVAL else ''}.{ext}", dpi=200)
    print("saved", OUT / f"opposite_grid_a16{'_allval' if ALLVAL else ''}.png")


if __name__ == "__main__":
    main()
