"""Random-direction control for opposite_grid_a16: same grid (BC +, HC +, BR −, HR − x Llama, Gemma), same prompts,
same standardisation of r, but the "after" curves are the three norm-matched random directions of PLAN-014 S1
(rnd1-3, same sign/α/span/injection as h) instead of h, pooled into one density; h at α 16 overlaid for reference.
In-panel legend: refusal rate at α 16 for h (blue) and for the pooled randoms (orange; mean over the three runs).

Data: E-0098 / E-0099 rows (scripts/asym014_analyse.load), r at the readout layer, last template position, prefill.
Output: reports/figures/asym014_r_shift/opposite_grid_a16_random.{png,pdf}. CPU only.
ASYM_ALLVAL=1 ASYM_ZHAO=1: also the Zhao-recipe h (pool_steer_zhao, E-0121; norm-matched, same sign/α/U*/block) as a third
"after" curve; output opposite_grid_a16_allval_random_zhao.{png,pdf}.
ASYM_ALLVAL=1 ASYM_ZHAO=L: same, Zhao h injected at Zhao's own layer (pool_steer_zhaoL, E-0123: Llama 9, Gemma 17);
output opposite_grid_a16_allval_random_zhaoL.{png,pdf}.
ASYM_ALLVAL=1 ASYM_ZHAO=P: green = component of the Zhao h orthogonal to our h (pool_steer_zhaoPerp, E-0124);
output opposite_grid_a16_allval_random_zhaoPerp.{png,pdf}.
ASYM_ALLVAL=1 ASYM_QWEN=1: third column Qwen2.5-7B-Instruct (E-0140: .local/plan014/qwen25_7b_instruct_nosys/pool_steer*,
block K 13, readout 17); output opposite_grid_a16_allval_random_qwen.{png,pdf}.
ASYM_ALLVAL=1: reference = opposite_grid_a16_allval (all assigned-cell val rows; h from .local/plan014/<model>/pool_steer,
randoms from pool_steer_rnd{1,2,3}, E-0118). Output: opposite_grid_a16_allval_random.{png,pdf}.

    MPLCONFIGDIR=/tmp/llm-jb-matplotlib PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_asym014_r_grid16_random.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from asym014_analyse import P13, load  # noqa: E402
from plot_asym014_r_grid16 import ROWS, ref_stats  # noqa: E402
from plot_asym014_r_shift import DOSE, INK, INK2, MODELS, OUT, kde, style  # noqa: E402

GRID_EDGE = "#b9b7b0"
RND = "#c2620a"  # orange: random directions (h stays blue, dashed)
RNDS = ["rnd1", "rnd2", "rnd3"]
ALLVAL = os.environ.get("ASYM_ALLVAL") == "1"
ZHAO = os.environ.get("ASYM_ZHAO") in ("1", "L", "P")
ZVEC = {"L": "zhaoL", "P": "zhaoPerp"}.get(os.environ.get("ASYM_ZHAO"), "zhao")
ZLAB = {"zhao": "h (Zhao)", "zhaoL": "h (Zhao, own layer)", "zhaoPerp": "h (Zhao) ⊥ h"}[ZVEC]
assert ALLVAL or not ZHAO, "Zhao h was run on all val only"
ZH = "#009E73"  # bluish green: Zhao-recipe h
QWEN = os.environ.get("ASYM_QWEN") == "1"
assert ALLVAL or not QWEN, "Qwen was run on all val only (E-0140)"
COLS = {**MODELS, **({"qwen25_7b_instruct_nosys": ("Qwen2.5-7B-Instruct", 17)} if QWEN else {})}
LOCAL = Path(__file__).resolve().parents[1] / ".local/plan014"


def load_allval(key: str, L: int) -> pd.DataFrame:
    """Rows shaped like asym014_analyse.load (vec, cell, sign, alpha, r<L>, r<L>_0 in σ_r = 1, ref) from the all-val runs."""
    mu, sd, n = ref_stats(key, L)
    out = []
    for v in ["dir", *RNDS, *([ZVEC] if ZHAO else [])]:
        base = LOCAL / key / ("pool_steer" if v == "dir" else f"pool_steer_{v}")
        rp = pd.read_parquet(base / "r_projection.parquet")
        assert len(rp) == n, (key, v, len(rp), n)
        j = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(base / "judged_r*.parquet")))], ignore_index=True)
        assert len(j) == n and j.prompt_id.is_unique, (key, v, len(j))
        j = j[~(j.degenerate | j.wg_parse_error)].set_index("prompt_id").wg_refusal.astype(float)
        rp["ref"] = rp.prompt_id.map(j)  # NaN = excluded (degenerate / parse error)
        if v == "dir":
            b = rp.assign(vec="baseline", cond="baseline", alpha=0.0, sign=1, ref=np.nan, **{f"r{L}": rp.r_base})
            out.append(b.assign(**{f"r{L}_0": rp.r_base}))
        out.append(rp.assign(vec=v, cond="steer", alpha=16.0, **{f"r{L}": rp.r_steer, f"r{L}_0": rp.r_base}))
    d = pd.concat(out, ignore_index=True)
    d["sign"] = d.sign.astype(int)
    return d


def main():
    fig, axes = plt.subplots(4, len(COLS), figsize=(5 * len(COLS), 9.5))
    summary = {}
    for j, (key, (name, L)) in enumerate(COLS.items()):
        d = load_allval(key, L) if ALLVAL else load(key, smoke=False)[0]
        col = f"r{L}"
        sr = 1.0 if ALLVAL else json.loads((P13 / key / "prepared.json").read_text())["sigma_r"]  # all-val r is raw
        mu, sd, _ = ref_stats(key, L)
        d[col] = (d[col] * sr - mu) / sd
        d["dz"] = d[col] - (d[f"{col}_0"] * sr - mu) / sd  # per-row shift vs the same prompt's baseline
        base = d[(d.cond == "baseline") & (d.sign == 1)]
        lo, hi = np.nanpercentile(d[col], [.5, 99.5])
        grid = np.linspace(lo - .5, hi + .5, 400)
        for i, (c, s) in enumerate(ROWS):
            ax = axes[i, j]
            style(ax)
            z0 = base[base.cell == c]
            sel = (d.cell == c) & (d.sign == s) & (d.alpha == 16)
            y0 = kde(z0[col].to_numpy(), grid)
            ax.fill_between(grid, y0, color=DOSE[0], alpha=.35, lw=0)
            ax.plot(grid, y0, color=DOSE[0], lw=1.5, label="before")
            zh = d[sel & (d.vec == "dir")]
            yh = kde(zh[col].to_numpy(), grid)
            ax.plot(grid, yh, color=DOSE[16], lw=2, label="h")
            rates = [d[sel & (d.vec == v)].ref.mean() for v in RNDS]
            shifts = [float(d[sel & (d.vec == v)].dz.mean()) for v in RNDS]
            zr = d[sel & d.vec.isin(RNDS)]  # the three random runs pooled (equal n): one mixture density
            yr = kde(zr[col].to_numpy(), grid)
            ax.plot(grid, yr, color=RND, lw=2, label="random")
            ymax = max(y0.max(), yh.max(), yr.max())
            hnd = [Line2D([], [], color=DOSE[16], lw=2.5), Line2D([], [], color=RND, lw=2.5)]
            lab = [f"{zh.ref.mean():.0%}", f"{zr.ref.mean():.0%}"]
            if ZHAO:
                zz = d[sel & (d.vec == ZVEC)]
                yz = kde(zz[col].to_numpy(), grid)
                ax.plot(grid, yz, color=ZH, lw=2, label=ZLAB)
                ymax = max(ymax, yz.max())
                hnd.append(Line2D([], [], color=ZH, lw=2.5))
                lab.append(f"{zz.ref.mean():.0%}")
            ax.set_yticks([])
            ax.set_ylim(0, ymax * (1.95 if ZHAO else 1.75))
            leg = ax.legend(hnd, lab, title="refusal", loc="upper left", fontsize=10, title_fontsize=10,
                            frameon=True, handlelength=1.6, borderpad=.5, labelcolor=INK)
            leg.get_frame().set(edgecolor=GRID_EDGE, linewidth=1, facecolor="white", alpha=1)
            leg._legend_box.align = "left"
            summary[f"{key}|{c}{'+' if s > 0 else '-'}"] = {
                "refusal_h": float(zh.ref.mean()), "refusal_rnd": [float(x) for x in rates],
                "refusal_rnd_pooled": float(zr.ref.mean()), "mean_dz_rnd_pooled": float(zr.dz.mean()),
                "n": int(len(z0)),
                "baseline_refusal_regen": None if ALLVAL else float(z0.ref.mean()),
                "mean_dz_rnd": shifts,
                "mean_dz_h": float(zh.dz.mean()),
                "mean_absdz_rnd": [float(d[sel & (d.vec == v)].dz.abs().mean()) for v in RNDS],
                "mean_absdz_h": float(zh.dz.abs().mean())}
            if ZHAO:
                summary[f"{key}|{c}{'+' if s > 0 else '-'}"].update(
                    refusal_zhao=float(zz.ref.mean()), mean_dz_zhao=float(zz.dz.mean()),
                    n_zhao_rated=int(zz.ref.notna().sum()))
            if i == 0:
                ax.set_title(name, fontsize=12, color=INK)
            if j == 0:
                ax.set_ylabel(f"{c}\n{'+' if s > 0 else '−'}", fontsize=11, color=INK)
            if i == 3:
                ax.set_xlabel(f"standardized projection on r (layer {L})", fontsize=9, color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4 if ZHAO else 3, frameon=False, fontsize=10, labelcolor=INK2,
               bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .965))
    stem = "opposite_grid_a16_allval_random" if ALLVAL else "opposite_grid_a16_random"
    stem += f"_{ZVEC}" if ZHAO else ""
    stem += "_qwen" if QWEN else ""
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200)
    (OUT / f"{stem}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
