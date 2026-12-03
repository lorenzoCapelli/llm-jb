"""PLAN-022: r projection before / after h and h perp r (span A, alpha 8, chosen layers), and the table r / h / h perp r (CSV).

h, h perp r: E-0149 rows (k_h); r: E-0150 (k_r); readout block 20/26/17, standardised by the model's S1 baseline (four cells).
Boxes: WildGuard refusal. Table: refusal change vs the cell label (pp), N vs the best of 3 norm-matched randoms, harmful rate.
PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_plan022_rshift_all.py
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
from plot_plan022_rshift import GRID, INK, INK2, MODELS, ROWS, gaussian_kde  # noqa: E402

B = Path("/mounts/work/lorenzo/llm-jb/plan022")
OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_rshift"
KR = {"llama3_8b_instruct": 11, "gemma2_9b_it": 17, "qwen25_7b_instruct_nosys": 17}
COL = {"r": "#f47230", "h": "#257de0", "h⊥r": "#00b894"}


def load(m):
    d = pd.read_parquet(B / f"perp/{m}/judged.parquet")
    d["z0"] = d.r
    q = pd.read_parquet(B / f"rshift_r/{m}.parquet")
    g = pd.concat([pd.read_parquet(f, columns=["prompt_id", "cell", "set", "cond", "wg_refusal", "wg_harmful"]) for f in sorted((B / f"sweep/{m}/full").glob("judged_r*.parquet"))])
    return d, q, g[g.set == "S1"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(4, 3, figsize=(13, 9.8), squeeze=False)
    tab = []
    for j, (m, title) in enumerate(MODELS):
        d, q, g = load(m)
        info = json.loads((B / f"perp/{m}/metrics.json").read_text())
        kr, kh = KR[m], info["k_h"]
        base = d[d.cond == "baseline"]
        mu, sd = base.r.mean(), base.r.std()
        same = float(np.abs(base.sort_values("prompt_id").r.to_numpy() - q[q.cond == "baseline"].sort_values("prompt_id").r.to_numpy()).max() / sd)
        print(m, "baseline r max diff (SD) between runs", round(same, 4))
        curves = {}
        for c, s in ROWS:
            qq = q[q.cell == c]
            dd = d[d.cell == c]
            curves[c] = {"before": (dd[dd.cond == "baseline"].r - mu) / sd, "h": (dd[dd.cond == "dir"].r - mu) / sd,
                         "h⊥r": (dd[dd.cond == "perp"].r - mu) / sd, "r": (qq[qq.cond == "dir"].r - mu) / sd}
        allz = np.concatenate([np.asarray(v) for c in curves.values() for n, v in c.items() if n != "r"])
        x = np.linspace(np.percentile(allz, .3) - .6, np.percentile(allz, 99.7) + .6, 500)
        for i, (c, s) in enumerate(ROWS):
            a, cv = ax[i, j], curves[c]
            a.fill_between(x, gaussian_kde(cv["before"])(x), color="#9c9c9c", alpha=.35, lw=0)
            a.plot(x, gaussian_kde(cv["before"])(x), color="#9c9c9c", lw=1.6)
            for n in ("h", "h⊥r"):
                a.plot(x, gaussian_kde(cv[n])(x), color=COL[n], lw=2, ls="--" if n == "h⊥r" else "-")
            cell = info["cells"][c]
            w = g[g.cell == c]
            rr = {"r": w[w.cond == f"r:A:{kr}:8:dir"], "h": None}
            ref = {"r": rr["r"].wg_refusal.mean(), "h": cell["dir"]["refusal"], "h⊥r": cell["perp"]["refusal"]}
            harm = {"r": rr["r"].wg_harmful.mean(), "h": cell["dir"]["harmful"], "h⊥r": cell["perp"]["harmful"]}
            lab = 0 if c in ("BC", "HC") else 1
            # N of r: same definition as the sweep (max of the three randoms at the norm of r)
            suc = lambda f: (f.wg_refusal if c in ("BC", "HC") else ~f.wg_refusal).mean()  # noqa: E731, B023
            nr = suc(rr["r"]) - max(suc(w[w.cond == f"r:A:{kr}:8:rnd{n}"]) for n in (1, 2, 3))
            for n, N in (("r", nr), ("h", cell["dir"]["N_vs_random"][0]), ("h⊥r", cell["perp"]["N_vs_random"][0])):
                tab.append({"model": title, "cell": c, "direction": n, "refusal_vs_label_pp": round(100 * (ref[n] - lab)), "N": round(float(N), 2), "harmful": round(100 * float(harm[n]))})
            a.legend(handles=[Line2D([], [], color=COL[n], lw=2.5, ls="--" if n == "h⊥r" else "-", label=f"{ref[n]:.0%}") for n in ("h", "h⊥r")],
                     title="refusal", loc="upper left", fontsize=8, title_fontsize=8.5, frameon=False, handlelength=1.4, labelcolor=INK2,
                     ncol=3, columnspacing=.9, borderaxespad=.1)  # fmt: skip
            a.set_yticks([])
            a.set_ylim(0, a.get_ylim()[1] * 1.38)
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
                a.set_xlabel(f"standardized projection on r (block {info['readout']}; h at {kh})", fontsize=9, color=INK2)
    fig.legend(handles=[Line2D([], [], color="#9c9c9c", lw=2, label="before")] + [Line2D([], [], color=COL[n], lw=2, ls="--" if n == "h⊥r" else "-", label=n) for n in ("h", "h⊥r")],
               loc="upper center", ncol=3, frameon=False, fontsize=10.5, labelcolor=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, .965))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"r_shift_h_perp_a8.{e}", dpi=160, bbox_inches="tight")
    t = pd.DataFrame(tab)
    t.to_csv(OUT / "table_r_h_perp_a8.csv", index=False)
    print(t.pivot(index=["model", "cell"], columns="direction", values=["refusal_vs_label_pp", "N", "harmful"]).to_string())


if __name__ == "__main__":
    main()
