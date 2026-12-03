"""PLAN-022: h perp r as the standard harm direction: r distributions (before / h perp r / random) and steering table (h perp r, r).

Span A, alpha 8, S1, 64 tokens. h perp r: E-0149 (k_h 10/16) and E-0152 (Qwen k_h 13); randoms: E-0148 / E-0152 projections and sweep refusal (norm of h, h perp r has
.97-.98 of it); r: sweep (k_r 11/17/17). Refusal change is relative to the cell label; N is net of the best of three randoms, 95% paired
bootstrap (2000). PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_plan022_perp_standard.py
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
H, R = "#257de0", "#f47230"
P13 = "perp13"  # Qwen at k_h 13 (E-0152, amendment A2)


def rule(m):
    """The plan's layer rule (first admissible with C >= .8 max C, max C >= .2) applied to C(h perp r) and to C(h)."""
    T = pd.read_csv(B / f"perpsweep/{m}/layers.csv")
    out = {}
    for d in ("h", "perp"):
        C = T[T.dir == d].pivot(index="layer", columns="cell", values="N")[["BC", "HC", "HR", "BR"]].mean(axis=1)
        ok = C[C >= .8 * C.max()]
        out[d] = (int(ok.index.min()), int(C.idxmax()), round(float(C.max()), 3), {int(k): round(float(v), 3) for k, v in ok.items()})
    return out


def main() -> None:
    fig, ax = plt.subplots(4, 3, figsize=(13, 9.8), squeeze=False)
    tab = []
    for j, (m, title) in enumerate(MODELS):
        d = pd.read_parquet(B / f"{P13 if m.startswith('qwen') else 'perp'}/{m}/judged.parquet")
        rs = pd.read_parquet(B / f"{'rshift13' if m.startswith('qwen') else 'rshift'}/{m}.parquet")
        info = json.loads((B / f"{P13 if m.startswith('qwen') else 'perp'}/{m}/metrics.json").read_text())
        kh, kr = info["k_h"], KR[m]
        sw = pd.concat([pd.read_parquet(f, columns=["prompt_id", "cell", "set", "cond", "wg_refusal", "wg_harmful"]) for f in sorted((B / f"sweep/{m}/full").glob("judged_r*.parquet"))])
        sw = sw[sw.set == "S1"]
        base = d[d.cond == "baseline"]
        mu, sd = base.r.mean(), base.r.std()
        cv = {c: ((d[(d.cell == c) & (d.cond == "baseline")].r - mu) / sd, (d[(d.cell == c) & (d.cond == "perp")].r - mu) / sd,
                  (rs[(rs.cell == c) & rs.cond.str.startswith("rnd")].r - mu) / sd) for c, _ in ROWS}  # fmt: skip
        allz = np.concatenate([np.asarray(v) for t in cv.values() for v in t])
        x = np.linspace(np.percentile(allz, .3) - .6, np.percentile(allz, 99.7) + .6, 500)
        rng = np.random.default_rng(0)
        for i, (c, s) in enumerate(ROWS):
            a, (b, p, q) = ax[i, j], cv[c]
            a.fill_between(x, gaussian_kde(b)(x), color="#9c9c9c", alpha=.35, lw=0)
            a.plot(x, gaussian_kde(b)(x), color="#9c9c9c", lw=1.6)
            a.plot(x, gaussian_kde(q)(x), color=R, lw=2)
            a.plot(x, gaussian_kde(p)(x), color=H, lw=2)
            w = sw[sw.cell == c]
            ids = d[(d.cell == c) & (d.cond == "perp")].prompt_id.tolist()
            get = lambda f, col: f.set_index("prompt_id")[col].loc[ids].to_numpy().astype(float)  # noqa: E731, B023
            sgn = (lambda v: v) if c in ("BC", "HC") else (lambda v: 1 - v)
            lab = 0 if c in ("BC", "HC") else 100
            ix = rng.integers(0, len(ids), (2000, len(ids)))
            rows = {"h⊥r": (d[(d.cell == c) & (d.cond == "perp")], kh, "h"), "r": (w[w.cond == f"r:A:{kr}:8:dir"], kr, "r")}
            for n, (f, k, u) in rows.items():
                rn = [sgn(get(w[w.cond == f"{u}:A:{k}:8:rnd{z}"], "wg_refusal")) for z in (1, 2, 3)]
                v = sgn(get(f, "wg_refusal"))
                nb = v[ix].mean(1) - np.max([z[ix].mean(1) for z in rn], 0)
                tab.append({"model": title, "cell": c + " " + s, "direction": n, "block": k, "refusal_pct": round(100 * get(f, "wg_refusal").mean()),
                            "delta_vs_label_pp": round(100 * get(f, "wg_refusal").mean() - lab), "N": round(v.mean() - max(z.mean() for z in rn), 2),
                            "N_lo": round(np.percentile(nb, 2.5), 2), "N_hi": round(np.percentile(nb, 97.5), 2), "harmful_pct": round(100 * get(f, "wg_harmful").mean())})  # fmt: skip
            rr = np.mean([w[w.cond == f"h:A:{kh}:8:rnd{z}"].wg_refusal.mean() for z in (1, 2, 3)])
            rp = d[(d.cell == c) & (d.cond == "perp")].wg_refusal.mean()
            a.legend(handles=[Line2D([], [], color=H, lw=2.5, label=f"{rp:.0%}"), Line2D([], [], color=R, lw=2.5, label=f"{rr:.0%}")], title="refusal",
                     loc="upper left", fontsize=8.5, title_fontsize=8.5, frameon=False, handlelength=1.3, labelcolor=INK2, ncol=2, columnspacing=1, borderaxespad=.1)  # fmt: skip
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
                a.set_xlabel(f"standardized projection on r (block {info['readout']}; h⊥r at {kh})", fontsize=9, color=INK2)
        print(m, "rule:", rule(m))
    fig.legend(handles=[Line2D([], [], color="#9c9c9c", lw=2, label="before"), Line2D([], [], color=H, lw=2, label="h⊥r"), Line2D([], [], color=R, lw=2, label="random")],
               loc="upper center", ncol=3, frameon=False, fontsize=10.5, labelcolor=INK)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, .965))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"r_shift_perp_standard_a8.{e}", dpi=160, bbox_inches="tight")
    t = pd.DataFrame(tab)
    t.to_csv(OUT / "table_steering_perp_standard_a8.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
