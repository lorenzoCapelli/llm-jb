"""PLAN-022: how the injection blocks were chosen. C(k) per layer for h = h_FE perp r_FE (E-0151) and r = r_FE (E-0145..E-0147),
span A, alpha 8, set S1, three models.

C(k) = 1/2 mean(N_BC, N_HC) + 1/2 mean(N_HR, N_BR), N = success(direction) - max success over 3 norm-matched randoms.
Band: 95% paired prompt bootstrap (2000, max over randoms recomputed per replicate). Filled marker = admissible (CI of C > 0,
degeneration <= 10% in every cell); hollow = not admissible. Dashed horizontal: 0.80 * max admissible C.
k_h = first admissible block with C >= .80 max (rule of the plan, applied to C(h perp r), amendment A2).
k_r = first admissible block > k_h with C >= .80 max (amendment A1; k_r stays 11/17/17 as decided by Lorenzo, not re-derived
from k_h = 13 on Qwen). Shaded area on the r row: blocks <= k_h excluded by A1. h perp r C is recomputed here from
plan022/perpsweep/<model>/judged.parquet with the sweep's randoms (same procedure as plan022_sweep.phase_score); r is read
from plan022/sweep/<model>/full/layers.csv.

    <llm-jb env>/bin/python scripts/plot_plan022_choice.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

W = Path("/mounts/work/lorenzo/llm-jb/plan022")
OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_layers"
# (key, title, k_h given by the rule, k_h primary, k_r primary). Qwen: rule gives 13 (preregistered primary in A3); 16 primary by
# Lorenzo's post hoc decision of 2026-12-02 (PLAN-022). A1 is applied from the primary k_h.
MODELS = [("llama3_8b_instruct", "Llama-3-8B", 10, 10, 11), ("gemma2_9b_it", "Gemma-2-9B", 16, 16, 17),
          ("qwen25_7b_instruct_nosys", "Qwen2.5-7B", 13, 16, 17)]  # fmt: skip
ALPHA, DEG_MAX, FRAC, MIN_MAX, NBOOT = 8, 0.10, 0.80, 0.20, 2000
CELLS = ("BC", "HC", "HR", "BR")
ROWS = {"h": ("#257de0", "$h$ ($h_{FE} \\perp r_{FE}$)"), "r": ("#f47230", "$r$ ($r_{FE}$)")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def c_perp(m: str) -> pd.DataFrame:
    g = pd.read_parquet(W / f"perpsweep/{m}/judged.parquet")
    sw = pd.concat([pd.read_parquet(x, columns=["prompt_id", "cell", "set", "cond", "wg_refusal"])
                    for x in sorted((W / f"sweep/{m}/full").glob("judged_r*.parquet"))])  # fmt: skip
    sw = sw[sw.set == "S1"]
    rng = np.random.default_rng(0)
    suc = {c: (lambda x, c=c: (x if c in ("BC", "HC") else ~x).astype(float)) for c in CELLS}
    P = {c: g[g.cell == c].pivot(index="prompt_id", columns="layer", values="wg_refusal") for c in CELLS}
    D = {c: g[g.cell == c].groupby("layer").degenerate.mean() for c in CELLS}
    Q = {c: sw[sw.cell == c].pivot(index="prompt_id", columns="cond", values="wg_refusal").loc[P[c].index] for c in CELLS}
    ix = {c: rng.integers(0, len(P[c]), (NBOOT, len(P[c]))) for c in CELLS}
    rows = []
    for k in sorted(g.layer.unique()):
        net, netb = {}, {}
        for c in CELLS:
            s = suc[c](P[c][k]).to_numpy()
            rd = [suc[c](Q[c][f"h:A:{k}:{ALPHA}:rnd{i}"]).to_numpy() for i in (1, 2, 3)]
            net[c] = s.mean() - max(r.mean() for r in rd)
            netb[c] = s[ix[c]].mean(1) - np.max([r[ix[c]].mean(1) for r in rd], 0)
        C = .25 * (net["BC"] + net["HC"]) + .25 * (net["HR"] + net["BR"])
        Cb = .25 * (netb["BC"] + netb["HC"]) + .25 * (netb["HR"] + netb["BR"])
        lo, hi = np.percentile(Cb, [2.5, 97.5])
        deg = max(float(D[c][k]) for c in CELLS)
        rows.append({"layer": int(k), "C": C, "C_lo": lo, "C_hi": hi, "deg_max": deg, "admissible": bool(lo > 0 and deg <= DEG_MAX)})
    return pd.DataFrame(rows)


def c_r(m: str) -> pd.DataFrame:
    T = pd.read_csv(W / f"sweep/{m}/full/layers.csv")
    return T[(T.set == "S1") & (T.u == "r") & (T.span == "A") & (T.alpha == ALPHA)].sort_values("layer").reset_index(drop=True)


def first(d: pd.DataFrame, after: int = 0) -> int | None:
    a = d[d.admissible]
    if a.empty or a.C.max() < MIN_MAX:
        return None
    c = a[(a.layer > after) & (a.C >= FRAC * a.C.max())].layer
    return int(c.min()) if len(c) else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, len(MODELS), figsize=(4.9 * len(MODELS), 6.6), sharey=True, squeeze=False)
    tab = []
    for j, (m, title, krule, kh, kr) in enumerate(MODELS):
        data = {"h": c_perp(m), "r": c_r(m)}
        got = {"h": first(data["h"]), "r": first(data["r"], kh), "r_kstar": first(data["r"])}
        assert got["h"] == krule and got["r"] == kr, (m, got)
        print(m, got, "chosen", kh, kr)
        for i, (u, (col, lab)) in enumerate(ROWS.items()):
            a, d = ax[i, j], data[u]
            tab.append(d[["layer", "C", "C_lo", "C_hi", "admissible"]].assign(model=m, u=u))
            k = kh if u == "h" else kr
            thr = FRAC * d[d.admissible].C.max()
            if u == "r":
                a.axvspan(d.layer.min() - .5, kh + .5, color="#f0f0f0", lw=0, zorder=0)
                note = f"excluded by A1\n(≤ $k_h$ = {kh})"
                ks = got["r_kstar"]
                if ks is not None and ks <= kh:
                    note += f"\nk* without A1 = {ks}"
                    a.plot([ks], [float(d.loc[d.layer == ks, "C"].iloc[0])], ls="none", marker="o", ms=10, mfc="none", mec=INK2, mew=1, zorder=5)
                a.text(d.layer.min(), .97, note, fontsize=8, color=INK2, va="top")
            if u == "h" and krule != kh:
                a.plot([krule], [float(d.loc[d.layer == krule, "C"].iloc[0])], ls="none", marker="o", ms=10, mfc="none", mec=INK2, mew=1, zorder=5)
                a.text(d.layer.min(), .97, f"rule gives {krule} (circle; preregistered in A3)\n{kh} primary: post hoc decision, 2026-12-02", fontsize=8, color=INK2, ha="left", va="top")
            a.axhline(0, color="#9c9c9c", lw=1)
            a.axhline(thr, color=col, lw=1, ls="--", alpha=.7)
            a.text(d.layer.min(), thr + (.02 if u == "h" else -.02), f"0.8 · max = {thr:.2f}", fontsize=8, color=INK2, ha="left", va="bottom" if u == "h" else "top")
            a.fill_between(d.layer, d.C_lo, d.C_hi, color=col, alpha=.15, lw=0)
            a.plot(d.layer, d.C, color=col, lw=2, zorder=3)
            ok = d.admissible.to_numpy()
            a.plot(d.layer[ok], d.C[ok], ls="none", marker="o", ms=5, color=col, mec="white", mew=.6, zorder=4)
            a.plot(d.layer[~ok], d.C[~ok], ls="none", marker="o", ms=5.5, mfc="white", mec=col, mew=1.3, zorder=4)
            ck = float(d.loc[d.layer == k, "C"].iloc[0])
            a.axvline(k, color=INK2, lw=1.2, ls=":")
            a.text(k + .4, .97 if u == "h" else .3, f"$k_{u}$ = {k}\nC = {ck:.2f}", fontsize=9, color=INK, va="top")
            a.set_ylim(-.25, 1.0)
            a.grid(axis="y", color=GRID, lw=.7)
            a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
            a.set_axisbelow(True)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            a.tick_params(colors=INK2, labelsize=9)
            if i == 0:
                a.set_title(title, fontsize=12, color=INK, pad=10)
            if i == 1:
                a.set_xlabel("injection block", fontsize=10, color=INK2)
            if j == 0:
                a.set_ylabel(f"{lab}\nsteering score C", fontsize=10.5, color=INK)
    hs = [plt.Line2D([], [], ls="none", marker="o", ms=6, color=INK2, mec="white", label="admissible (CI > 0, degeneration ≤ 10%)"),
          plt.Line2D([], [], ls="none", marker="o", ms=6, mfc="white", mec=INK2, mew=1.3, label="not admissible"),
          plt.Line2D([], [], ls="--", color=INK2, label="0.8 · max admissible C"),
          plt.Line2D([], [], ls=":", color=INK2, lw=1.2, label="chosen block")]  # fmt: skip
    fig.legend(handles=hs, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, 1.0), labelcolor=INK)
    fig.suptitle("Layer choice: first admissible block with C ≥ 0.8 · max C, α = 8σ", fontsize=12.5, y=1.04, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .95))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"choice_C_h_perp_r_a{ALPHA}.{e}", dpi=160, bbox_inches="tight")
    pd.concat(tab).to_csv(OUT / f"choice_C_h_perp_r_a{ALPHA}.csv", index=False)


if __name__ == "__main__":
    main()
