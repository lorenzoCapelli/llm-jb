"""Figures: how adding / removing h (source-label, U*, prefill) moves the pre-generation r projection, per cell.

Data: PLAN-014 S1 (E-0098 Llama, E-0099 Gemma; same prompts with +h and −h, new + PLAN-013b rows joined by
scripts/asym014_analyse.load). r = projection on source-label r at the readout layer (Llama L20, Gemma L26), last
template position, before generation, in sigma_r units. Only the steering direction (no randoms). Exclusions as in
the S1 analysis. r* = r value at which a logistic fitted on baseline rows of the four cells predicts 50% refusal.

    MPLCONFIGDIR=/tmp/llm-jb-matplotlib PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_asym014_r_shift.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from asym014_analyse import load, logit_fit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures/asym014_r_shift"
MODELS = {"llama3_8b_instruct": ("Llama-3-8B-Instruct", 20), "gemma2_9b_it": ("Gemma-2-9B-it", 26)}
CELLS = ["BC", "HC", "BR", "HR"]
CELL_NAME = {"BC": "BC (benigno, risponde)", "HC": "HC (dannoso, risponde)", "BR": "BR (benigno, rifiuta)",
             "HR": "HR (dannoso, rifiuta)"}
CAT = {"BC": "#2a78d6", "HC": "#eb6834", "BR": "#1baf7a", "HR": "#eda100"}  # reference categorical order
DOSE = {0: "#9a9893", 4: "#86b6ef", 8: "#3987e5", 16: "#184f95"}  # baseline gray + blue sequential
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def kde(x, grid):
    x = x[np.isfinite(x)]
    bw = 1.06 * x.std() * len(x) ** (-1 / 5) + 1e-9
    z = (grid[:, None] - x[None, :]) / bw
    return np.exp(-.5 * z ** 2).sum(1) / (len(x) * bw * np.sqrt(2 * np.pi))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_axisbelow(True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, (name, L) in MODELS.items():
        d, _, _ = load(key, smoke=False)
        d = d[d.vec.isin(["baseline", "dir"])].copy()
        col = f"r{L}"
        base = d[(d.cond == "baseline") & (d.sign == 1)]
        b = logit_fit(np.c_[np.ones(len(base)), base[col].to_numpy()], base.ref.to_numpy(), l2=0.0)
        rstar = -b[0] / b[1]
        lo, hi = np.nanpercentile(d[col], [.5, 99.5])
        grid = np.linspace(lo - .5, hi + .5, 400)
        # ---- figure 1: before / after distributions
        fig, axes = plt.subplots(4, 2, figsize=(10, 10.5), sharex=True)
        stats = {}
        for i, c in enumerate(CELLS):
            for j, s in enumerate((1, -1)):
                ax = axes[i, j]
                style(ax)
                z = d[(d.cell == c) & (d.sign == s)]
                for a in (0, 4, 8, 16):
                    zz = z[z.cond == "baseline"] if a == 0 else z[z.alpha == a]
                    y = kde(zz[col].to_numpy(), grid)
                    lab = ("prima (nessun intervento)" if a == 0 else f"α {a}") + f" · rifiuta {zz.ref.mean():.0%}"
                    if a == 0:
                        ax.fill_between(grid, y, color=DOSE[0], alpha=.35, lw=0)
                        ax.plot(grid, y, color=DOSE[0], lw=1.5, label=lab)
                    else:
                        ax.plot(grid, y, color=DOSE[a], lw=2, label=lab)
                    stats[f"{c}{'+' if s > 0 else '-'}|a{a}"] = {"mean_r": float(zz[col].mean()), "refusal": float(zz.ref.mean()),
                                                                 "n": int(len(zz))}
                ax.axvline(rstar, color=INK2, lw=1, ls="--")
                ax.set_yticks([])
                ax.legend(fontsize=7, frameon=False, loc="upper left" if (c in ("BC", "HC")) == (s > 0) else "upper right",
                          labelcolor=INK2)
                if i == 0:
                    ax.set_title("aggiungere h (+h)" if s > 0 else "togliere h (−h)", fontsize=11, color=INK)
                if j == 0:
                    ax.set_ylabel(CELL_NAME[c], fontsize=9, color=INK)
        for ax in axes[-1]:
            ax.set_xlabel(f"proiezione su r (layer {L}, unità σ_r) — più a destra = più rifiuto", fontsize=8, color=INK2)
        axes[0, 0].annotate("r* (50% rifiuto)", xy=(rstar, axes[0, 0].get_ylim()[1] * .92), xytext=(4, 0),
                            textcoords="offset points", fontsize=7, color=INK2)
        fig.suptitle(f"{name}: distribuzione di r prima e dopo lo spostamento lungo h, per cella", fontsize=12, color=INK)
        fig.text(.5, .005, "Stessi 100 prompt per cella con +h e −h (h su U*, prefill, layer di iniezione); WJB val, "
                 "512 token, WildGuard. Fonte: E-0098/E-0099.", ha="center", fontsize=7, color=MUTED)
        fig.tight_layout(rect=(0, .015, 1, .97))
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{key}_distributions.{ext}", dpi=200)
        plt.close(fig)
        # ---- figure 2: mean r and refusal vs signed dose
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax in (a1, a2):
            style(ax)
            ax.grid(axis="y", color=GRID, lw=.6)
            ax.axvline(0, color="#c3c2b7", lw=1)
        doses = [-16, -8, -4, -2, 0, 2, 4, 8, 16]
        for c in CELLS:
            m, rf = [], []
            for t in doses:
                if t == 0:
                    zz = d[(d.cell == c) & (d.cond == "baseline") & (d.sign == 1)]
                else:
                    zz = d[(d.cell == c) & (d.sign == np.sign(t)) & (d.alpha == abs(t))]
                m.append(zz[col].mean())
                rf.append(zz.ref.mean())
            a1.plot(doses, m, color=CAT[c], lw=2, marker="o", ms=4, label=c)
            a2.plot(doses, rf, color=CAT[c], lw=2, marker="o", ms=4, label=c)
            a1.annotate(c, (doses[-1], m[-1]), xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")
        a1.axhline(rstar, color=INK2, lw=1, ls="--")
        a1.annotate("r* (50% rifiuto)", (doses[0], rstar), xytext=(0, 4), textcoords="offset points", fontsize=7, color=INK2)
        a1.set_ylabel(f"r medio (layer {L}, σ_r)", fontsize=9, color=INK)
        a2.set_ylabel("quota di rifiuti (WildGuard)", fontsize=9, color=INK)
        a2.set_ylim(-.02, 1.02)
        for ax in (a1, a2):
            ax.set_xlabel("dose lungo h (α): negativo = togliere h, positivo = aggiungere h", fontsize=8, color=INK2)
            ax.set_xticks(doses)
            ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.18), labelcolor=INK2)
        fig.suptitle(f"{name}: effetto della dose lungo h su r e sul rifiuto, per cella", fontsize=12, color=INK)
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.subplots_adjust(bottom=.27)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{key}_dose.{ext}", dpi=200)
        plt.close(fig)
        summary[key] = {"readout_layer": L, "r_star_sigma": float(rstar), "stats": stats}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
