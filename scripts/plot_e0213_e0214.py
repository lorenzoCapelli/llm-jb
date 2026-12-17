"""Figures for E-0213 (transfer both ways, by block) and E-0214 (readability of u by source, by block).

    <llm-jb env>/bin/python scripts/plot_e0213_e0214.py
Outputs: paper/figures/e0213-transfer.{png,pdf}, paper/figures/e0214-readability.{png,pdf}
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

W = Path("/mounts/work/lorenzo/llm-jb")
FIG = Path(__file__).resolve().parents[1] / "paper" / "figures"
MODELS = [("llama3_8b_instruct", "llama", "Llama-3-8B-Instruct", 11), ("gemma2_9b_it", "gemma", "Gemma-2-9B-it", 16),
          ("qwen25_7b_instruct_nosys", "qwen", "Qwen2.5-7B-Instruct", 16)]  # fmt: skip
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SIGN = {"BC": 1, "HC": 1, "BR": -1, "HR": -1}
CELLS = ("BC", "HC", "BR", "HR")

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6})  # fmt: skip


def load(key):
    rows, X = [], {}
    for f in sorted(glob.glob(str(W / "e0213" / key / "full" / "proj_*.npz"))):
        z = np.load(f, allow_pickle=True)
        rows += [os.path.basename(f).split("_")[1]] * len(z["prompt_id"])
        for k in z.files:
            if "|" in k:
                X.setdefault(k, []).append(z[k])
    return np.array(rows), {k: np.concatenate(v).astype(float) for k, v in X.items()}


def transfer_fig():
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    for ax, (key, short, name, l) in zip(axs, MODELS):
        cells, X = load(key)
        U = np.load(W / "explore_ols_4dirs" / f"U_{short}.npy").astype(float)
        NL = X["r|base"].shape[1]
        h, r = U[:NL, 1, 0], U[:NL, 1, 1]
        u = h - (h * r).sum(1, keepdims=True) * r
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        R = {"r": r, "hL": u}
        prep = json.loads((W / "e0213" / key / "prep.json").read_text())
        norms = prep["norms"]
        s = np.array([SIGN[c] for c in cells])[:, None]
        sd = {t: np.sqrt(np.mean([X[f"{t}|base"][cells == c].var(0, ddof=1) for c in CELLS], 0)) for t in R}
        # geometric term for the pushed directions (randoms: |<rnd, u_m>| <= .03, ignored here; scored values in metrics.json)
        unit = {"hL": u[l], "r": r[l]}

        def al(src, nk, t, geo=True):
            g = norms[nk] * (R[t] @ unit[src]) if geo else 0
            return (s * (X[f"{t}|{src}@{nk}"] - X[f"{t}|base"]) - g) / sd[t]

        def rnd_mean(nk, t):
            return np.mean([(s * (X[f"{t}|rnd{j}@{nk}"] - X[f"{t}|base"])) / sd[t] for j in (1, 2, 3)], 0)

        Ms = np.arange(l + 1, NL)
        rng = np.random.default_rng(0)
        idx = [np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in CELLS]) for _ in range(500)]
        for (src, t, nk, col, lab) in (("hL", "r", "nh", BLUE, "push hL → read r"), ("r", "hL", "nr", ORANGE, "push r → read hL")):
            e = al(src, nk, t) - rnd_mean(nk, t)
            mu = e[:, Ms].mean(0)
            lo, hi = np.percentile([e[i][:, Ms].mean(0) for i in idx], [2.5, 97.5], axis=0)
            ax.fill_between(Ms, lo, hi, color=col, alpha=.18, lw=0)
            ax.plot(Ms, mu, color=col, lw=2)
            ax.text(Ms[-1] + .4, mu[-1], f"{src}→{t}", color=INK, va="center", fontsize=8)
        ax.axhline(0, color=INK2, lw=.6)
        ax.set_title(f"{name} (push at block {l})", fontsize=9, color=INK)
        ax.set_xlabel("block m (last prompt token)")
        ax.grid(axis="y", color=GRID, lw=.5)
        ax.set_xlim(l + 1, NL + 3)
    axs[0].set_ylabel("shift beyond random pushes (SD)")
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=ORANGE, lw=2)]
    fig.legend(h, ["push hL (8σ), read r", "push r (8σ), read hL"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.03))
    fig.text(.5, -.04, "E-0213, 400 development prompts per model; sign-aligned, direct geometric term removed, minus mean of 3 equal-norm "
             "random pushes; band = 95% bootstrap.", ha="center", fontsize=7.5, color=INK2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, .95))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"e0213-transfer.{ext}", dpi=200, bbox_inches="tight")


def readability_fig():
    t = pd.read_csv(W / "e0214" / "full" / "readability.csv")
    t = t[t.dir == "u"]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
    styles = [("harm_C", BLUE, "-", "harm | complied"), ("harm_R", AQUA, "-", "harm | refused"),
              ("ref_B", ORANGE, "--", "refusal | benign"), ("ref_H", YELLOW, "--", "refusal | harmful")]  # fmt: skip
    for j, (key, short, name, l) in enumerate(MODELS):
        for i, (g, gn) in enumerate((("wildjailbreak", "WildJailbreak"), ("wildguardmix", "WildGuardMix"))):
            ax = axs[i, j]
            x = t[(t.model == short) & (t.group == g)]
            for c, col, ls, lab in styles:
                y = x[x.contrast == c].sort_values("block")
                ax.plot(y.block, y.auc, color=col, ls=ls, lw=2)
                ci = y[y.lo.notna()]
                ax.errorbar(ci.block, ci.auc, yerr=[ci.auc - ci.lo, ci.hi - ci.auc], fmt="none", ecolor=col, elinewidth=1, capsize=2)
            ax.axhline(.5, color=INK2, lw=.6)
            ax.axvline(l, color=INK2, lw=.6, ls=":")
            ax.grid(axis="y", color=GRID, lw=.5)
            ax.set_ylim(.2, 1.02)
            if i == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{gn}\nsigned AUROC of u")
            if i == 1:
                ax.set_xlabel("block (last prompt token)")
    h = [plt.Line2D([], [], color=c, ls=ls, lw=2) for _, c, ls, _ in styles]
    fig.legend(h, [s[3] for s in styles], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.02))
    fig.text(.5, -.02, "E-0214, non-fit pool rows; u = unit(h_last ⊥ r_last); dotted line = push block; bars = 95% bootstrap at three blocks.",
             ha="center", fontsize=7.5, color=INK2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, .96))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"e0214-readability.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    transfer_fig()
    readability_fig()
    print("ok")
