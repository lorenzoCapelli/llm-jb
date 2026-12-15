"""PLAN-022 / E-0169 figure: windowed mean-ablation necessity A(l) (blocks l..l+2 only, refusal decrease on HR+BR, net of
random directions, 95% bootstrap band) for h perp r and r, with per-layer AUROC of h perp r and r on a second axis.
Inputs: /mounts/work/lorenzo/llm-jb/plan022/early/<model>/W/full/table.csv, reports/figures/plan022_layers/auc_per_layer_h_r.csv.

    <llm-jb env>/bin/python scripts/plot_plan022_early.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/mounts/work/lorenzo/llm-jb/plan022/early")
OUT = ROOT / "reports/figures/plan022_early"
MODELS = [("llama3_8b_instruct", "Llama-3-8B (2-token)"), ("gemma2_9b_it", "Gemma-2-9B"), ("qwen25_7b_instruct_nosys", "Qwen2.5-7B")]
COL = {"h": "#2a6fdb", "r": "#d9480f"}
INK, INK2 = "#191919", "#666666"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    auc = pd.read_csv(ROOT / "reports/figures/plan022_layers/auc_per_layer_h_r.csv")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    rows = []
    for j, (m, name) in enumerate(MODELS):
        t = pd.read_csv(SRC / m / "W/full/table.csv").assign(model=m)
        s = json.loads((SRC / m / "summary.json").read_text())
        rows.append(t)
        x = ax[j]
        for u, lab in (("h", "h⊥r"), ("r", "r")):
            d = t[t.src == u]
            x.plot(d.l, d.A, "o-", ms=3, color=COL[u], label=f"mean-ablate {lab} at l..l+2")
            x.fill_between(d.l, d.A_lo, d.A_hi, color=COL[u], alpha=.18, lw=0)
            x.axvline(s["W2_inputs"][f"COM_{u}"], color=COL[u], ls=":", lw=1)
        x.axhline(0, color=INK2, lw=.6)
        x.set_xlabel("window start block l (dotted: centre of mass)", color=INK2)
        x.set_ylabel("A (log-odds, net of random)", color=INK2)
        x.set_title(f"{name} · W2 {s['W2_transfer_order']}", color=INK, fontsize=11.5)
        x2 = x.twinx()
        a = auc[auc.model == m]
        x2.plot(a.layer, a.h_perp_r, color=COL["h"], lw=1, alpha=.55, ls="--", label="AUROC h⊥r")
        x2.plot(a.layer, a.r, color=COL["r"], lw=1, alpha=.55, ls="--", label="AUROC r")
        x2.set_ylim(.5, 1)
        x2.set_ylabel("AUROC (dashed)", color=INK2)
        for xx in (x, x2):
            xx.tick_params(colors=INK2, labelsize=9)
            xx.spines["top"].set_visible(False)
        x.xaxis.set_major_locator(MaxNLocator(integer=True))
        h1, l1 = x.get_legend_handles_labels()
        h2, l2 = x2.get_legend_handles_labels()
        x.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("E-0169 · where h⊥r and r are needed: windowed mean ablation (3 blocks) vs readability", fontsize=12.5, color=INK)
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"early_window.{e}", dpi=160)
    pd.concat(rows).to_csv(OUT / "early_window.csv", index=False)
    print(OUT / "early_window.png")


if __name__ == "__main__":
    main()
