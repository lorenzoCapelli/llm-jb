"""E-0182 figure: pooled per-layer AUROC of Zhao-recipe h_Z / r_Z (solid) vs our h perp r / r_FE from E-0180 (dashed).

Relative depth on x (block / n_blocks), one panel per model. Inputs: E-0182 runs/zhao_auc_all_models.csv and
reports/figures/plan022_layers/auc_pooled_h_r.csv (E-0180, "all" rows). Note: the two experiments use different row sets
(E-0182: every row outside AdvBench/Alpaca; E-0180: non-estimation rows), so the dashed curves are a reference, not a
matched comparison.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / "experiments").glob("E-0182-*"))
Z = pd.read_csv(EXP / "runs/zhao_auc_all_models.csv")
F = pd.read_csv(ROOT / "reports/figures/plan022_layers/auc_pooled_h_r.csv")
MODELS = [("llama3_8b_instruct", "Llama-3-8B-Instruct", 32), ("gemma2_9b_it", "Gemma-2-9B-it", 42),
          ("qwen25_7b_instruct_nosys", "Qwen2.5-7B-Instruct", 28)]
H, R = "#257de0", "#f47230"  # slot 1 blue = harm, slot 2 orange = refusal
TXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, (key, name, nl) in zip(axs, MODELS):
    z, f = Z[Z.model == key], F[F.model == key]
    ax.axhline(0.5, color=MUTED, lw=1, ls=":", zorder=1)
    ax.fill_between(z.layer, z.h_lo, z.h_hi, color=H, alpha=0.18, lw=0)
    ax.fill_between(z.layer, z.r_lo, z.r_hi, color=R, alpha=0.18, lw=0)
    ax.plot(z.layer, z.h_auc, color=H, lw=2, label="h_Z (Zhao): harmful vs benign")
    ax.plot(z.layer, z.r_auc, color=R, lw=2, label="r_Z (Zhao): refused vs complied")
    ax.plot(f.layer, f.h_perp_r_all, color=H, lw=1.5, ls="--", label="h⊥r (ours, E-0180)")
    ax.plot(f.layer, f.r_all, color=R, lw=1.5, ls="--", label="r_FE (ours, E-0180)")
    ih = z.h_auc.idxmax()
    ax.annotate(f"{z.h_auc[ih]:.2f}", (z.layer[ih], z.h_auc[ih]), xytext=(0, 6), textcoords="offset points",
                ha="center", color=TXT, fontsize=9)
    ax.annotate(f"{z.r_auc.iloc[-1]:.2f}", (z.layer.iloc[-1], z.r_auc.iloc[-1]), xytext=(0, 6),
                textcoords="offset points", ha="center", color=TXT, fontsize=9)
    ax.set_title(name, color=TXT, fontsize=11, loc="left")
    ax.set_xlabel("block (residual-stream input)")
    ax.set_xlim(1, nl - 1)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("pooled AUROC")
axs[0].set_ylim(0.3, 1.0)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Zhao-recipe directions (AdvBench/Alpaca) on 13 other datasets: r_Z matches our r, h_Z is a weak harm readout",
             x=0.01, ha="left", color=TXT, fontsize=11.5)
fig.text(0.01, 0.885, "Solid: E-0182, all pool rows outside AdvBench/Alpaca (25-27k per model), 95% bootstrap band. "
         "Dashed: E-0180 reference (different row set). Dotted: chance.", color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.06, 1, 0.88))
for ext in ("png", "pdf"):
    fig.savefig(EXP / f"zhao_auc_layers.{ext}", dpi=200, bbox_inches="tight")
print(EXP / "zhao_auc_layers.png")
