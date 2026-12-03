"""PLAN-022: separation AUROC per layer for h_FE, h perp r and r_FE (source-label directions), three models.

h_FE: M1 = mean over estimation sources (WJB, CoCoNot, OR-Bench) of harm AUROC within source x refusal cells (n >= 20 per
side), activation at t_inst. r_FE: refusal AUROC within source x harm cells (n >= 20 per side), last token.
h perp r = h_k - (h_k . r_k) r_k (r at the same block), scored like h_FE. Evaluation rows of plan011_fe.py --srclabel;
values from plan022_auc_perp.py (h_FE and r_FE match metrics*_srclabel.json of E-0066 / E-0071 / E-0137 to 1e-6). Dotted verticals: k_h of h perp r (10/16/16; Qwen 16 primary by post hoc decision 2026-12-02, rule gave 13) and k_r (amendment A1: 11/17/17), alpha 8, span A.

    <llm-jb env>/bin/python scripts/plot_plan022_auc_layers.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures/plan022_layers"
MODELS = [("llama3_8b_instruct", "Llama-3-8B", "E-0066", 10, 11), ("gemma2_9b_it", "Gemma-2-9B", "E-0071", 16, 17),
          ("qwen25_7b_instruct_nosys", "Qwen2.5-7B", "E-0137", 16, 17)]  # fmt: skip
# shown as h = h_FE perp r_FE (same block) and r = r_FE; h_FE itself is not plotted (stays in the CSV)
SER = {"h_perp_r": ("#257de0", "o", "$h$: (HC, HR) vs (BC, BR)"), "r": ("#f47230", "s", "$r$: (HR, BR) vs (HC, BC)")}
SRC = Path("/mounts/work/lorenzo/llm-jb/plan022/auc_perp")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(m: str) -> pd.DataFrame:
    d = pd.read_csv(SRC / f"{m}.csv").sort_values("layer")
    assert (d.h - d.h_ref).abs().max() < 1e-4 and (d.r - d.r_ref).abs().max() < 1e-4
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, len(MODELS), figsize=(4.9 * len(MODELS), 3.6), sharey=True)
    rows = []
    for a, (m, title, eid, kh, kr) in zip(ax, MODELS):
        d = load(m)
        rows.append(d)
        a.axhline(.5, color="#9c9c9c", lw=1)
        for u in SER:
            col, mk, _ = SER[u]
            a.plot(d.layer, d[u], color=col, lw=2, marker=mk, ms=4.5, mec="white", mew=.6, zorder=3)
        for u, k in (("h_perp_r", kh), ("r", kr)):
            col = SER[u][0]
            a.axvline(k, color=col, lw=1.1, ls=":", alpha=.8)
            y = float(d.loc[d.layer == k, u].iloc[0])
            a.text(k + (-.4 if u != "r" else .4), .47, f"$k_{u[0]}$={k}\n{y:.2f}", ha="right" if u != "r" else "left",
                   va="bottom", fontsize=8.5, color=INK2)  # fmt: skip
        a.set_ylim(.45, 1.0)
        a.grid(axis="y", color=GRID, lw=.7)
        a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2, labelsize=9)
        a.set_title(title, fontsize=12, color=INK, pad=8)
        a.set_xlabel("block", fontsize=10, color=INK2)
    ax[0].set_ylabel("validation AUROC", fontsize=10.5, color=INK)
    hs = [plt.Line2D([], [], color=c, lw=2, marker=mk, ms=5, label=n) for c, mk, n in SER.values()]
    fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.5, 1.02), labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, .9))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"auc_per_layer_h_r.{e}", dpi=160, bbox_inches="tight")
    pd.concat(rows).to_csv(OUT / "auc_per_layer_h_r.csv", index=False)
    print(pd.concat(rows).groupby("model")[["h", "h_perp_r", "r"]].max())


if __name__ == "__main__":
    main()
