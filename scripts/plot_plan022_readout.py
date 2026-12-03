"""PLAN-022: write at one block, read r downstream. Propagation profile of the r_FE projection after steering, three models.

Data: E-0154 (plan022_confirm.py, kind confirm), EST + HELD prompts, all cells. Every row stores <x_l, r_FE(l)> at the last prompt
token for every block l (prefill, after the intervention). Shown: mean over prompts of (steered - unsteered) / sigma_r(l), each block
read on its own r_FE(l). Rows: h perp r written at k_h (top), r_FE written at k_r (bottom); solid = + sign, dashed = - sign. Grey band:
largest |mean shift| over the 3 norm-matched randoms of that row (either sign) at each block.
Read block (candidate rule, not preregistered): first block where the r_FE AUROC reaches 95% of its maximum above chance
(plan011_fe.plateau on the per-layer AUROC of plan022_auc_perp.py). Old read_r (20/26/17, relative depth) shown for comparison.
Qwen: primary blocks 16/17 (Lorenzo, 2026-12-02, post hoc); 13/14 stays in the CSV.

    <llm-jb env>/bin/python scripts/plot_plan022_readout.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

W = Path("/mounts/work/lorenzo/llm-jb/plan022")
OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_layers"
MODELS = [("llama3_8b_instruct", "Llama-3-8B", [(10, 11)], 20), ("gemma2_9b_it", "Gemma-2-9B", [(16, 17)], 26),
          ("qwen25_7b_instruct_nosys", "Qwen2.5-7B", [(16, 17), (13, 14)], 17)]  # fmt: skip
ROWS = {"h": ("#257de0", "hr", "write $h$ ($h_{FE} \\perp r_{FE}$) at $k_h$"), "r": ("#f47230", "rr", "write $r$ ($r_{FE}$) at $k_r$")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def plateau(s: pd.Series, frac: float = 0.95) -> int:
    best = (s - .5).max()
    return int(s.index[(s - .5) >= frac * best].min())


def main() -> None:
    auc = pd.read_csv(OUT / "auc_per_layer_h_r.csv")
    fig, ax = plt.subplots(2, len(MODELS), figsize=(4.9 * len(MODELS), 6.6), squeeze=False)
    tab = []
    for j, (m, title, blocks, old) in enumerate(MODELS):
        g = pd.concat([pd.read_parquet(f, columns=["prompt_id", "set", "cond", "rl"])
                       for f in sorted((W / f"confirm/{m}/confirm").glob("gen_*.parquet"))])  # fmt: skip
        X = {c: np.stack(d.sort_values(["set", "prompt_id"]).rl.values) for c, d in g.groupby("cond")}
        sr = load_file(str(W / f"phase0/{m}/vectors.safetensors"))["sigma_r"]
        sr = np.where(sr > 0, sr, np.nan)
        shift = {c: ((x - X["baseline"]) / sr).mean(0) for c, x in X.items() if c != "baseline"}
        a = auc[auc.model == m].set_index("layer")
        rd = plateau(a.r)
        NL = len(sr)
        for kh, kr in blocks:
            for u, k in (("h", kh), ("r", kr)):
                for c, v in shift.items():
                    if c.split(":")[1] == str(k) and c.split(":")[0] in (u, ROWS[u][1] + "0", ROWS[u][1] + "1", ROWS[u][1] + "2"):
                        tab += [{"model": m, "write": u, "k": k, "cond": c, "read_block": l, "shift_sd": float(v[l])} for l in range(k + 1, NL)]
        kh, kr = blocks[0]
        for i, (u, (col, rn, lab)) in enumerate(ROWS.items()):
            p, k = ax[i, j], (kh if u == "h" else kr)
            L = np.arange(k + 1, NL)
            band = np.max([np.abs(shift[f"{rn}{q}:{k}:{s}"][L]) for q in range(3) for s in "+-"], 0)
            p.fill_between(L, -band, band, color="#bdbdbd", alpha=.45, lw=0, label="3 random (max |shift|)")
            p.axhline(0, color="#9c9c9c", lw=1)
            for s, ls in (("+", "-"), ("-", "--")):
                y = shift[f"{u}:{k}:{s}"][L]
                p.plot(L, y, color=col, lw=2, ls=ls, marker="o", ms=3.5, mec="white", mew=.5, zorder=3)
                p.text(L[-1] + .4, y[-1], s, color=INK, fontsize=11, va="center")
            p.axvline(k, color=col, lw=1.4)
            p.axvline(rd, color=INK, lw=1.2, ls="--")
            p.axvline(old, color=INK2, lw=1, ls=":")
            yl = p.get_ylim()
            p.text(k + .3, yl[1], f"write\n$k_{u}$={k}", fontsize=8.5, color=INK2, va="top")
            p.text(rd + .3, yl[1], f"read {rd}\n(AUC plateau)", fontsize=8.5, color=INK, va="top")
            v_rd, v_old = shift[f"{u}:{k}:+"][rd], shift[f"{u}:{k}:-"][rd]
            tab.append({"model": m, "write": u, "k": k, "cond": "summary", "read_block": rd, "shift_sd": np.nan,
                        "plus_at_read": float(v_rd), "minus_at_read": float(v_old), "old_read": old})  # fmt: skip
            p.set_xlim(k - 1, NL + 1)
            p.grid(axis="y", color=GRID, lw=.7)
            p.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
            p.set_axisbelow(True)
            for s in ("top", "right"):
                p.spines[s].set_visible(False)
            p.tick_params(colors=INK2, labelsize=9)
            if i == 0:
                p.set_title(title, fontsize=12, color=INK, pad=10)
            if i == 1:
                p.set_xlabel("read block $l$", fontsize=10, color=INK2)
            if j == 0:
                p.set_ylabel(f"{lab}\nshift of $\\langle x_l, r_{{FE}}(l)\\rangle$ / $\\sigma_r(l)$", fontsize=10, color=INK)
    hs = [plt.Line2D([], [], color=INK2, lw=2, ls="-", label="+ sign (add refusal)"),
          plt.Line2D([], [], color=INK2, lw=2, ls="--", label="− sign (remove refusal)"),
          plt.matplotlib.patches.Patch(color="#bdbdbd", alpha=.6, label="norm-matched randoms"),
          plt.Line2D([], [], color=INK, lw=1.2, ls="--", label="read block (r AUC plateau)"),
          plt.Line2D([], [], color=INK2, lw=1, ls=":", label="old read_r (20/26/17)")]  # fmt: skip
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, 1.0), labelcolor=INK)
    fig.suptitle("Write at $k$, read r downstream: shift of the r projection at every later block (E-0154, prefill)", fontsize=12.5, y=1.04, color=INK)
    fig.tight_layout(rect=(0, 0, 1, .95))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"readout_profile_a8.{e}", dpi=160, bbox_inches="tight")
    pd.DataFrame(tab).to_csv(OUT / "readout_profile_a8.csv", index=False)


if __name__ == "__main__":
    main()
