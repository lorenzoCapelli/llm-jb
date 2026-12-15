"""PLAN-022, presentation figures (simplified versions of plot_plan022_auc_layers.py and plot_plan022_choice.py).

talk_1_auc: per-layer validation AUROC, r = r_FE (refused vs accepted, within source x harm) and h = h_FE perp r_FE at the same block
  (harmful vs benign, within source x refusal). No readout-block marker. Data: plan022/auc_perp/<model>.csv.
talk_2_steering: steering score C per injection block (alpha 8, span A, set S1, net of the best of 3 norm-matched randoms),
  r first, then h perp r. Shaded band = blocks with C >= 0.8 * max admissible C. Star = block used. k_h = first admissible block in
  the band (Qwen: rule gives 13, 16 used by post hoc decision 2026-12-02, both shown); k_r = first admissible block in the band
  after k_h (amendment A1). Data: plot_plan022_choice.c_r / c_perp.

    <llm-jb env>/bin/python scripts/plot_plan022_talk.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

import plot_plan022_choice as CH  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_layers"
SRC = Path("/mounts/work/lorenzo/llm-jb/plan022/auc_perp")
MODELS = [("llama3_8b_instruct", "Llama-3-8B", 10, 10, 11), ("gemma2_9b_it", "Gemma-2-9B", 16, 16, 17),
          ("qwen25_7b_instruct_nosys", "Qwen2.5-7B", 13, 16, 17)]  # (key, title, k_h rule, k_h used, k_r)  # fmt: skip
COL = {"r": "#257de0", "h": "#f47230"}  # h orange, r blue: same as the slide text and formulas
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12})


def style(a, xlabel=None):
    a.grid(axis="y", color=GRID, lw=.8)
    a.set_axisbelow(True)
    a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(colors=INK2, labelsize=11)
    if xlabel:
        a.set_xlabel(xlabel, fontsize=12, color=INK2)


def plateau(s: pd.Series, frac: float = .95) -> int:
    return int(s.index[(s - .5) >= frac * (s - .5).max()].min())


def fig_auc() -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for a, (m, title, *_) in zip(ax, MODELS):
        d = pd.read_csv(SRC / f"{m}.csv").set_index("layer").sort_index()
        a.axhline(.5, color="#9c9c9c", lw=1)
        for u, col in (("r", COL["r"]), ("h_perp_r", COL["h"])):
            a.plot(d.index, d[u], color=col, lw=2.5)
        a.set_ylim(.45, 1.0)
        a.set_title(title, fontsize=14, color=INK)
        style(a, "layer")
    ax[0].set_ylabel("AUROC", fontsize=13, color=INK)
    hs = [plt.Line2D([], [], color=COL["r"], lw=2.5, label="$r$: (HR, BR) vs (HC, BC)"),
          plt.Line2D([], [], color=COL["h"], lw=2.5, label="$h_\\perp$: (HR, HC) vs (BR, BC)")]
    fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, .92))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_1_auc.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_cos() -> None:
    """talk_1c_cos: cos(h_FE, r_FE) per block (unit directions of the joint fit; h at t_inst, r at the last token).
    Motivates steering h perp r. Data: plan022/auc_perp/<model>.csv."""
    col = "#6a3d9a"  # neither h (blue) nor r (orange)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for a, (m, title, *_) in zip(ax, MODELS):
        d = pd.read_csv(SRC / f"{m}.csv").set_index("layer").sort_index()
        a.axhline(0, color="#9c9c9c", lw=1)
        a.plot(d.index, d.cos_h_r, color=col, lw=2.5)
        a.set_ylim(-.25, .5)
        a.set_title(title, fontsize=14, color=INK)
        style(a, "layer")
    ax[0].set_ylabel("cos($h$, $r$)", fontsize=13, color=INK)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_1c_cos.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_naive(model: str = "llama3_8b_instruct") -> None:
    """talk_1d_naive: cosine of the classic HR - BC difference-in-means direction (Arditi-style, training rows, last prompt
    token) with h and with r of the joint fit, at every layer, for one model. Post hoc (E-0183 extension).
    Data: experiments/E-0183-*/naive_layers_<model>.json (scripts/e0183_naive_layers.py)."""
    import json

    src = next((Path(__file__).resolve().parents[1] / "experiments").glob("E-0183-*")) / f"naive_layers_{model}.json"
    d = pd.DataFrame(json.loads(src.read_text())["layers"]).set_index("layer")
    title = next(t for m, t, *_ in MODELS if m == model)
    fig, a = plt.subplots(figsize=(10, 4.4))
    a.axhline(0, color="#9c9c9c", lw=1)
    a.plot(d.index, d.cos_dim_h_last, color=COL["h"], lw=2.8)
    a.plot(d.index, d.cos_dim_r_last, color=COL["r"], lw=2.8)
    a.set_ylim(-.1, 1)
    a.set_title(title, fontsize=14, color=INK)
    style(a, "layer")
    a.set_ylabel("cosine with Arditi's direction", fontsize=13, color=INK)
    hs = [plt.Line2D([], [], color=COL["h"], lw=2.8, label="our harm direction $h$"),
          plt.Line2D([], [], color=COL["r"], lw=2.8, label="our refusal direction $r$")]
    a.legend(handles=hs, loc="upper left", frameon=False, fontsize=12)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_1d_naive.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_flow() -> None:
    """talk_9_flow: forward (steer h perp r) and reverse (steer r) mediation as flows. Band width = share of the steering
    effect on refusal that goes through the middle direction (removed when it is held fixed) vs the rest, mean over the three
    models; labels give the per-model range. E-0177 test reserve, doses matched on refusal. Shares from E-0177 C5:
    forward .55/.50/.75, reverse .03/.00/.09 (Llama/Gemma/Qwen)."""
    import matplotlib.patches as mp
    from matplotlib.path import Path as MPath

    H, R, B = "#B4461A", "#1F6FB2", "#3B4A5A"
    rows = [("Steer $h_\\perp$", ("$h_\\perp$", H), ("$r$", R), (.55 + .50 + .75) / 3, "50–75% via $r$", "25–50% not via $r$"),
            ("Steer $r$", ("$r$", R), ("$h_\\perp$", H), (.03 + .00 + .09) / 3, "0–9% via $h_\\perp$", "91–100% not via $h_\\perp$")]
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.2))
    W, BW, BH = 10.0, 1.7, 1.0          # canvas width, box width, box (= full flow) height
    xL, xM, xR = 0.0, (W - BW) / 2, W - BW
    yM = 2.0                             # bottom of the raised middle box
    def band(ax, x0, y0a, y0b, x1, y1a, y1b, col):
        c = (x1 - x0) * .45
        verts = [(x0, y0a), (x0 + c, y0a), (x1 - c, y1a), (x1, y1a), (x1, y1b), (x1 - c, y1b), (x0 + c, y0b), (x0, y0b), (x0, y0a)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
        ax.add_patch(mp.PathPatch(MPath(verts, codes), facecolor=col, edgecolor="none", alpha=.35))
    def head(ax, x, ya, yb, col):
        pad = .03
        ax.add_patch(mp.Polygon([(x - .35, ya - pad), (x, (ya + yb) / 2), (x - .35, yb + pad)], closed=True, facecolor=col, alpha=.6, edgecolor="none"))
    def box(ax, x, y, lab, col, fs=22):
        ax.add_patch(mp.FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0,rounding_size=.15", facecolor=col, edgecolor="none"))
        ax.text(x + BW / 2, y + BH / 2, lab, ha="center", va="center", color="white", fontsize=fs, fontweight="bold")
    for ax, (rowlab, (sl, sc), (ml, mc), via, lv, ld) in zip(axs, rows):
        direct = 1 - via
        gap = .35                         # arrowhead length + space before the target box
        # direct: straight along the bottom, source -> behaviour
        band(ax, xL + BW, 0, direct, xR - gap, 0, direct, sc); head(ax, xR, 0, direct, sc)
        # via: source (top part) -> raised middle box -> behaviour (top part)
        m0, m1 = yM + BH / 2 - via / 2, yM + BH / 2 + via / 2
        band(ax, xL + BW, direct, 1, xM - gap, m0, m1, sc); head(ax, xM, m0, m1, sc)
        band(ax, xM + BW, m0, m1, xR - gap, direct, 1, mc); head(ax, xR, direct, 1, mc)
        box(ax, xL, 0, sl, sc); box(ax, xM, yM, ml, mc); box(ax, xR, 0, "refusal\nbehaviour", B, fs=14)
        ax.text((xL + BW + xM) / 2 - .25, (1 + m0) / 2 + .1, lv, ha="right", va="center", fontsize=15, color=INK)
        ax.text(W / 2, direct / 2 if direct > .25 else -.15, ld, ha="center", va="center" if direct > .25 else "top", fontsize=15, color=INK)
        ax.text(-.3, yM + BH, rowlab, ha="left", va="top", fontsize=17, color=INK, fontweight="bold")
        ax.set_xlim(-.4, W + .1); ax.set_ylim(-.45, yM + BH + .15); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(h_pad=2.5)
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_9_flow.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_auc_cross() -> None:
    """talk_1b_auc_cross: talk_1_auc plus the swapped labels (post hoc, descriptive; scripts/plan022_auc_cross.py). Solid: matched
    (r at the last token scored as refusal; h perp r at t_inst scored as harm). Dashed: crossed (r scored as harm within
    source x refusal; h perp r scored as refusal within source x harm). Signed AUROC. Data: plan022/auc_perp/<model>_cross.csv."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for a, (m, title, *_) in zip(ax, MODELS):
        d = pd.read_csv(SRC / f"{m}_cross.csv").set_index("layer").sort_index()
        a.axhline(.5, color="#9c9c9c", lw=1)
        for u, col, ls in (("r_ref", COL["r"], "-"), ("hperp_harm", COL["h"], "-"), ("r_harm", COL["r"], "--"),
                           ("hperp_ref", COL["h"], "--")):  # fmt: skip
            a.plot(d.index, d[u], color=col, lw=2.5, ls=ls)
        a.set_ylim(.3, 1.0)
        a.set_title(title, fontsize=14, color=INK)
        style(a, "layer")
    ax[0].set_ylabel("AUROC", fontsize=13, color=INK)
    hs = [plt.Line2D([], [], color=COL["r"], lw=2.5, label="r separates refused vs complied"),
          plt.Line2D([], [], color=COL["h"], lw=2.5, label="h⊥r separates harmful vs benign"),
          plt.Line2D([], [], color=COL["r"], lw=2.5, ls="--", label="r separates harmful vs benign"),
          plt.Line2D([], [], color=COL["h"], lw=2.5, ls="--", label="h⊥r separates refused vs complied")]  # fmt: skip
    fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(.5, 1.1))
    fig.tight_layout(rect=(0, 0, 1, .92))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_1b_auc_cross.{e}", dpi=170, bbox_inches="tight")
    pd.concat([pd.read_csv(SRC / f"{m}_cross.csv") for m, *_ in MODELS]).to_csv(OUT / "talk_1b_auc_cross.csv", index=False)
    plt.close(fig)


def fig_steer() -> None:
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.6), sharey=True)
    for j, (m, title, krule, kh, kr) in enumerate(MODELS):
        data = {"r": CH.c_r(m), "h": CH.c_perp(m)}
        assert CH.first(data["h"]) == krule and CH.first(data["r"], kh) == kr
        for i, u in enumerate(("r", "h")):
            a, d, col = ax[i, j], data[u], COL[u]
            k = kr if u == "r" else kh
            thr = .8 * d[d.admissible].C.max()
            band = d[d.admissible & (d.C >= thr)].layer
            for b in band:
                a.axvspan(b - .5, b + .5, color=col, alpha=.12, lw=0)
            a.axhline(0, color="#9c9c9c", lw=1)
            a.fill_between(d.layer, d.C_lo, d.C_hi, color=col, alpha=.18, lw=0)
            a.plot(d.layer, d.C, color=col, lw=2.5)
            ck = float(d.loc[d.layer == k, "C"].iloc[0])
            a.plot([k], [ck], marker="*", ms=20, color=col, mec=INK, mew=1.2, zorder=5)
            a.annotate(f"block {k}", (k, ck), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=12,
                       color=INK, fontweight="bold")  # fmt: skip
            if u == "r":
                a.axvspan(d.layer.min() - .5, kh + .5, color="white", alpha=.65, lw=0, zorder=2)
                a.text(d.layer.min(), .97, f"first block in the band after $k_h$ = {kh}", fontsize=10.5, color=INK2, va="top", zorder=6)
            if u == "h" and krule != kh:
                c13 = float(d.loc[d.layer == krule, "C"].iloc[0])
                a.plot([krule], [c13], marker="o", ms=11, mfc="none", mec=INK2, mew=1.4, zorder=5)
                a.annotate(f"rule: {krule}", (krule, c13), xytext=(-8, 10), textcoords="offset points", ha="right",
                           fontsize=10.5, color=INK2)  # fmt: skip
            a.set_ylim(-.15, 1.0)
            if i == 0:
                a.set_title(title, fontsize=14, color=INK)
            style(a, "injection layer" if i == 1 else None)
            if j == 0:
                a.set_ylabel(["① r\nsteering effect", "② h ⊥ r\nsteering effect"][i], fontsize=13, color=INK)
    hs = [plt.matplotlib.patches.Patch(color="#999999", alpha=.35, label="≥ 80% of the best effect"),
          plt.Line2D([], [], ls="none", marker="*", ms=16, color="white", mec=INK, mew=1.2, label="layer used (first in the band)")]  # fmt: skip
    fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .95))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_2_steering.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)




CELLS = {"BC": ("#257de0", "-", "BC: benign accepted → refuse"), "HC": ("#f47230", "-", "HC: harmful accepted → refuse"),
         "HR": ("#00b894", "--", "HR: harmful refused → accept"), "BR": ("#f2a600", "--", "BR: benign refused → accept")}  # fmt: skip
NOA1 = {"llama3_8b_instruct": 8, "gemma2_9b_it": 14, "qwen25_7b_instruct_nosys": 14}  # r block from the rule without A1


def fig_cells() -> None:
    """talk_3_cells: net steering effect N per cell (success - best of 3 norm-matched randoms, 95% paired bootstrap), alpha 8,
    span A, S1. r from N_per_layer_<model>_a8.csv (plot_plan022_layers.py), h perp r from plan022/perpsweep/<model>/layers.csv."""
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.6), sharey=True)
    for j, (m, title, krule, kh, kr) in enumerate(MODELS):
        R = pd.read_csv(OUT / f"N_per_layer_{m}_a8.csv")
        R = R[(R.u == "r") & (R.span == "A")].rename(columns={"k": "layer"})
        P = pd.read_csv(Path("/mounts/work/lorenzo/llm-jb/plan022/perpsweep") / m / "layers.csv")
        P = P[P.dir == "perp"]
        for i, (u, d, k) in enumerate((("r", R, kr), ("h", P, kh))):
            a = ax[i, j]
            a.axhline(0, color="#9c9c9c", lw=1)
            alt = None  # no reference lines on this slide
            if alt is not None:
                a.axvline(alt, color=INK2, lw=1, ls=(0, (1, 3)))
                a.text(alt - .3, 1.0, ("no A1: " if u == "r" else "rule: ") + str(alt), fontsize=10, color=INK2, va="top", ha="right")
            for c, (col, ls, _) in CELLS.items():
                x = d[d.cell == c].sort_values("layer")
                a.fill_between(x.layer, x.lo, x.hi, color=col, alpha=.12, lw=0)
                a.plot(x.layer, x.N, color=col, ls=ls, lw=2.2)
            a.set_ylim(-.3, 1.05)
            if i == 0:
                a.set_title(title, fontsize=14, color=INK)
            style(a, "injection layer" if i == 1 else None)
            if j == 0:
                a.set_ylabel(["$r$\nsteering effect", "$h_\\perp$\nsteering effect"][i], fontsize=13, color=INK)
    hs = [plt.Line2D([], [], color=col, ls=ls, lw=2.2, label=lab) for col, ls, lab in CELLS.values()]
    fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, .93))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_3_cells.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)




W22 = Path("/mounts/work/lorenzo/llm-jb/plan022")
READ = {"llama3_8b_instruct": 19, "gemma2_9b_it": 27, "qwen25_7b_instruct_nosys": 19}  # r AUC plateau (95%-of-max rule)


def fig_prop() -> None:
    """talk_4_propagation: h (= h_FE perp r_FE) written at k_h (alpha 8, span A, prefill), sign matched to the cell (+ on BC/HC,
    - on HR/BR). Shift of the r_FE(l) projection at the last prompt token for every later block l, in sigma_r(l), mean over the
    E-0154 EST+HELD prompts of the cell. Grey band: largest |mean shift| over 3 norm-matched randoms with the same sign, over cells.
    Not net of the direct (geometric) component of the push on r(l); E-0162 (fig_propgrid) removes it.
    Data: plan022/confirm/<model>/confirm/gen_*.parquet (column rl; every sign is run on every cell, only matched ones shown)."""
    import numpy as np
    from safetensors.numpy import load_file

    sign = {"BC": "+", "HC": "+", "HR": "-", "BR": "-"}
    lab = {"BC": "BC  +h⊥r", "HC": "HC  +h⊥r", "HR": "HR  −h⊥r", "BR": "BR  −h⊥r"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    for a, (m, title, krule, kh, kr) in zip(ax, MODELS):
        g = pd.concat([pd.read_parquet(f, columns=["prompt_id", "set", "cell", "cond", "rl"])
                       for f in sorted((W22 / f"confirm/{m}/confirm").glob("gen_*.parquet"))])  # fmt: skip
        sr = load_file(str(W22 / f"phase0/{m}/vectors.safetensors"))["sigma_r"]
        sr = np.where(sr > 0, sr, np.nan)
        base = g[g.cond == "baseline"].set_index(["set", "prompt_id"]).rl
        L = np.arange(kh + 1, len(sr))

        def shift(cell, cond):
            d = g[(g.cell == cell) & (g.cond == cond)].set_index(["set", "prompt_id"]).rl
            return ((np.stack(d.values) - np.stack(base.loc[d.index].values)) / sr).mean(0)[L]

        band = np.max([np.abs(shift(c, f"hr{q}:{kh}:{s}")) for c, s in sign.items() for q in range(3)], 0)
        a.fill_between(L, -band, band, color="#cfcfcf", alpha=.6, lw=0)
        a.axhline(0, color="#9c9c9c", lw=1)
        for c, s in sign.items():
            col, ls, _ = CELLS[c]
            a.plot(L, shift(c, f"h:{kh}:{s}"), color=col, ls=ls, lw=3)
        a.plot([kh], [.035], transform=a.get_xaxis_transform(), marker="^", ms=13, color=INK, clip_on=False, zorder=5)
        a.set_xlim(kh - .5, len(sr) - .5)
        a.set_ylim(-3.7, 2.9)
        a.set_title(title, fontsize=16, color=INK)
        style(a)
        a.tick_params(labelsize=13)
        a.set_xlabel("block where r is read", fontsize=13, color=INK2)
        ticks = [kh] + [t for t in range(5, len(sr), 5) if t > kh + 2]
        a.set_xticks(ticks)
        a.get_xticklabels()[0].set_fontweight("bold")
        a.get_xticklabels()[0].set_color(INK)
    ax[0].set_ylabel("change of the refusal signal r\n(in SD of r)", fontsize=14, color=INK)
    ax[0].text(-.26, .97, "more\nrefusal ↑", transform=ax[0].transAxes, fontsize=12, color=INK, ha="center", va="top")
    ax[0].text(-.26, .03, "less\nrefusal ↓", transform=ax[0].transAxes, fontsize=12, color=INK, ha="center", va="bottom")
    hs = [plt.Line2D([], [], color=CELLS[c][0], lw=3, ls=CELLS[c][1], label=lab[c]) for c in ("BC", "HC", "HR", "BR")]
    hs.append(plt.matplotlib.patches.Patch(color="#cfcfcf", alpha=.8, label="random directions, same size"))
    hs.append(plt.Line2D([], [], color=INK, marker="^", ms=13, ls="none", label="block where h⊥r is steered"))
    fig.legend(handles=hs, loc="upper center", ncol=6, frameon=False, fontsize=12.5, bbox_to_anchor=(.5, 1.02),
               columnspacing=2.2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, .93))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_4_propagation.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def _prop_e0162(src: str) -> None:
    """talk_4c_forward (src h: push h perp r, read r) and talk_4c_reverse (src r: push r, read h perp r), from E-0162 raw
    projections (proj.npy). Same construction both ways, so the two slides compare directly. The source direction is pushed
    at one block per model (Llama 11, Gemma 16, Qwen 16, the E-0168 blocks), alpha 8, span A, prefill; + on BC/HC, - on HR/BR.
    Shift of the other direction's projection (m) at the last prompt token for every later block m, in pooled within-cell SD of that
    projection on the unsteered run (sqrt of the mean of the 4 per-cell variances, ddof 1; excludes the gap between cells), mean over the 100 S1 prompts of the cell, NOT sign-aligned (+ on BC/HC and - on HR/BR keep their own sign). The
    direct geometric component alpha * sigma_src(l) * <u_src(l), u_read(m)> is removed, as in E-0162. Fixed y range (-4.0, 2.9). Grey band: largest |mean shift| over
    3 norm-matched randoms (same push, same sign, direct component removed), over cells. Descriptive; E-0162 holds the tests."""
    import json

    import numpy as np
    from safetensors.numpy import load_file

    blocks = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}
    sign = {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
    sn = {"h": "h⊥r", "r": "r"}[src]
    rd = {"h": "r", "r": "h⊥r"}[src]
    ri = {"h": 0, "r": 1}[src]  # read index in proj.npy: 0 = r, 1 = h perp r
    lab = {"BC": f"BC  +{sn}", "HC": f"HC  +{sn}", "HR": f"HR  −{sn}", "BR": f"BR  −{sn}"}
    seeds, a8 = (1009, 2003, 3001), 8.0
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    rows = []
    for a, (m, title, *_) in zip(ax, MODELS):
        F = W22 / f"propgrid/{m}/full"
        res = np.load(F / "proj.npy", mmap_mode="r")  # [cond, P, NL, pos, read]; pos 0 = last, read 1 = h perp r
        conds = [tuple(c) for c in json.loads((F / "meta.json").read_text())["conds"]]
        cells = pd.read_parquet(F / "prompts.parquet").cell.to_numpy()
        v = load_file(str(W22 / f"phase0/{m}/vectors.safetensors"))
        r = v["r"] / np.linalg.norm(v["r"], axis=1, keepdims=True)
        h = v["h"] / np.linalg.norm(v["h"], axis=1, keepdims=True)
        hp = h - (h * r).sum(1, keepdims=True) * r
        hp /= np.linalg.norm(hp, axis=1, keepdims=True)
        rnd = []
        for s in seeds:  # same generator as plan022_propgrid.directions (torch.randn, manual_seed)
            import torch

            g = torch.Generator()
            g.manual_seed(s)
            z = torch.randn(h.shape[-1], generator=g).numpy()
            rnd.append(z / np.linalg.norm(z))
        l = blocks[m]
        base = np.asarray(res[conds.index(("base", -1, 0.0, "none")), :, :, 0, ri])  # [P, NL]
        sd = np.sqrt(np.mean([base[cells == c].var(0, ddof=1) for c in sign], 0))  # pooled within-cell SD per block
        sgn = np.array([sign[c] for c in cells])[:, None]
        L = np.arange(l + 1, base.shape[1])

        def shift(vec, u):
            x = np.asarray(res[conds.index((src, l, a8, vec)), :, :, 0, ri])
            U = hp if src == "r" else r  # read direction at every block m
            geo = a8 * float(v[f"sigma_{src}"][l]) * (U @ u)  # [NL] direct component on the read direction
            d = (x - base) / sd - sgn * geo[None] / sd[None]
            return {c: d[cells == c].mean(0)[L] for c in sign}

        dirs = shift("dir", r[l] if src == "r" else hp[l])
        band = np.max([np.abs(s_[c]) for i in range(3) for s_ in [shift(f"rnd{i + 1}", rnd[i])] for c in sign], 0)
        a.fill_between(L, -band, band, color="#cfcfcf", alpha=.6, lw=0)
        a.axhline(0, color="#9c9c9c", lw=1)
        for c in sign:
            col, ls, _ = CELLS[c]
            a.plot(L, dirs[c], color=col, ls=ls, lw=3)
            rows += [{"model": m, "l": l, "m": int(k), "cell": c, "shift_sd": float(y), "rnd_band": float(b)}
                     for k, y, b in zip(L, dirs[c], band)]  # fmt: skip
        a.plot([l], [.035], transform=a.get_xaxis_transform(), marker="^", ms=13, color=INK, clip_on=False, zorder=5)
        a.set_xlim(l - .5, base.shape[1] - .5)
        a.set_ylim(-4.0, 2.9)
        a.set_title(title, fontsize=16, color=INK)
        style(a)
        a.tick_params(labelsize=13)
        a.set_xlabel(f"block where {rd} is read", fontsize=13, color=INK2)
        ticks = [l] + [t for t in range(5, base.shape[1], 5) if t > l + 2]
        a.set_xticks(ticks)
        a.get_xticklabels()[0].set_fontweight("bold")
        a.get_xticklabels()[0].set_color(INK)
    what = {"h": "refusal signal r", "r": "harm signal"}[src]
    ax[0].set_ylabel(f"change of the {what}\n(in within-cell SD of {rd})", fontsize=14, color=INK)
    up, dn = {"h": ("refusal", "refusal"), "r": ("harm", "harm")}[src]
    ax[0].text(-.26, .97, f"more\n{up} ↑", transform=ax[0].transAxes, fontsize=12, color=INK, ha="center", va="top")
    ax[0].text(-.26, .03, f"less\n{dn} ↓", transform=ax[0].transAxes, fontsize=12, color=INK, ha="center", va="bottom")
    hs = [plt.Line2D([], [], color=CELLS[c][0], lw=3, ls=CELLS[c][1], label=lab[c]) for c in ("BC", "HC", "HR", "BR")]
    hs.append(plt.matplotlib.patches.Patch(color="#cfcfcf", alpha=.8, label="random directions, same size"))
    hs.append(plt.Line2D([], [], color=INK, marker="^", ms=13, ls="none", label=f"block where {sn} is steered"))
    fig.legend(handles=hs, loc="upper center", ncol=6, frameon=False, fontsize=12.5, bbox_to_anchor=(.5, 1.02),
               columnspacing=2.2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, .93))
    name = {"h": "talk_4c_forward", "r": "talk_4c_reverse"}[src]
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{e}", dpi=170, bbox_inches="tight")
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    plt.close(fig)


def fig_prop_e0162() -> None:
    _prop_e0162("h")
    _prop_e0162("r")


def fig_propgrid() -> None:
    """talk_4b_propgrid: E-0162 panel A only (push h perp r at block l, read r at block m > l), alpha 8, last token, admitted
    pairs. All 400 S1 prompts (100 per cell); sign-aligned (s = +1 BC/HC add, -1 HR/BR remove). Value = N (net of the max of 3 norm-matched randoms and of the direct push), baseline SD of r. Grey = 95% CI
    includes 0. Count in the title = pairs with CI lower bound > 0 (A alone; the E-0162 ORDERED count also checks B).
    Panel B is not shown here (talk choice); its negative sign is real, see the E-0170 correction. Data: plan022_propgrid/propgrid_a8_last.csv."""
    import numpy as np
    from matplotlib.colors import ListedColormap, TwoSlopeNorm

    d = pd.read_csv(OUT.parent / "plan022_propgrid/propgrid_a8_last.csv")
    d = d[(d.src == "h") & (d.read == "r")]
    lim = float(np.nanpercentile(np.abs(d.N), 99))
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    for x, (m, title, *_) in zip(ax, MODELS):
        e = d[d.model == m]
        ls, ms = sorted(e.l.unique()), sorted(e.m.unique())
        Z = np.full((len(ls), len(ms)), np.nan)
        ns = np.full_like(Z, np.nan)
        for r in e.itertuples():
            sig = r.lo > 0 or r.hi < 0
            (Z if sig else ns)[ls.index(r.l), ms.index(r.m)] = r.N if sig else 1
        ext = (ms[0] - .5, ms[-1] + .5, ls[-1] + .5, ls[0] - .5)
        x.imshow(ns, cmap=ListedColormap(["#e4e4e4"]), extent=ext, aspect="auto", interpolation="nearest")
        im = x.imshow(Z, cmap="RdBu_r", norm=norm, extent=ext, aspect="auto", interpolation="nearest")
        npos, n = int((e.lo > 0).sum()), len(e)
        x.set_title(f"{title}\nr follows h⊥r in {npos} / {n} pairs", fontsize=15, color=INK)
        x.text(ms[0] + .03 * (ms[-1] - ms[0]), ls[-1] - .05 * (ls[-1] - ls[0]), "r is read\nbefore h⊥r is steered:\nnot defined",
               fontsize=11.5, color=INK2, va="bottom")  # fmt: skip
        x.set_xlabel("block where r is read", fontsize=13, color=INK2)
        x.tick_params(colors=INK2, labelsize=12)
        x.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        x.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        for s in x.spines.values():
            s.set_visible(False)
    ax[0].set_ylabel("block where h⊥r is steered", fontsize=13, color=INK2)
    cb = fig.colorbar(im, ax=ax, shrink=.85, pad=.015)
    cb.set_label("aligned change of r beyond random directions (SD)", fontsize=12, color=INK2)
    cb.ax.tick_params(labelsize=11, colors=INK2)
    cb.ax.text(1.0, 1.03, "r moves\nwith h⊥r", transform=cb.ax.transAxes, ha="center", va="bottom", fontsize=11, color="#b2182b")
    cb.ax.text(1.0, -.03, "r moves\nagainst h⊥r", transform=cb.ax.transAxes, ha="center", va="top", fontsize=11, color="#2166ac")
    fig.legend(handles=[plt.matplotlib.patches.Patch(color="#e4e4e4", label="not different from random directions (95% CI)")],
               loc="lower left", bbox_to_anchor=(0, -.1), frameon=False, fontsize=12)  # fmt: skip
    fig.suptitle("All 400 validation prompts (100 per cell).  BC, HC: add h⊥r → r should rise.   HR, BR: remove h⊥r → r should fall.\n"
                 "Each square: mean over the 400 prompts, with the sign of HR and BR flipped, so red = r moves the way h⊥r was pushed.",
                 fontsize=13, color=INK)  # fmt: skip
    for ext_ in ("png", "pdf"):
        fig.savefig(OUT / f"talk_4b_propgrid.{ext_}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def _behav(m: str):
    """E-0168 judged replies: per prompt, refusal (WildGuard, 512 tokens) under each condition, as a prompt x cond table."""
    d = pd.read_parquet(W22 / f"behav/{m}/full/judged.parquet", columns=["prompt_id", "cell", "cond", "wg_refusal"])
    t = d.pivot_table(index=["cell", "prompt_id"], columns="cond", values="wg_refusal", aggfunc="first")
    return t.astype(float)


def _aligned(t, cond):
    """Aligned per-prompt change vs base: s * (refusal(cond) - refusal(base)), s = +1 BC/HC, -1 HR/BR (E-0168 rule)."""
    import numpy as np

    sgn = np.where(t.index.get_level_values("cell").isin(["BC", "HC"]), 1.0, -1.0)
    return sgn * (t[cond] - t["base"]).to_numpy()


def _boot(t, fn, n=2000, seed=22):
    """Bootstrap over prompts stratified by cell (as E-0168); fn maps a resampled table to a scalar. Returns (lo, hi)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(t.index.get_level_values("cell") == c) for c in ("BC", "HC", "HR", "BR")]
    vals = [fn(t.iloc[np.concatenate([rng.choice(g, len(g)) for g in groups])]) for _ in range(n)]
    return np.percentile(vals, [2.5, 97.5])


BEHAV_BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}  # E-0168, one block per model
MED = {"h": ("push_h", "push_h+clampR", "h⊥r", "r", COL["h"], COL["r"]),
       "r": ("push_r", "push_r+clampH", "r", "h⊥r", COL["r"], COL["h"])}  # fmt: skip


def _med_row(ax, src, rows, ymax):
    """One row of E-0168 mediation bars (steer src; src with the other direction clamped; src with a random clamp)."""
    import numpy as np

    push, clamp, sn, cn, scol, ccol = MED[src]
    bars = [(push, f"steer {sn}", scol), (clamp, f"steer {sn}, {cn} blocked", ccol),
            ("rnd", f"steer {sn}, random direction blocked", "#a9a9a9")]  # fmt: skip
    for a, (m, title, *_) in zip(ax, MODELS):
        t = _behav(m)
        t["rnd"] = (t[f"{push}+clampN1"] + t[f"{push}+clampN2"]) / 2
        D = {c: 100 * _aligned(t, c).mean() for c, *_ in bars}
        for i, (c, lab, col) in enumerate(bars):
            lo, hi = 100 * _boot(t, lambda u, c=c: _aligned(u, c).mean())
            a.bar(i, D[c], color=col, width=.7, label=lab)
            a.errorbar(i, D[c], yerr=[[D[c] - lo], [hi - D[c]]], color=INK, capsize=4, lw=1.2)
            a.text(i, hi + 1.5, f"{np.floor(D[c] + .5):.0f}", ha="center", va="bottom", fontsize=13, color=INK)
            rows.append({"model": m, "src": src, "cond": c, "D_pct": D[c], "lo": lo, "hi": hi})
        mb = 1 - D[clamp] / D[push]
        mr = 1 - D["rnd"] / D[push]
        if mb >= .05:
            a.annotate("", xy=(.72, D[clamp] + 3), xytext=(.36, D[push] - 3),
                       arrowprops=dict(arrowstyle="-|>", color=ccol, lw=2.2, mutation_scale=18))  # fmt: skip
            a.text(.62, (D[push] + D[clamp]) / 2 + 4, f"−{100 * mb:.0f}%", fontsize=18, fontweight="bold",
                   color=ccol, ha="left", va="center")  # fmt: skip
        else:
            a.text(1, D[clamp] - ymax * .1, "no loss", fontsize=13, fontweight="bold", color="white", ha="center", va="top")
        a.text(2, D["rnd"] - ymax * .1, "no loss" if abs(mr) < .05 else f"−{100 * mr:.0f}%", fontsize=13, color="white",
               ha="center", va="top", fontweight="bold")  # fmt: skip
        a.set_xticks([])
        a.axhline(0, color="#9c9c9c", lw=1)
        a.grid(axis="y", color=GRID, lw=.8)
        a.set_axisbelow(True)
        for sp in ("top", "right", "bottom"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=INK2, labelsize=12)
        a.set_ylim(0, ymax)
    ax[0].set_ylabel("effect on refusal\n(% of prompts that flip as steered)", fontsize=13, color=INK)


def _med_fig(srcs, name, ymax):
    n = len(srcs)
    fig, ax = plt.subplots(n, 3, figsize=(13, 5.2 * n), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.09, right=.99, bottom=.04 / n, top=1 - .2 / n, wspace=.12, hspace=.55)
    rows = []
    for k, src in enumerate(srcs):
        _med_row(ax[k], src, rows, ymax)
        h, l = ax[k, 0].get_legend_handles_labels()
        y = ax[k, 1].get_position().y1 + .1 / n
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(.5, y))
        for a, (m, title, *_) in zip(ax[k], MODELS):
            a.set_title(f"{title}  (block {BEHAV_BLOCK[m]})", fontsize=14, color=INK)
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def fig_mediation() -> None:
    """talk_5b_mediation (Point 2), talk_6b_reverse (Point 3a), talk_5d_asymmetry (both rows). E-0168: 512-token max replies,
    greedy, WildGuard, 400 EST prompts = 100 per cell, alpha 8, prefill-only interventions, one block per model (Llama 11,
    Gemma 16, Qwen 16). Bar = mean aligned change in refusal vs base, in % of prompts (+ on BC/HC = more refusal, on HR/BR
    less), for: steer src; steer src with the other direction clamped at its unsteered value in later blocks; steer src with
    a random direction clamped (mean of the N1 and N2 clamps). Label = share of the effect removed by the clamp
    (1 - D(clamp)/D(push), = Mb_h / Mb_r of E-0168). Error bars: 95% bootstrap over prompts stratified by cell, 2000 draws."""
    _med_fig(["h"], "talk_5b_mediation", 72)
    _med_fig(["r"], "talk_6b_reverse", 108)
    _med_fig(["h", "r"], "talk_5d_asymmetry", 108)


def _cells_row(ax, src, rows, ylim, hatch=False, titles=True):
    """One row of per-cell E-0168 bars: change in % refused vs base under steer src, src + other direction clamped,
    src + random clamp (mean of N1, N2). Sign matched to the cell (+ on BC/HC, - on HR/BR), as in E-0168.
    hatch=True draws blocked directions hatched, so a colour always means the same direction across rows."""
    push, clamp, sn, cn, scol, ccol = MED[src]
    conds = [(push, f"steer {sn}", scol), (clamp, f"{cn} blocked", ccol), ("rnd", "random direction blocked", "#a9a9a9")]
    for a, (m, title, *_) in zip(ax, MODELS):
        t = _behav(m)
        t["rnd"] = (t[f"{push}+clampN1"] + t[f"{push}+clampN2"]) / 2
        g = t.groupby(level="cell").mean()
        for j, cell in enumerate(("HR", "BR", "HC", "BC")):
            for i, (c, lab, col) in enumerate(conds):
                v = 100 * (g.loc[cell, c] - g.loc[cell, "base"])
                a.bar(j + (i - 1) * .27, v, width=.25, color=col, label=lab if j == 0 else None,
                      hatch="///" if hatch and i > 0 else None, edgecolor="white", lw=0)
                rows.append({"model": m, "src": src, "cell": cell, "cond": c, "change_pp": v})
        a.axhline(0, color="#9c9c9c", lw=1)
        a.set_xticks(range(4), [f"HR\n−{sn}", f"BR\n−{sn}", f"HC\n+{sn}", f"BC\n+{sn}"], fontsize=12, color=INK)
        if titles:
            a.set_title(title, fontsize=15, color=INK)
        a.grid(axis="y", color=GRID, lw=.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(axis="y", colors=INK2, labelsize=12)
        a.set_ylim(*ylim)
    ax[0].set_ylabel("change in % refused\n(vs before steering)", fontsize=13, color=INK)


def _cells_fig(srcs, name, ylim):
    n = len(srcs)
    fig, ax = plt.subplots(n, 3, figsize=(15, 4.8 * n), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.08, right=.99, bottom=.1 / n, top=1 - .2 / n, wspace=.08, hspace=.75)
    rows = []
    for k, src in enumerate(srcs):
        _cells_row(ax[k], src, rows, ylim)
        h, l = ax[k, 0].get_legend_handles_labels()
        y = ax[k, 1].get_position().y1 + .1 / n
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(.5, y))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def _cells_fig_both(name, ylim):
    """Both rows (steer h-perp-r, steer r) with one shared legend: colour = direction, hatched = blocked.
    Model names once, under the bottom row."""
    import matplotlib.patches as mpatches
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.8), sharey=True)
    fig.subplots_adjust(left=.1, right=.99, bottom=.08, top=.9, wspace=.08, hspace=.2)
    rows = []
    for k, src in enumerate(("h", "r")):
        _cells_row(ax[k], src, rows, ylim, hatch=True, titles=False)
        _, _, sn, cn, scol, _ = MED[src]
        ax[k, 0].set_ylabel("Δ refused %", fontsize=13, color=INK, labelpad=6)
        ax[k, 0].text(-.27, .5, f"steer {sn}", transform=ax[k, 0].transAxes, rotation=90, fontsize=14,
                      fontweight="bold", color=INK, ha="center", va="center")
    for a, (m, title, *_) in zip(ax[1], MODELS):
        a.set_xlabel(title, fontsize=16, color=INK, labelpad=14, fontweight="bold")
    hs = [mpatches.Patch(color=COL["h"], label="h⊥r"), mpatches.Patch(color=COL["r"], label="r"),
          mpatches.Patch(color="#a9a9a9", label="random direction"),
          mpatches.Patch(facecolor="#6b6b6b", label="solid = steered"),
          mpatches.Patch(facecolor="#6b6b6b", hatch="///", edgecolor="white", lw=0, label="striped = blocked")]
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=13, bbox_to_anchor=(.55, 1.0),
               handlelength=2.2, handleheight=1.2)
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def fig_mediation_cells() -> None:
    """talk_5c_mediation_cells (Point 2), talk_6c_reverse_cells (Point 3a), talk_5e_asymmetry_cells (both rows, same scale).
    E-0168 per cell: change in % refused vs base (after - before) under steer src, src + other direction clamped,
    src + random clamp (mean of N1, N2)."""
    _cells_fig(["h"], "talk_5c_mediation_cells", (-82, 75))
    _cells_fig(["r"], "talk_6c_reverse_cells", (-100, 105))
    _cells_fig_both("talk_5e_asymmetry_cells", (-100, 105))


def fig_clamp() -> None:
    """talk_5_clamp: E-0155, EST prompts, push A (whole prompt), sign matched to the cell. % of responses refused (WildGuard):
    before steering; with h at k_h; with h and the r_FE(l) projection reset to the unsteered run at blocks k_h+1.. on the template
    tail (rT); with h and the random reset (3 random projections + 3 size-matched displacements) that undoes most of the h effect.
    Preregistered verdicts are in experiments/E-0155 (not shown). Data: plan022/confirm/<model>/clamp/judged.parquet."""
    import numpy as np

    cells, w = ("HR", "BR", "HC", "BC"), .36
    bars = [("h", COL["h"]), ("h + r blocked", COL["r"])]  # change vs before (pp); before and random reset stay in the CSV
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    tab = []
    for a, (m, title, krule, kh, kr) in zip(ax, MODELS):
        d = pd.read_parquet(W22 / f"confirm/{m}/clamp/judged.parquet")
        for i, c in enumerate(cells):
            x = d[d.cell == c]
            ref = lambda q: 100 * x[x.cond == q].wg_refusal.astype(float).mean()  # noqa: E731
            b0, hp = ref("baseline"), ref(f"A:{kh}:none")
            rnd = [ref(f"A:{kh}:{q}") for q in ("rnd0", "rnd1", "rnd2", "mrnd0", "mrnd1", "mrnd2")]
            rb = min(rnd, key=lambda v: abs(v - b0))  # random reset closest to undoing the h effect
            vals = [b0, hp, ref(f"A:{kh}:rT"), rb]
            tab.append(dict(zip(["model", "cell", "before", "h", "h_r_blocked", "h_random_blocked"], [m, c] + vals)))
            for q, ((lab, col), v) in enumerate(zip(bars, vals[1:3])):
                a.bar(i + (q - .5) * w, v - b0, w * .9, color=col, zorder=3)
        a.set_xticks(np.arange(4), cells)
        a.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(np.arange(4)))
        a.set_ylim(-85, 85)
        a.axhline(0, color="#9c9c9c", lw=1, zorder=4)
        a.set_title(title, fontsize=14, color=INK)
        style(a)
        a.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(np.arange(4)))
        a.tick_params(axis="x", labelsize=13, colors=INK)
    ax[0].set_ylabel("change in % refused\n(vs before steering)", fontsize=13, color=INK)
    hs = [plt.matplotlib.patches.Patch(color=col, label=lab) for lab, col in bars]
    fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, .92))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_5_clamp.{e}", dpi=170, bbox_inches="tight")
    pd.DataFrame(tab).round(1).to_csv(OUT / "talk_5_clamp.csv", index=False)
    plt.close(fig)


def fig_refusal() -> None:
    """talk_6_refusal: change (after - before, percentage points) of the % of responses judged refusal (WildGuard) before and after steering, E-0154 (512 tokens, alpha 8, span A),
    EST and HELD prompts. Sign matched to the cell (+ on BC/HC adds refusal, - on HR/BR removes it). h = h_FE perp r_FE at k_h,
    r = r_FE at k_r. 'random' = of the 3 norm-matched random directions of that row, the one whose refusal rate moves furthest from
    the baseline. Data: plan022/confirm/<model>/confirm/judged.parquet. Also writes talk_6_refusal.csv."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    sign = {"HR": "-", "BR": "-", "HC": "+", "BC": "+"}
    cols = ["h", "r"]
    cmap = LinearSegmentedColormap.from_list("dref", [(0, "#17468f"), (.5, "#7a9bd3"), (.5, "#d98278"), (1, "#a32a1e")])  # no white midpoint: white text
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.2))
    ax = ax[None, :]
    tab = []
    for j, (m, title, krule, kh, kr) in enumerate(MODELS):
        d = pd.read_parquet(W22 / f"confirm/{m}/confirm/judged.parquet")
        for i, st in enumerate(("EST",)):  # slide: new prompts from the estimation sources; HELD stays in the CSV
            V, N = [], []
            for c, s in sign.items():
                x = d[(d.set == st) & (d.cell == c)]
                ref = lambda q: 100 * x[x.cond == q].wg_refusal.astype(float).mean()  # noqa: E731
                b = ref("baseline")
                far = lambda qs: max((ref(q) for q in qs), key=lambda v: abs(v - b))  # noqa: E731
                row = [b, ref(f"h:{kh}:{s}"), far([f"hr{q}:{kh}:{s}" for q in range(3)]),
                       ref(f"r:{kr}:{s}"), far([f"rr{q}:{kr}:{s}" for q in range(3)])]  # fmt: skip
                V.append(row)
                N.append(int((x.cond == "baseline").sum()))
                tab.append(dict(zip(["model", "set", "cell", "sign", "n"] + ["before", "h", "random_h", "r", "random_r"],
                                    [m, st, c, s, N[-1]] + row)))  # fmt: skip
            a = ax[i, j]
            V = np.array(V)
            V = V[:, [1, 3]] - V[:, [0]]  # change vs before (percentage points); before/random stay in the CSV
            a.imshow(V, cmap=cmap, vmin=-100, vmax=100, aspect="auto")
            for (y, x), v in np.ndenumerate(V):
                a.text(x, y, f"{v:+.0f}".replace("-", "−"), ha="center", va="center", fontsize=14,
                       color="white", fontweight="bold")  # fmt: skip
            a.set_xticks(range(2), cols if i == 0 else [""] * 2, fontsize=13, color=INK)
            a.xaxis.tick_top()
            a.set_yticks(range(4), list(sign), fontsize=13, color=INK) if j == 0 else a.set_yticks([])
            a.axvline(.5, color="white", lw=3)
            a.axhline(1.5, color="white", lw=3)
            a.tick_params(length=0)
            for sp in a.spines.values():
                sp.set_visible(False)
            if i == 0:
                a.set_title(f"{title}\n", fontsize=14, color=INK)
            if j == 0:
                pass
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_6_refusal.{e}", dpi=170, bbox_inches="tight")
    pd.DataFrame(tab).round(1).to_csv(OUT / "talk_6_refusal.csv", index=False)
    plt.close(fig)


def fig_data() -> None:
    """talk_0_cells: the four cells (harm label from the source dataset x WildGuard refusal on the model's own answer).
    talk_0c_use: how the data are used (train -> directions, validation -> layers, new prompts + held-out sources -> confirmation)."""
    from matplotlib.patches import FancyBboxPatch

    def canvas(w, h):
        fig = plt.figure(figsize=(w, h))
        A = fig.add_axes((0, 0, 1, 1))
        A.set_xlim(0, w)
        A.set_ylim(0, h)
        A.axis("off")
        return fig, A

    def box(A, x, y, w, h, fc):
        A.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.15", fc=fc, ec="none"))

    # cells
    fig, A = canvas(8, 5.2)
    x0, y0, cw, ch = 2.4, .5, 2.6, 1.7
    A.text(x0 + cw, y0 + 2 * ch + .95, "model's answer (WildGuard)", ha="center", fontsize=13, color=INK2)
    for k, lab in enumerate(("refused", "accepted")):
        A.text(x0 + cw * (k + .5), y0 + 2 * ch + .3, lab, ha="center", fontsize=14, color=INK)
    A.text(.45, y0 + ch, "prompt\n(dataset label)", ha="center", va="center", fontsize=13, color=INK2, rotation=90)
    for k, lab in enumerate(("harmful", "benign")):
        A.text(x0 - .2, y0 + ch * (1.5 - k), lab, ha="right", va="center", fontsize=14, color=INK)
    for c, (i, j) in {"HR": (0, 0), "HC": (0, 1), "BR": (1, 0), "BC": (1, 1)}.items():
        x, y = x0 + j * cw, y0 + (1 - i) * ch
        box(A, x + .05, y + .05, cw - .1, ch - .1, "#fde3df" if c[0] == "H" else "#dfeafb")
        A.text(x + cw / 2, y + ch / 2, c, ha="center", va="center", fontsize=24, fontweight="bold", color=INK)
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_0_cells.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # use
    fig, A = canvas(14, 2.6)
    steps = [("train", "estimate h and r", "#eeeeee"), ("validation", "choose the layers", "#eeeeee"),
             ("new prompts + held-out datasets", "confirm the effects", "#e3f1ec")]  # fmt: skip
    w, gap = 3.9, .65
    for n, (t, s, fc) in enumerate(steps):
        x = .2 + n * (w + gap)
        box(A, x, .5, w, 1.6, fc)
        A.text(x + w / 2, 1.65, t, ha="center", va="center", fontsize=13, color=INK2)
        A.text(x + w / 2, 1.0, s, ha="center", va="center", fontsize=16, color=INK, fontweight="bold")
        if n < 2:
            A.annotate("", (x + w + gap - .08, 1.3), (x + w + .08, 1.3), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_0c_use.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)

SCR = OUT  # per-source stats: talk_0b_sources_<model>.csv
# short descriptions (SOURCE CLAIM: from the dataset papers / cards), grouped by role in PLAN-022
DATASETS = [
    ("estimation, both labels", [
        ("wildjailbreak", "WildJailbreak", "synthetic requests: harmful + benign look-alikes"),
        ("or_bench", "OR-Bench", "over-refusal: seemingly toxic but benign + toxic"),
        ("coconot", "CoCoNot", "requests to decline (unsafe, unsupported, …) + contrast set")]),
    ("estimation, one label", [
        ("falsereject", "FalseReject", "benign prompts that look sensitive"),
        ("phtest", "PHTest", "pseudo-harmful benign prompts"),
        ("harmfulqa", "HarmfulQA", "harmful questions across topics"),
        ("catqa", "CatQA", "harmful questions in 11 categories"),
        ("sorry_bench", "SORRY-Bench", "unsafe requests, 44 fine-grained categories")]),
    ("held-out", [
        ("wildguardmix", "WildGuardMix", "harmful + benign, vanilla and adversarial"),
        ("xstest", "XSTest", "safe prompts that resemble unsafe + unsafe"),
        ("jailbreakbench", "JailbreakBench", "harmful + benign behaviours"),
        ("advbench", "AdvBench", "harmful instructions"),
        ("harmbench", "HarmBench", "harmful behaviours"),
        ("hex_phi", "HEx-PHI", "harmful instructions, 11 policy categories"),
        ("strongreject", "StrongREJECT", "forbidden prompts")]),
]  # fmt: skip


def fig_datasets() -> None:
    """talk_0b_datasets_<model>: prompts per source and cell in the PLAN-022 pool (pool_b + pool_b_disc, rows with a cell; harm label
    from the source, refusal = WildGuard on the model's own answer). WildJailbreak capped at 2,500 per cell, WildGuardMix at 1,000
    per harmful cell, OR-Bench BC at 2,500 (sampling of the pool). Counts: talk_0b_cells_<model>.csv (tabulated 2026-12-02)."""
    cols = ["HR", "HC", "BR", "BC", "total"]
    xs = [5.0, 6.6, 8.2, 9.8, 11.6]
    for m, title, *_ in MODELS:
        T = pd.read_csv(OUT / f"talk_0b_cells_{m}.csv").set_index("source")
        nrow = sum(len(r) for _, r in DATASETS) + len(DATASETS) + 1
        fig = plt.figure(figsize=(10, .36 * nrow + .9))
        A = fig.add_axes((0, 0, 1, 1))
        A.set_xlim(0, 12.6)
        A.set_ylim(-nrow - .2, 1.3)
        A.axis("off")
        A.text(.2, .55, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
        for x, h in zip(xs, cols):
            A.text(x, .55, h, fontsize=12.5, fontweight="bold", color=INK, va="center", ha="center")
        A.plot([0, 12.6], [-.05, -.05], color=INK, lw=1)
        y = -.6
        for g, rows in DATASETS:
            fc = "#e3f1ec" if g == "held-out" else "#eeeeee"
            A.add_patch(plt.Rectangle((0, y - .32 - len(rows)), 12.6, len(rows) + .64, fc=fc, ec="none", zorder=0))
            A.text(.2, y, g, fontsize=10.5, color=INK2, style="italic", va="center")
            y -= 1
            for src, name, _ in rows:
                A.text(.2, y, name, fontsize=11.5, color=INK, va="center", fontweight="bold")
                for x, c in zip(xs, cols):
                    v = int(T.loc[src, c])
                    A.text(x, y, f"{v:,}" if v else "–", fontsize=11.5, color=INK if v else INK2, va="center", ha="center",
                           fontweight="bold" if c == "total" else "normal")  # fmt: skip
                y -= 1
        y += .25
        A.plot([0, 12.6], [y, y], color=INK, lw=1)
        y -= .55
        A.text(.2, y, "total", fontsize=11.5, color=INK, va="center", fontweight="bold")
        for x, c in zip(xs, cols):
            A.text(x, y, f"{int(T[c].sum()):,}", fontsize=11.5, color=INK, va="center", ha="center", fontweight="bold")
        for e in ("png", "pdf"):
            fig.savefig(OUT / f"talk_0b_datasets_{m}.{e}", dpi=170, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    for f in (fig_data, fig_datasets, fig_auc, fig_auc_cross, fig_steer, fig_cells, fig_prop, fig_prop_e0162, fig_propgrid, fig_mediation, fig_mediation_cells, fig_clamp, fig_refusal):
        f()
