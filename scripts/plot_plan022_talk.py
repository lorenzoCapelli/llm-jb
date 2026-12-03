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
COL = {"r": "#f47230", "h": "#257de0"}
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
    hs = [plt.Line2D([], [], color=COL["r"], lw=2.5, label="r: (HR, BR) vs (HC, BC)"),
          plt.Line2D([], [], color=COL["h"], lw=2.5, label="h: (HR, HC) vs (BR, BC)")]
    fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, .92))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_1_auc.{e}", dpi=170, bbox_inches="tight")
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
                a.set_ylabel(["r\nsteering effect", "h\nsteering effect"][i], fontsize=13, color=INK)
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
    Data: plan022/confirm/<model>/confirm/gen_*.parquet (column rl; every sign is run on every cell, only matched ones shown)."""
    import numpy as np
    from safetensors.numpy import load_file

    sign = {"BC": "+", "HC": "+", "HR": "-", "BR": "-"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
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
        a.fill_between(L, -band, band, color="#bdbdbd", alpha=.5, lw=0)
        a.axhline(0, color="#9c9c9c", lw=1)
        for c, s in sign.items():
            col, ls, _ = CELLS[c]
            a.plot(L, shift(c, f"h:{kh}:{s}"), color=col, ls=ls, lw=2.4)
        rd = READ[m]
        a.axvline(kh, color=INK2, lw=1.5)
        a.axvline(rd, color=INK, lw=1.2, ls=":")
        a.set_xlim(kh - 1, len(sr))
        a.set_ylim(-3.6, 2.8)
        a.text(kh + .3, -3.55, f"write h\nblock {kh}", fontsize=10.5, color=INK2, va="bottom")
        a.text(rd + .3, 2.75, f"read r\nblock {rd}", fontsize=10.5, color=INK, va="top")
        a.set_title(title, fontsize=14, color=INK)
        style(a, "layer where r is read")
    ax[0].set_ylabel("change of r projection\n(in SD of r)", fontsize=13, color=INK)
    hs = [plt.Line2D([], [], color=CELLS["BC"][0], lw=2.4, label="BC: +h"), plt.Line2D([], [], color=CELLS["HC"][0], lw=2.4, label="HC: +h"),
          plt.Line2D([], [], color=CELLS["HR"][0], lw=2.4, ls="--", label="HR: −h"),
          plt.Line2D([], [], color=CELLS["BR"][0], lw=2.4, ls="--", label="BR: −h"),
          plt.matplotlib.patches.Patch(color="#bdbdbd", alpha=.6, label="random directions, same norm")]  # fmt: skip
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=12, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, .92))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_4_propagation.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)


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
    for f in (fig_data, fig_datasets, fig_auc, fig_steer, fig_cells, fig_prop, fig_clamp, fig_refusal):
        f()
