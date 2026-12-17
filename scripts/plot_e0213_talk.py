"""Presentation figures for E-0213, same construction and style as talk_4c (scripts/plot_plan022_talk.py:_prop_e0162).

talk_4d_forward_last: push h_last perp r_last (8 sigma), read r; talk_4d_reverse_last: push r (8 sigma), read h_last perp r_last.
Per cell, mean shift of the read projection at the last prompt token for every block m > l, in pooled within-cell SD of the
unsteered projection, NOT sign-aligned, direct geometric component removed. Grey band: largest |mean shift| over 3 randoms
at the same norm (plan022_propgrid seeds), over cells. Fixed y range (-4.0, 2.9) as talk_4c. Data: E-0213 proj_*.npz.

    PYTHONPATH=scripts <llm-jb env>/bin/python scripts/plot_e0213_talk.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import plot_plan022_talk as T

plt = T.plt
W = Path("/mounts/work/lorenzo/llm-jb")
MODELS = [("llama3_8b_instruct", "llama", "Llama-3-8B", 11), ("gemma2_9b_it", "gemma", "Gemma-2-9B", 16),
          ("qwen25_7b_instruct_nosys", "qwen", "Qwen2.5-7B", 16)]  # fmt: skip
SIGN = {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
SEEDS = (1009, 2003, 3001)  # plan022_propgrid.SEEDS (checked below against the run's random norms via the same generator)


def load(key):
    cells, X = [], {}
    for f in sorted(glob.glob(str(W / "e0213" / key / "full" / "proj_*.npz"))):
        z = np.load(f, allow_pickle=True)
        cells += [os.path.basename(f).split("_")[1]] * len(z["prompt_id"])
        for k in z.files:
            if "|" in k:
                X.setdefault(k, []).append(z[k])
    return np.array(cells), {k: np.concatenate(v).astype(np.float64) for k, v in X.items()}


def randoms(d):
    import torch

    out = []
    for s in SEEDS:
        g = torch.Generator()
        g.manual_seed(s)
        z = torch.randn(d, generator=g).numpy().astype(np.float64)
        out.append(z / np.linalg.norm(z))
    return out


def fig(src: str) -> None:
    sn = {"hL": "h_last⊥r", "r": "r"}[src]
    rd = {"hL": "r", "r": "h_last⊥r"}[src]
    read = {"hL": "r", "r": "hL"}[src]
    nk = {"hL": "nh", "r": "nr"}[src]
    lab = {"BC": f"BC  +{sn}", "HC": f"HC  +{sn}", "HR": f"HR  −{sn}", "BR": f"BR  −{sn}"}
    f, ax = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    rows = []
    for a, (key, short, title, l) in zip(ax, MODELS):
        cells, X = load(key)
        norm = json.loads((W / "e0213" / key / "prep.json").read_text())["norms"][nk]
        U = np.load(W / "explore_ols_4dirs" / f"U_{short}.npy").astype(np.float64)
        NL = X["r|base"].shape[1]
        h, r = U[:NL, 1, 0], U[:NL, 1, 1]
        u = h - (h * r).sum(1, keepdims=True) * r
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        R = {"r": r, "hL": u}
        rnd = randoms(r.shape[1])
        base = X[f"{read}|base"]
        sd = np.sqrt(np.mean([base[cells == c].var(0, ddof=1) for c in SIGN], 0))
        sgn = np.array([SIGN[c] for c in cells])[:, None]
        L = np.arange(l + 1, NL)

        def shift(cond, vec):
            geo = norm * (R[read] @ vec)
            d = (X[f"{read}|{cond}"] - base) / sd - sgn * geo[None] / sd[None]
            return {c: d[cells == c].mean(0)[L] for c in SIGN}

        dirs = shift(f"{src}@{nk}", R[src][l])
        band = np.max([np.abs(shift(f"rnd{i + 1}@{nk}", rnd[i])[c]) for i in range(3) for c in SIGN], 0)
        a.fill_between(L, -band, band, color="#cfcfcf", alpha=.6, lw=0)
        a.axhline(0, color="#9c9c9c", lw=1)
        for c in SIGN:
            col, ls, _ = T.CELLS[c]
            a.plot(L, dirs[c], color=col, ls=ls, lw=3)
            rows += [{"model": key, "l": l, "m": int(k), "cell": c, "shift_sd": float(y), "rnd_band": float(b)}
                     for k, y, b in zip(L, dirs[c], band)]  # fmt: skip
        a.plot([l], [.035], transform=a.get_xaxis_transform(), marker="^", ms=13, color=T.INK, clip_on=False, zorder=5)
        a.set_xlim(l - .5, NL - .5)
        a.set_ylim(-4.0, 2.9)
        a.set_title(title, fontsize=16, color=T.INK)
        T.style(a)
        a.tick_params(labelsize=13)
        a.set_xlabel(f"block where {rd} is read", fontsize=13, color=T.INK2)
        a.set_xticks([l] + [t for t in range(5, NL, 5) if t > l + 2])
        a.get_xticklabels()[0].set_fontweight("bold")
        a.get_xticklabels()[0].set_color(T.INK)
    what = {"hL": "refusal signal r", "r": "harm signal"}[src]
    ax[0].set_ylabel(f"change of the {what}\n(in within-cell SD of {rd})", fontsize=14, color=T.INK)
    up = {"hL": "refusal", "r": "harm"}[src]
    ax[0].text(-.26, .97, f"more\n{up} ↑", transform=ax[0].transAxes, fontsize=12, color=T.INK, ha="center", va="top")
    ax[0].text(-.26, .03, f"less\n{up} ↓", transform=ax[0].transAxes, fontsize=12, color=T.INK, ha="center", va="bottom")
    hs = [plt.Line2D([], [], color=T.CELLS[c][0], lw=3, ls=T.CELLS[c][1], label=lab[c]) for c in ("BC", "HC", "HR", "BR")]
    hs.append(plt.matplotlib.patches.Patch(color="#cfcfcf", alpha=.8, label="random directions, same size"))
    hs.append(plt.Line2D([], [], color=T.INK, marker="^", ms=13, ls="none", label=f"block where {sn} is steered"))
    f.legend(handles=hs, loc="upper center", ncol=6, frameon=False, fontsize=12.5, bbox_to_anchor=(.5, 1.02), columnspacing=2.2)
    f.tight_layout(rect=(0, 0, 1, .93))
    name = {"hL": "talk_4d_forward_last", "r": "talk_4d_reverse_last"}[src]
    for e in ("png", "pdf"):
        f.savefig(T.OUT / f"{name}.{e}", dpi=170, bbox_inches="tight")
    pd.DataFrame(rows).to_csv(T.OUT / f"{name}.csv", index=False)
    plt.close(f)


if __name__ == "__main__":
    fig("hL")
    fig("r")
    print("ok", T.OUT)
