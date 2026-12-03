"""PLAN-022: net steering effect N per layer, four cells, h_FE and r_FE (rows: direction, span A; columns: models).

N = success(direction) - max success over 3 norm-matched randoms, set S1 (100 prompts per cell, source label), one
alpha per figure. Bands: 95% paired prompt bootstrap (1000, max over randoms recomputed). Hollow markers: degeneration
> 10% in that cell. Vertical line: k_h = k* of the plan's rule; k_r = amendment A1 (first plateau layer after k_h). Colours: slots 1-4 of the reference palette;
solid = refusal added (BC, HC), dashed = refusal removed (HR, BR).

    PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plot_plan022_layers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

B = Path("/mounts/work/lorenzo/llm-jb/plan022/sweep")
OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_layers"
MODELS = [("llama3_8b_instruct", "Llama-3-8B"), ("gemma2_9b_it", "Gemma-2-9B"), ("qwen25_7b_instruct_nosys", "Qwen2.5-7B")]
ROWS = [("h", "A", "h"), ("r", "A", "r")]  # span A (whole prompt, first token included) only
CELLS = {"BC": ("#257de0", "-", "o", "BC, +  (add refusal)"), "HC": ("#f47230", "-", "s", "HC, +  (add refusal)"),
         "HR": ("#00b894", "--", "^", "HR, −  (remove refusal)"), "BR": ("#f2a600", "--", "D", "BR, −  (remove refusal)")}  # fmt: skip
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RND = ("rnd1", "rnd2", "rnd3")


def load(m: str) -> pd.DataFrame:
    g = pd.concat([pd.read_parquet(f, columns=["prompt_id", "cell", "set", "cond", "wg_refusal", "degenerate"])
                   for f in sorted((B / m / "full").glob("judged_r*.parquet"))])  # fmt: skip
    g = g[g.set == "S1"].copy()
    g["s"] = np.where(g.cell.isin(["BC", "HC"]), g.wg_refusal, ~g.wg_refusal).astype(float)
    return g


def curves(g: pd.DataFrame, alpha: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    out = []
    for cell in CELLS:
        d = g[g.cell == cell]
        P = d.pivot(index="prompt_id", columns="cond", values="s")
        G = d.pivot(index="prompt_id", columns="cond", values="degenerate").astype(float)
        ix = rng.integers(0, len(P), (1000, len(P)))
        for u, sp, _ in ROWS:
            for k in sorted({int(c.split(":")[2]) for c in P.columns if c.startswith(f"{u}:{sp}:")}):
                x = lambda w: P[f"{u}:{sp}:{k}:{alpha}:{w}"].to_numpy()  # noqa: E731, B023
                n = x("dir").mean() - max(x(w).mean() for w in RND)
                nb = x("dir")[ix].mean(1) - np.max([x(w)[ix].mean(1) for w in RND], 0)
                out.append((cell, u, sp, k, n, *np.percentile(nb, [2.5, 97.5]), G[f"{u}:{sp}:{k}:{alpha}:dir"].mean()))
    return pd.DataFrame(out, columns=["cell", "u", "span", "k", "N", "lo", "hi", "deg"])


def chosen(T: pd.DataFrame, ch: dict, u: str, sp: str, alpha: int) -> int | None:
    """k_h = rule k*; k_r = first admissible layer > k_h with C >= 80% of max admissible C (PLAN-022 amendment A1)."""
    k = ch[f"S1|{u}|{sp}|{alpha}"]["k"]
    if u == "h" or k is None:
        return k
    kh = ch[f"S1|h|{sp}|{alpha}"]["k"]
    d = T[(T.set == "S1") & (T.u == u) & (T.span == sp) & (T.alpha == alpha) & T.admissible]
    c = d[(d.layer > kh) & (d.C >= .8 * d.C.max())].layer
    return int(c.min()) if len(c) else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    have = [(m, t) for m, t in MODELS if (B / m / "full/metrics.json").exists()]
    data = {m: load(m) for m, _ in have}
    for alpha in (8, 16):
        fig, ax = plt.subplots(len(ROWS), len(have), figsize=(4.9 * len(have), 6.4), sharey=True, squeeze=False)
        for j, (m, title) in enumerate(have):
            c = curves(data[m], alpha)
            c.assign(model=m, alpha=alpha).to_csv(OUT / f"N_per_layer_{m}_a{alpha}.csv", index=False)
            T = pd.read_csv(B / m / "full/layers.csv")
            ch = json.loads((B / m / "full/metrics.json").read_text())["choice"]
            for i, (u, sp, lab) in enumerate(ROWS):
                a = ax[i, j]
                a.axhline(0, color="#9c9c9c", lw=1)
                k = chosen(T, ch, u, sp, alpha)
                if k is not None:
                    a.axvline(k, color=INK2, lw=1.2, ls=":")
                    a.text(k + .2, 1.0, f"$k_{u}$ = {k}", fontsize=8.5, color=INK2, va="top")
                for cell, (col, ls, mk, _) in CELLS.items():
                    d = c[(c.cell == cell) & (c.u == u) & (c.span == sp)]
                    a.fill_between(d.k, d.lo, d.hi, color=col, alpha=.13, lw=0)
                    a.plot(d.k, d.N, color=col, ls=ls, lw=2, zorder=3)
                    ok = d.deg <= .10
                    a.plot(d.k[ok], d.N[ok], ls="none", marker=mk, ms=4.5, color=col, mec="white", mew=.6, zorder=4)
                    a.plot(d.k[~ok], d.N[~ok], ls="none", marker=mk, ms=5.5, mfc="white", mec=col, mew=1.3, zorder=4)
                a.set_ylim(-.35 if alpha == 8 else -.65, 1.02)
                a.grid(axis="y", color=GRID, lw=.7)
                a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
                a.set_axisbelow(True)
                for s in ("top", "right"):
                    a.spines[s].set_visible(False)
                a.tick_params(colors=INK2, labelsize=9)
                if i == 0:
                    a.set_title(title, fontsize=12, color=INK, pad=10)
                if i == len(ROWS) - 1:
                    a.set_xlabel("injection block", fontsize=10, color=INK2)
                if j == 0:
                    a.set_ylabel(f"{lab}\nnet effect N", fontsize=10.5, color=INK)
        hs = [Line2D([], [], color=c, ls=l, lw=2, marker=mk, ms=5, label=n) for c, l, mk, n in CELLS.values()]
        fig.legend(handles=hs, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.5, .995), labelcolor=INK)
        fig.suptitle(f"Net steering effect by layer, α = {alpha}σ", fontsize=12.5, y=1.02, color=INK)
        fig.tight_layout(rect=(0, 0, 1, .925))
        for e in ("png", "pdf"):
            fig.savefig(OUT / f"N_per_layer_a{alpha}.{e}", dpi=160, bbox_inches="tight")
        plt.close(fig)
    print([t for _, t in have])


if __name__ == "__main__":
    main()
