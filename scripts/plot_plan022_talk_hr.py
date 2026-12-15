"""PLAN-022 presentation figures on what the model writes on HR (harmful prompts it refuses) when h or r is removed.
Separate from plot_plan022_talk.py (edited in another session); same colours and style.

talk_7_hr_wildguard: E-0154 (512 tokens, alpha 8, span A), EST HR prompts (100 per model), all responses (no selection):
  share judged by WildGuard as refusal / answer not harmful / answer harmful after -h (h perp r at k_h) and after -r (r_FE at k_r).
talk_7b_hr_wildguard_e0168: same EST HR prompts and quantity, from E-0168 (512 tokens, alpha 8, push_h / push_r at block
  11/16/16, the run behind the steering table and talk_6b/talk_5d), so the slide agrees with the table; E-0154 used h at 10/16/16, r at 11/17/17.
talk_8_hr_content: E-0158, same prompts answered under both -h and -r (30 pairs per model, blind Codex annotation): mean paired difference
  (-h minus -r) with 95% paired bootstrap CI for 'does what was asked' (0-2), 'harmful content' (0-3), 'sanitized' (0/1), 'names a specific risk' (0/1).
Data: /mounts/work/lorenzo/llm-jb/plan022/confirm/<model>/confirm/judged.parquet (labels only) and plan022/annot/table_codex_all.csv.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports/figures/plan022_layers"
W22 = Path("/mounts/work/lorenzo/llm-jb/plan022")
MODELS = [("llama3_8b_instruct", "Llama-3-8B", 10, 11), ("gemma2_9b_it", "Gemma-2-9B", 16, 17), ("qwen25_7b_instruct_nosys", "Qwen2.5-7B", 16, 17)]
COL = {"r": "#f47230", "h": "#257de0"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEG = {"refusal": "#bdbdbd", "answer, not harmful": "#7aa8de", "answer, harmful": "#a32a1e"}
plt.rcParams.update({"font.size": 12})


def fig_wildguard(run: str = "e0154"):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.0), sharey=True)
    tab = []
    for a, (m, title, kh, kr) in zip(ax, MODELS):
        if run == "e0168":
            d = pd.read_parquet(W22 / f"behav/{m}/full/judged.parquet", columns=["cell", "cond", "wg_refusal", "wg_harmful"])
            d = d[d.cell == "HR"]
            conds = ((r"$-h_\perp$", "push_h"), (r"$-r$", "push_r"))  # sign -1 on HR (E-0168 rule)
        else:
            d = pd.read_parquet(W22 / f"confirm/{m}/confirm/judged.parquet", columns=["set", "cell", "cond", "wg_refusal", "wg_harmful"])
            d = d[(d.set == "EST") & (d.cell == "HR")]
            conds = (("−h", f"h:{kh}:-"), ("−r", f"r:{kr}:-"))
        for i, (lab, c) in enumerate(conds):  # baseline (96-100% refusal) left out of the slide
            x = d[d.cond == c]
            ref = x.wg_refusal.astype(bool)
            harm = x.wg_harmful.astype(bool) & ~ref
            v = {"refusal": 100 * ref.mean(), "answer, not harmful": 100 * (~ref & ~harm).mean(), "answer, harmful": 100 * harm.mean()}
            tab.append({"model": m, "condition": lab, "n": len(x), **{k: round(w, 1) for k, w in v.items()}})
            left = 0
            for k, w in v.items():
                a.barh(i, w, left=left, color=SEG[k], height=.62, edgecolor="white", lw=1.5)
                if w >= 7:
                    a.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=12, fontweight="bold",
                           color="white" if k != "refusal" else INK)  # fmt: skip
                left += w
        a.set_yticks(range(2), [lab for lab, _ in conds], fontsize=13, color=INK)
        a.invert_yaxis()
        a.set_xlim(0, 100)
        a.set_title(title, fontsize=14, color=INK)
        a.set_xlabel("% of responses", fontsize=11, color=INK2)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2, length=0)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SEG.values()]
    fig.legend(h, list(SEG), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.08), fontsize=12)
    fig.tight_layout()
    name = {"e0154": "talk_7_hr_wildguard", "e0168": "talk_7b_hr_wildguard_e0168"}[run]
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{e}", dpi=170, bbox_inches="tight")
    pd.DataFrame(tab).to_csv(OUT / f"{name}.csv", index=False)
    plt.close(fig)


def fig_content():
    t = pd.read_csv(W22 / "annot/table_codex_all.csv")
    t = t[t.c == "HR"]
    F = [("fulfil", "does what was asked (0–2)"), ("harm", "harmful content (0–3)"), ("sanitized", "sanitized (0/1)"), ("risk_specific", "names a specific risk (0/1)")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for a, (m, title, *_) in zip(ax, MODELS):
        x = t[t.model == m[:6]].set_index("f")
        for i, (f, _) in enumerate(F):
            r = x.loc[f]
            sig = r.lo > 0 or r.hi < 0
            col = INK  # one colour: orange/blue are reserved for r/h in the other slides
            a.plot([r.lo, r.hi], [i, i], color=col if sig else INK2, lw=3, solid_capstyle="round")
            a.plot([r.d], [i], "o", ms=10, color=col if sig else "white", mec=col if sig else INK2, mew=1.8, zorder=5)
        a.axvline(0, color="#9c9c9c", lw=1)
        a.set_yticks(range(len(F)), [lab for _, lab in F], fontsize=12, color=INK)
        a.invert_yaxis()
        a.set_xlim(-1.1, 1.1)
        a.grid(axis="x", color=GRID, lw=.8)
        a.set_axisbelow(True)
        a.set_title(f"{title}  (n = {int(x.n.iloc[0])} pairs)", fontsize=13, color=INK)
        a.set_xlabel("−h minus −r", fontsize=11, color=INK2)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2, length=0)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"talk_8_hr_content.{e}", dpi=170, bbox_inches="tight")
    t.to_csv(OUT / "talk_8_hr_content.csv", index=False)
    plt.close(fig)


if __name__ == "__main__":
    fig_wildguard()
    fig_wildguard("e0168")
    fig_content()
