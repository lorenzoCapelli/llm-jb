"""PLAN-022 / E-0164 figure: per injection block l, mediated fraction M (clamp of the other direction) and necessity A
(refusal decrease on HR/BR under ablation from l, net of random ablations), Llama (E-0166), Gemma and Qwen (E-0164); 95% bootstrap CI as bands.
Inputs: /mounts/work/lorenzo/llm-jb/plan022/mednec/<model>/full/table.csv.

    <llm-jb env>/bin/python scripts/plot_plan022_mednec.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/mounts/work/lorenzo/llm-jb/plan022/mednec")
SRC2 = Path("/mounts/work/lorenzo/llm-jb/plan022/mednec2")  # E-0166, Llama, two-token endpoint
OUT = ROOT / "reports/figures/plan022_mednec"
MODELS = [("llama3_8b_instruct", "Llama-3-8B (2-token, E-0166)"), ("gemma2_9b_it", "Gemma-2-9B"), ("qwen25_7b_instruct_nosys", "Qwen2.5-7B")]
COL = {"h": "#2a6fdb", "r": "#d9480f"}
INK, INK2 = "#191919", "#666666"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(17, 7.5), constrained_layout=True)
    rows = []
    for j, (m, name) in enumerate(MODELS):
        t = pd.read_csv((SRC2 if m.startswith("llama") else SRC) / m / "full/table.csv").assign(model=m)
        rows.append(t)
        med = t[(t.part == "mediation") & (t.N_lo > 0)]  # effective injection blocks only
        nec = t[t.part == "necessity"]
        for src, lab in (("h", "push h⊥r, clamp r"), ("r", "push r, clamp h⊥r")):
            d = med[med.src == src]
            ax[0, j].plot(d.l, d.M, "o-", ms=3.5, color=COL[src], label=lab)
            ax[0, j].fill_between(d.l, d.M_lo.clip(-.5, 1.5), d.M_hi.clip(-.5, 1.5), color=COL[src], alpha=.18, lw=0)
            d = nec[nec.src == src]
            ax[1, j].plot(d.l, d.A, "o-", ms=3.5, color=COL[src], label=f"ablate {'h⊥r' if src == 'h' else 'r'} from l")
            ax[1, j].fill_between(d.l, d.A_lo, d.A_hi, color=COL[src], alpha=.18, lw=0)
        ax[0, j].set_ylim(-.3, 1.5)
        ax[0, j].set_title(f"{name} · mediated fraction M(l)", color=INK, fontsize=11.5)
        ax[1, j].set_title(f"{name} · necessity A(l), refusal decrease on HR+BR", color=INK, fontsize=11.5)
        ax[1, j].set_yscale("symlog", linthresh=1)
        for x in ax[:, j]:
            x.axhline(0, color=INK2, lw=.6)
            x.set_xlabel("injection / ablation start block l", color=INK2)
            x.xaxis.set_major_locator(MaxNLocator(integer=True))
            x.tick_params(colors=INK2, labelsize=9)
            x.legend(frameon=False, fontsize=9)
            for s in ("top", "right"):
                x.spines[s].set_visible(False)
        ax[0, j].set_ylabel("M (1 = effect fully removed)", color=INK2)
        ax[1, j].set_ylabel("A (log-odds, net of random; symlog)", color=INK2)
    fig.suptitle("E-0164/E-0166 · mediation (clamp) and necessity (ablation) of h⊥r and r · refusal log-odds (first token; Llama two tokens) · α 8, span A",
                 fontsize=12.5, color=INK)  # fmt: skip
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"mednec.{e}", dpi=160)
    pd.concat(rows).to_csv(OUT / "mednec.csv", index=False)
    print(OUT / "mednec.png")


if __name__ == "__main__":
    main()
