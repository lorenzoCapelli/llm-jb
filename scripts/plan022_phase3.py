"""PLAN-022 phase 3 (CPU, LLMJB_MODEL): factor checks on the judged sweep.

1. Leave-one-source-out of S1: k* after dropping each source (cells left with < 30 prompts are dropped from C).
2. Paired bootstrap (2000, per cell, same resample for both sides) of Delta k* between S1 and S2/S3/S4 and between spans
   and doses, and of Delta C = max-over-admissible C (span A minus Report 3 span; alpha 8 minus 16).
3. Random-subset control for S2: 200 random S1 subsets with the S2 cell sizes -> k* distribution.
Admissible layers are those of the full set (as in the sweep score). Output phase3.json next to the sweep metrics.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import plan022_sweep as S

NB, NR = 2000, 200
F = S.OUT / "full"


def main() -> None:
    g = pd.concat([pd.read_parquet(f) for f in sorted(F.glob("judged_r*.parquet"))], ignore_index=True)
    g = g[g.set == "S1"].copy()
    g["s"] = np.where(g.cell.isin(["BC", "HC"]), g.wg_refusal, ~g.wg_refusal).astype(float)
    T = pd.read_csv(F / "layers.csv")
    meta = g.drop_duplicates("prompt_id").set_index("prompt_id")[["cell", "source", "agree"]]
    P = {c: g[g.cell == c].pivot(index="prompt_id", columns="cond", values="s") for c in S.SIGN}
    info = {c: meta.loc[P[c].index] for c in P}
    ls = sorted({int(c.split(":")[2]) for c in S.conditions()[1:]})
    # arrays [n_prompts, layers, 4 vectors] per (u, span, alpha, cell)
    A = {(u, sp, a, c): np.stack([[P[c][f"{u}:{sp}:{k}:{int(a)}:{w}"].to_numpy() for w in S.VECS] for k in ls], 0).transpose(2, 0, 1)
         for u in S.SPANS for sp in S.SPANS[u] for a in S.ALPHAS for c in P}  # fmt: skip

    def adm(u, sp, a, st="S1"):
        d = T[(T.set == st) & (T.u == u) & (T.span == sp) & (T.alpha == a)]
        return set(d[d.admissible].layer)

    def curve(u, sp, a, ix):
        """ix: dict cell -> row indices (with repeats) ; returns C per layer."""
        n = {}
        for c, i in ix.items():
            if len(i) == 0:
                continue
            m = A[u, sp, a, c][i].mean(0)
            n[c] = m[:, 0] - m[:, 1:].max(1)
        return S.cscore(n)

    def kstar(C, ad):
        return S.choose(dict(zip(ls, C)), ad)

    full = {c: np.arange(len(P[c])) for c in P}
    sets = {"S1": list(P), "S2": list(P), "S3": ["BC", "HR"], "S4": ["BC", "HR"]}
    keep = {"S2": True, "S4": True}

    def select(st, base):
        return {c: (base[c][info[c].agree.to_numpy()[base[c]]] if st in keep else base[c]) for c in sets[st]}

    out: dict = {"loso": {}, "delta_k": {}, "delta_C": {}, "s2_control": {}}
    rng = np.random.default_rng(0)
    combos = [(u, sp, int(a)) for u in S.SPANS for sp in S.SPANS[u] for a in S.ALPHAS]
    for u, sp, a in combos:
        ad = adm(u, sp, a)
        r = {"all": kstar(curve(u, sp, a, full), ad)}
        for src in sorted({x for c in P for x in info[c].source.unique()}):
            ix = {c: full[c][(info[c].source != src).to_numpy()] for c in P}
            ix = {c: i for c, i in ix.items() if len(i) >= 30}
            r[src] = kstar(curve(u, sp, a, ix), ad)
        out["loso"][f"{u}|{sp}|{a}"] = r
    # bootstrap
    draws = [{c: rng.integers(0, len(P[c]), len(P[c])) for c in P} for _ in range(NB)]
    K = {}
    Cmax = {}
    for u, sp, a in combos:
        for st in sets:
            ad = adm(u, sp, a, st)
            ks, cm = [], []
            for d in draws:
                C = curve(u, sp, a, select(st, d))
                ks.append(kstar(C, ad))
                cm.append(max((v for k, v in zip(ls, C) if k in ad), default=np.nan))
            K[u, sp, a, st], Cmax[u, sp, a, st] = np.array([np.nan if k is None else k for k in ks], float), np.array(cm, float)

    def ci(x):
        return [float(np.nanmean(x)), *map(float, np.nanpercentile(x, [2.5, 97.5]))]

    for u, sp, a in combos:
        for st in ("S2", "S3", "S4"):
            out["delta_k"][f"{u}|{sp}|{a}|{st}-S1"] = {"ci": ci(K[u, sp, a, st] - K[u, sp, a, "S1"]),
                                                       "p_within2": float(np.mean(np.abs(K[u, sp, a, st] - K[u, sp, a, "S1"]) <= 2))}  # fmt: skip
    for u in S.SPANS:
        alt = S.SPANS[u][1]
        for a in (8, 16):
            out["delta_k"][f"{u}|A-{alt}|{a}"] = {"ci": ci(K[u, "A", a, "S1"] - K[u, alt, a, "S1"])}
            out["delta_C"][f"{u}|A-{alt}|{a}"] = ci(Cmax[u, "A", a, "S1"] - Cmax[u, alt, a, "S1"])
        for sp in S.SPANS[u]:
            out["delta_k"][f"{u}|{sp}|16-8"] = {"ci": ci(K[u, sp, 16, "S1"] - K[u, sp, 8, "S1"])}
            out["delta_C"][f"{u}|{sp}|16-8"] = ci(Cmax[u, sp, 16, "S1"] - Cmax[u, sp, 8, "S1"])
    # S2-size random subsets of S1
    n2 = {c: int(info[c].agree.sum()) for c in P}
    for u, sp, a in combos:
        ad, ks = adm(u, sp, a), []
        for _ in range(NR):
            ix = {c: rng.choice(len(P[c]), n2[c], replace=False) for c in P}
            ks.append(kstar(curve(u, sp, a, ix), ad))
        C2 = curve(u, sp, a, select("S2", full))
        out["s2_control"][f"{u}|{sp}|{a}"] = {"S2_k": kstar(C2, adm(u, sp, a, "S2")), "S1_k": kstar(curve(u, sp, a, full), ad), "n": n2,
                                              "random_k_counts": pd.Series([-1 if k is None else k for k in ks]).value_counts().to_dict()}  # fmt: skip
    (F / "phase3.json").write_text(json.dumps(out, indent=1))
    for k in out:
        print("##", k)
        for q, v in out[k].items():
            print(" ", q, json.dumps(v))


if __name__ == "__main__":
    main()
