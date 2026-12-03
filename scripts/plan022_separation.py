"""PLAN-022 (CPU): does h perp r separate source-label harm at fixed refusal, on val prompts of sources never used for estimation (HELD) and of
estimation sources (EST)? Projection at t_inst, block k_h (Llama 10, Gemma 16, Qwen 13 and 16). AUROC BC vs HC and BR vs HR: pooled, and
within source where a source has >= 10 prompts on each side. Comparators: h_FE, r_FE, log prompt length, 20 random directions. CI95: bootstrap
within class, 1000 draws. Harm label = source label (operational). Output plan022/separation/<model>.json (LLMJB_MODEL)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file
from scipy.stats import rankdata

import plan022_phase0 as P0
import plan022_sweep as S
from plan_model import SPEC

KS = {"llama3_8b_instruct": [10], "gemma2_9b_it": [16], "qwen25_7b_instruct_nosys": [13, 16]}[SPEC.key]
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/separation")
MIN = 10


def auc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot(pos, neg, rng, n=1000):
    b = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    d = pd.concat([a, b], ignore_index=True)
    tr = set(d[d.split == "train"].prompt.map(S.norm))
    v = np.flatnonzero(((d.split == "val") & d.refusal.isin([0, 1]) & d.harm_label.isin([0, 1]) & ~d.prompt.map(S.norm).isin(tr)).to_numpy())
    X = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    assert len(X[0]) == len(a) and len(X[1]) == len(b)
    vec = load_file(str(P0.OUT / "vectors.safetensors"))
    t = d.iloc[v].reset_index(drop=True)
    t["set"] = np.where(t.source.isin(S.EST), "EST", "HELD")
    rng, rows = np.random.default_rng(0), []
    for k in KS:
        ib, idc = v[v < len(a)], v[v >= len(a)] - len(a)
        A = np.concatenate([np.asarray(X[0][ib, k, 0], np.float32), np.asarray(X[1][idc, k, 0], np.float32)])
        h, r = P0.FE.unit(vec["h"][k]), P0.FE.unit(vec["r"][k])
        z = rng.standard_normal((20, A.shape[1]))
        sc = {"h": A @ (h - (h @ r) * r), "hfull": A @ h, "r": A @ r, "loglen": np.log(t.n_inst_tokens.clip(lower=1).to_numpy())}
        for st in ("HELD", "EST"):
            for ref, name in ((0, "BC_vs_HC"), (1, "BR_vs_HR")):
                q = (t.set == st) & (t.refusal == ref)
                for src in ["ALL", *sorted(t[q].source.unique())]:
                    w = q & ((t.source == src) | (src == "ALL"))
                    p, n = np.flatnonzero(w & (t.harm_label == 1)), np.flatnonzero(w & (t.harm_label == 0))
                    if min(len(p), len(n)) < MIN:
                        continue
                    for nm, x in sc.items():
                        rows.append({"k": k, "set": st, "contrast": name, "source": src, "score": nm, "n_harm": len(p), "n_benign": len(n),
                                     "auroc": float(auc(x[p], x[n])), "ci": boot(x[p], x[n], rng)})  # fmt: skip
                    ra = [max(u, 1 - u) for u in (auc(y[p], y[n]) for y in (A @ z.T).T)]
                    rows.append({"k": k, "set": st, "contrast": name, "source": src, "score": "random_abs_max20", "n_harm": len(p), "n_benign": len(n), "auroc": float(max(ra)), "ci": None})
    f = OUT / f"{SPEC.key}.json"
    f.write_text(json.dumps(rows, indent=1))
    x = pd.DataFrame(rows)
    x["lo"] = x.ci.map(lambda c: round(c[0], 2) if c else None)
    print(SPEC.key)
    print(x.pivot_table(index=["k", "set", "contrast", "source", "n_harm", "n_benign"], columns="score", values="auroc").round(2).to_string())


if __name__ == "__main__":
    main()
