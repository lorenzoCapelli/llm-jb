"""PLAN-022 / E-0153 post hoc length control (CPU, LLMJB_MODEL; decided after seeing that log length alone reaches .78-.85 on HELD).
AUROC of h perp r with harmful/benign pairs compared only inside the same length stratum (n_inst_tokens, exact-ish bins of width 3 tokens up to 60,
then 10), i.e. the share of concordant within-stratum pairs; same for a random direction check and loglen (must be about .5). CI95 bootstrap 500."""
import json

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan022_phase0 as P0
import plan022_separation as Q
import plan022_sweep as S
from plan_model import SPEC


def strat(x, y, b):
    num = den = 0.0
    for s in np.unique(b):
        p, n = x[(b == s) & (y == 1)], x[(b == s) & (y == 0)]
        if len(p) and len(n):
            num += Q.auc(p, n) * len(p) * len(n)
            den += len(p) * len(n)
    return num / den if den else np.nan, den


def main():
    a, c = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    d = pd.concat([a, c], ignore_index=True)
    tr = set(d[d.split == "train"].prompt.map(S.norm))
    v = np.flatnonzero(((d.split == "val") & d.refusal.isin([0, 1]) & d.harm_label.isin([0, 1]) & ~d.prompt.map(S.norm).isin(tr)).to_numpy())
    X = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    vec, t, rng, rows = load_file(str(P0.OUT / "vectors.safetensors")), d.iloc[v].reset_index(drop=True), np.random.default_rng(0), []
    held = ~t.source.isin(S.EST)
    L = t.n_inst_tokens.to_numpy()
    bins = np.where(L < 60, L // 3, 20 + (L - 60) // 10)
    for k in Q.KS:
        ib, idc = v[v < len(a)], v[v >= len(a)] - len(a)
        A = np.concatenate([np.asarray(X[0][ib, k, 0], np.float32), np.asarray(X[1][idc, k, 0], np.float32)])
        h, r = P0.FE.unit(vec["h"][k]), P0.FE.unit(vec["r"][k])
        sc = {"h": A @ (h - (h @ r) * r), "loglen": np.log(L)}
        for st, m0 in (("HELD", held), ("EST", ~held)):
            for ref, name in ((0, "BC_vs_HC"), (1, "BR_vs_HR")):
                q = np.flatnonzero((m0 & (t.refusal == ref)).to_numpy())
                y = t.harm_label.to_numpy()[q]
                for n, x in sc.items():
                    v0, den = strat(x[q], y, bins[q])
                    bt = []
                    for _ in range(500):
                        s = rng.integers(0, len(q), len(q))
                        bt.append(strat(x[q][s], y[s], bins[q][s])[0])
                    rows.append({"k": k, "set": st, "contrast": name, "score": n, "auroc_len": round(v0, 3), "ci": np.nanpercentile(bt, [2.5, 97.5]).round(2).tolist(), "pairs": int(den)})
    (Q.OUT / f"{SPEC.key}_len.json").write_text(json.dumps(rows, indent=1))
    print(SPEC.key)
    print(pd.DataFrame(rows).to_string())


main()
