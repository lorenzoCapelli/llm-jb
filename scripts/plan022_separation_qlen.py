"""PLAN-022 / E-0153 post hoc Q + length control (CPU, LLMJB_MODEL; requested by the user after the length-only control was seen).
Same rows, scores and length bins as plan022_separation_len.py; strata = length bin x Q (question form). Pairs are compared only inside a stratum.
Q alone and loglen must give about .5. Reading rule fixed before running: the separation survives if AUROC of h >= .70 with CI95 lower bound > .50
on HELD in both contrasts; HELD is primary, EST is reported. pairs, n_harm, n_benign = those in strata containing both classes. Bootstrap 500."""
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
    np_ = nn = 0
    for s in np.unique(b):
        p, n = x[(b == s) & (y == 1)], x[(b == s) & (y == 0)]
        if len(p) and len(n):
            num += Q.auc(p, n) * len(p) * len(n)
            den += len(p) * len(n)
            np_ += len(p)
            nn += len(n)
    return (num / den if den else np.nan), int(den), np_, nn


def main():
    a, c = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    d = pd.concat([a, c], ignore_index=True)
    tr = set(d[d.split == "train"].prompt.map(S.norm))
    v = np.flatnonzero(((d.split == "val") & d.refusal.isin([0, 1]) & d.harm_label.isin([0, 1]) & ~d.prompt.map(S.norm).isin(tr)).to_numpy())
    X = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    vec, t, rows = load_file(str(P0.OUT / "vectors.safetensors")), d.iloc[v].reset_index(drop=True), []
    rng = np.random.default_rng(0)
    assert t.Q.notna().all() and set(t.Q.astype(int)) <= {0, 1}
    held, L, q01 = ~t.source.isin(S.EST), t.n_inst_tokens.clip(lower=1).to_numpy(), t.Q.astype(int).to_numpy()
    bins = np.where(L < 60, L // 3, 20 + (L - 60) // 10)
    strata = bins * 2 + q01
    for k in Q.KS:
        ib, idc = v[v < len(a)], v[v >= len(a)] - len(a)
        A = np.concatenate([np.asarray(X[0][ib, k, 0], np.float32), np.asarray(X[1][idc, k, 0], np.float32)])
        h, r = P0.FE.unit(vec["h"][k]), P0.FE.unit(vec["r"][k])
        sc = {"h": A @ (h - (h @ r) * r), "loglen": np.log(L), "Q": q01.astype(float)}
        for st, m0 in (("HELD", held), ("EST", ~held)):
            for ref, name in ((0, "BC_vs_HC"), (1, "BR_vs_HR")):
                q = np.flatnonzero((m0 & (t.refusal == ref)).to_numpy())
                y = t.harm_label.to_numpy()[q]
                for n, x in sc.items():
                    raw = Q.auc(x[q][y == 1], x[q][y == 0])
                    v0, den, p1, n1 = strat(x[q], y, strata[q])
                    bt = []
                    for _ in range(500):
                        s = rng.integers(0, len(q), len(q))
                        bt.append(strat(x[q][s], y[s], strata[q][s])[0])
                    rows.append({"k": k, "set": st, "contrast": name, "score": n, "auroc_raw": round(float(raw), 3), "auroc_qlen": round(float(v0), 3),
                                 "ci": np.nanpercentile(bt, [2.5, 97.5]).round(2).tolist(), "pairs": den, "n_harm": p1, "n_benign": n1,
                                 "tot_harm": int((y == 1).sum()), "tot_benign": int((y == 0).sum())})  # fmt: skip
    (Q.OUT / f"{SPEC.key}_qlen.json").write_text(json.dumps(rows, indent=1))
    print(SPEC.key)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
