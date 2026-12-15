"""E-0182 addendum (CPU): per-layer AUROC of h_Z perp r_Z (harmful vs benign) on the E-0182 rows (LLMJB_MODEL).

h_Z perp r_Z = unit(h_Z - (h_Z . r_Z) r_Z) at the same block, projected at t_inst (the steering vector of E-0185).
Rows: as e0182_zhao_auc.py (every pool_b + pool_b_disc row outside AdvBench/Alpaca with harm and refusal labels).
  pooled:      (HC + HR) vs (BC + BR)                       [primary, as E-0182]
  complied:    HC vs BC;  refused: HR vs BR                  [within refusal stratum]
Also repeats h_Z (full) for a same-run comparison. 95% class-stratified bootstrap on the pooled AUROC (B = 200, seed 0).
Output: plan022/zhao_auc/perp_<model>.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import e0182_zhao_auc as E
import plan022_zhao as Z
from plan_model import SPEC

B = 200


def main() -> None:
    U, _ = E.refit()
    a, b = (pd.read_parquet(Z.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    pool = pd.concat([a, b], ignore_index=True)
    X = [np.load(Z.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    harm, ref = pool.harm_label.to_numpy(), pool.refusal.to_numpy()
    keep = (~pool.source.isin(E.EXCL)).to_numpy() & np.isin(harm, [0, 1]) & np.isin(ref, [0, 1])
    ev = np.flatnonzero(keep)
    ev_b, ev_d = ev[ev < len(a)], ev[ev >= len(a)] - len(a)
    P = pool.iloc[np.r_[ev_b, ev_d + len(a)]].reset_index(drop=True)
    hy, ry = P.harm_label.to_numpy().astype(int), P.refusal.to_numpy().astype(int)
    comp, refd = ry == 0, ry == 1

    def proj(Xm, ix, k, u):
        out = np.empty(len(ix))
        for j in range(0, len(ix), E.CHUNK):
            out[j : j + E.CHUNK] = np.asarray(Xm[ix[j : j + E.CHUNK], k, 0], np.float32) @ u
        return out

    rng = np.random.default_rng(0)
    rows = []
    for k in range(1, SPEC.n_layers):
        h, r = U[0, k].astype(np.float64), U[1, k].astype(np.float64)
        perp = h - (h @ r) * r
        perp /= np.linalg.norm(perp)
        row = {"layer": k}
        for name, u in (("perp", perp), ("hZ", h)):
            s = np.r_[proj(X[0], ev_b, k, u), proj(X[1], ev_d, k, u)]
            row[f"{name}_pooled"] = E.auroc_ranks(s, hy)
            row[f"{name}_complied"] = E.auroc_ranks(s[comp], hy[comp])
            row[f"{name}_refused"] = E.auroc_ranks(s[refd], hy[refd])
            if name == "perp":
                i1, i0 = np.flatnonzero(hy == 1), np.flatnonzero(hy == 0)
                yy = np.r_[np.ones(len(i1)), np.zeros(len(i0))]
                v = [E.auroc_ranks(s[np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]], yy) for _ in range(B)]
                row["perp_lo"], row["perp_hi"] = np.percentile(v, [2.5, 97.5])
        rows.append(row)
        print({q: round(float(v), 3) for q, v in row.items()}, flush=True)
    pd.DataFrame(rows).assign(model=SPEC.key).to_csv(E.OUT / f"perp_{SPEC.key}.csv", index=False)


if __name__ == "__main__":
    main()
