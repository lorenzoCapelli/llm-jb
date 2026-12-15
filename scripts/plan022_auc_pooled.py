"""PLAN-022 (CPU): per-layer POOLED AUROC of h perp r and r_FE (no within-cell averaging), LLMJB_MODEL.

Same rows, directions and tokens as plan022_auc_perp.py (non-train rows of pool_b + pool_b_disc; h perp r = h - (h.r) r at
t_inst, r at the last token). Instead of averaging AUROCs within source x cell strata, one AUROC per population:
  h_perp_r: (HC, HR) vs (BC, BR)      r: (HR, BR) vs (HC, BC)
on two row sets, identical for both curves: "est" (WildJailbreak, CoCoNot, OR-Bench, the sources used by M1) and "all"
(every evaluation row with a harm and refusal label). Output plan022/auc_pooled/<model>.csv.

    LLMJB_MODEL=... PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plan022_auc_pooled.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan011_fe as FE
import plan022_phase0 as P0
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/auc_pooled")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    pool = pd.concat([a, b], ignore_index=True)
    is_tr = ((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy()
    ev_ix = np.flatnonzero(~is_tr)
    X = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    assert len(X[0]) == len(a) and len(X[1]) == len(b)
    ib, idc = ev_ix[ev_ix < len(a)], ev_ix[ev_ix >= len(a)] - len(a)
    ev = pool.iloc[np.r_[ib, idc + len(a)]].reset_index(drop=True)  # same row order as A below
    harm, ref = ev.harm_label.to_numpy(), ev.refusal.to_numpy()
    lab = np.isin(harm, [0, 1]) & np.isin(ref, [0, 1])
    sets = {"est": lab & ev.source.isin(FE.EST_BOTH).to_numpy(), "all": lab}
    vec = load_file(str(P0.OUT / "vectors.safetensors"))
    rows = []
    for k in range(1, SPEC.n_layers):
        A = np.concatenate([np.asarray(X[0][ib, k], np.float32), np.asarray(X[1][idc, k], np.float32)])  # [n, 2, d]
        h, r = FE.unit(vec["h"][k]), FE.unit(vec["r"][k])
        perp = FE.unit(h - (h @ r) * r)
        sh, sr = A[:, 0] @ perp, A[:, 1] @ r
        row = {"layer": k}
        for name, m in sets.items():
            row[f"h_perp_r_{name}"] = FE.auroc(sh[m & (harm == 1)], sh[m & (harm == 0)])
            row[f"r_{name}"] = FE.auroc(sr[m & (ref == 1)], sr[m & (ref == 0)])
        rows.append(row)
        print({q: round(v, 4) for q, v in row.items()}, flush=True)
    counts = {f"n_{c}_{name}": int((m & (harm == hh) & (ref == rr)).sum())
              for name, m in sets.items() for c, hh, rr in (("HC", 1, 0), ("HR", 1, 1), ("BC", 0, 0), ("BR", 0, 1))}
    print(counts)
    pd.DataFrame(rows).assign(model=SPEC.key, **counts).to_csv(OUT / f"{SPEC.key}.csv", index=False)


if __name__ == "__main__":
    main()
