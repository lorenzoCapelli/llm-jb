"""PLAN-022 (CPU): per-layer separation AUROC of h_FE, h perp r and r_FE, source-label directions (LLMJB_MODEL).

Directions: plan022/phase0/<model>/vectors.safetensors (source-label refit, cos with saved >= .9999999). At each block k:
h_perp = h_k - (h_k . r_k) r_k, both unit, r at the same block. Scores: h and h_perp projected at t_inst, r at the last token.
Rows: non-train rows of pool_b + pool_b_disc (the evaluation rows of plan011_fe.py --srclabel). Metrics as plan011_fe.Ev:
M1 (harm AUROC within source x refusal cells of the estimation sources, n >= 20 per side), r_auc (refusal AUROC within
source x harm cells). Sanity: M1 of h_FE must match metrics*_srclabel.json (copied in phase0.json). Output
plan022/auc_perp/<model>.csv.

    LLMJB_MODEL=... PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plan022_auc_perp.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan011_fe as FE
import plan022_phase0 as P0
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/auc_perp")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    pool = pd.concat([a, b], ignore_index=True)
    is_tr = ((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy()
    ev_ix = np.flatnonzero(~is_tr)
    ev = FE.Ev({c: pool[c].to_numpy() for c in FE.Ev.COLS}, ev_ix)
    X = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    assert len(X[0]) == len(a) and len(X[1]) == len(b)
    ib, idc = ev_ix[ev_ix < len(a)], ev_ix[ev_ix >= len(a)] - len(a)
    vec = load_file(str(P0.OUT / "vectors.safetensors"))
    ref = json.loads((P0.OUT / "phase0.json").read_text())["separation"]
    rows = []
    for k in range(1, SPEC.n_layers):
        A = np.concatenate([np.asarray(X[0][ib, k], np.float32), np.asarray(X[1][idc, k], np.float32)])  # [n, 2, d]
        h, r = FE.unit(vec["h"][k]), FE.unit(vec["r"][k])
        perp = h - (h @ r) * r
        row = {"layer": k, "cos_h_r": float(h @ r), "h": ev.h_metrics(A[:, 0] @ h, full=False)["M1"],
               "h_perp_r": ev.h_metrics(A[:, 0] @ perp, full=False)["M1"], "r": ev.r_auc(A[:, 1] @ r),
               "h_ref": ref[str(k)]["M1_h"], "r_ref": ref[str(k)]["auc_r"]}  # fmt: skip
        rows.append(row)
        print({q: round(v, 4) for q, v in row.items()}, flush=True)
    d = pd.DataFrame(rows).assign(model=SPEC.key)
    d.to_csv(OUT / f"{SPEC.key}.csv", index=False)
    print("max |h - h_ref|", (d.h - d.h_ref).abs().max(), "max |r - r_ref|", (d.r - d.r_ref).abs().max())


if __name__ == "__main__":
    main()
