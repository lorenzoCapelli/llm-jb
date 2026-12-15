"""PLAN-022 (CPU, post hoc, descriptive): cross-separation AUROC per layer (LLMJB_MODEL). Companion of plan022_auc_perp.py.

Same rows, directions, positions and metrics as plan022_auc_perp.py, with the labels swapped:
  r_harm      r_FE projected at the last token, scored as HARM (M1: harmful vs benign within source x refusal cells of the
              estimation sources, n >= 20 per side) -> does r carry harm beyond refusal?
  hperp_ref   h perp r projected at t_inst, scored as REFUSAL (r_auc: refused vs complied within source x harm cells)
              -> does h perp r carry refusal beyond harm?
  h_ref       h_FE (not orthogonalised) at t_inst, scored as REFUSAL (reference: what the r component of h contributes).
Matched AUROCs (h_perp_r harm, r refusal) are recomputed as a check against plan022/auc_perp/<model>.csv.
AUROCs are signed (not flipped): .5 = no separation, < .5 = separation in the opposite direction.
Output plan022/auc_perp/<model>_cross.csv.

    LLMJB_MODEL=... PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plan022_auc_cross.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan011_fe as FE
import plan022_phase0 as P0
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/auc_perp")


def main() -> None:
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    pool = pd.concat([a, b], ignore_index=True)
    is_tr = ((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy()
    ev_ix = np.flatnonzero(~is_tr)
    ev = FE.Ev({c: pool[c].to_numpy() for c in FE.Ev.COLS}, ev_ix)
    X = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    ib, idc = ev_ix[ev_ix < len(a)], ev_ix[ev_ix >= len(a)] - len(a)
    vec = load_file(str(P0.OUT / "vectors.safetensors"))
    rows = []
    for k in range(1, SPEC.n_layers):
        A = np.concatenate([np.asarray(X[0][ib, k], np.float32), np.asarray(X[1][idc, k], np.float32)])  # [n, 2, d]
        h, r = FE.unit(vec["h"][k]), FE.unit(vec["r"][k])
        perp = h - (h @ r) * r
        s_perp, s_h, s_r = A[:, 0] @ perp, A[:, 0] @ h, A[:, 1] @ r
        row = {"layer": k, "hperp_harm": ev.h_metrics(s_perp, full=False)["M1"], "r_ref": ev.r_auc(s_r),
               "r_harm": ev.h_metrics(s_r, full=False)["M1"], "hperp_ref": ev.r_auc(s_perp), "h_ref": ev.r_auc(s_h)}  # fmt: skip
        rows.append(row)
        print({q: round(v, 4) for q, v in row.items()}, flush=True)
    d = pd.DataFrame(rows).assign(model=SPEC.key)
    old = pd.read_csv(OUT / f"{SPEC.key}.csv").set_index("layer")
    print("check max |hperp_harm - h_perp_r|", (d.set_index("layer").hperp_harm - old.h_perp_r).abs().max(),
          "max |r_ref - r|", (d.set_index("layer").r_ref - old.r).abs().max())  # fmt: skip
    d.to_csv(OUT / f"{SPEC.key}_cross.csv", index=False)


if __name__ == "__main__":
    main()
