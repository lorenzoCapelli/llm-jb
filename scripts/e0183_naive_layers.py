"""E-0183 extension (2026-12-09, post hoc, descriptive): the naive part of e0183_reviewer_cpu.py at every block.

At each block l, on the training rows that estimate h (plan022_phase0: pool_b + pool_b_disc, split train, roles
est_both/est_one), the classic HR - BC difference-in-means direction (mean harmful-refused minus mean benign-complied) is
built at two positions: t_inst (where h is estimated) and the last prompt token (where r is estimated, and where Arditi
et al. read their direction). Reported: its cosine with h(l) and r(l) of the joint fit, and cos(h(l), r(l)).
At block l = 11 / 16 / 16 and t_inst this reproduces the naive part of E-0183 (asserted against naive_<model>.json).

    LLMJB_MODEL=<model> PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0183_naive_layers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan022_phase0 as P
from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / "experiments").glob("E-0183-*"))
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


def main() -> None:
    pool = pd.concat([pd.read_parquet(P.POOL / "pool_b.parquet"), pd.read_parquet(P.POOL / "pool_b_disc.parquet")], ignore_index=True)
    tr = np.flatnonzero(((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy())  # as plan022_phase0
    dt = pool.iloc[tr].reset_index(drop=True)
    n_b = len(pd.read_parquet(P.POOL / "pool_b.parquet", columns=["prompt_id"]))
    A = [np.load(P.POOL / "acts_b.npy", mmap_mode="r"), np.load(P.POOL / "acts_b_disc.npy", mmap_mode="r")]
    ib, idc = tr[tr < n_b], tr[tr >= n_b] - n_b
    H, R = dt.harm_label.to_numpy() == 1, dt.refusal.to_numpy() == 1
    hr, bc = H & R, ~H & ~R
    v = load_file(str(P.OUT / "vectors.safetensors"))
    rows = []
    for l in range(1, v["h"].shape[0]):
        h, r = unit(v["h"][l].astype(np.float64)), unit(v["r"][l].astype(np.float64))
        row = {"layer": l, "cos_h_r": float(h @ r)}
        for pos, name in ((0, "t_inst"), (1, "last")):
            X = np.concatenate([np.asarray(A[0][ib, l, pos], np.float32), np.asarray(A[1][idc, l, pos], np.float32)])
            d = unit(X[hr].mean(0, dtype=np.float64) - X[bc].mean(0, dtype=np.float64))
            row[f"cos_dim_h_{name}"], row[f"cos_dim_r_{name}"] = float(d @ h), float(d @ r)
        rows.append(row)
        print(row, flush=True)
    ref = json.loads((EXP / f"naive_{SPEC.key}.json").read_text())["dim_HR_minus_BC"]
    at = next(x for x in rows if x["layer"] == BLOCK)
    np.testing.assert_allclose([at["cos_dim_h_t_inst"], at["cos_dim_r_t_inst"]], [ref["cos_h"], ref["cos_r_t_inst"]], atol=2e-3)
    out = {"model": SPEC.key, "n_train_rows": len(dt), "n_HR": int(hr.sum()), "n_BC": int(bc.sum()), "block_check": BLOCK, "layers": rows}
    (EXP / f"naive_layers_{SPEC.key}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
