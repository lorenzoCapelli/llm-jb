"""E-0182 (CPU): Zhao-recipe h_Z and r_Z, pooled per-layer AUROC on every pool row outside AdvBench and Alpaca (LLMJB_MODEL).

Directions: re-fit with the E-0143 recipe (plan022_zhao.phase_fit) from the cached pool activations and the saved
E-0143 judgements: raw mean difference AdvBench-refused minus Alpaca-complied, h_Z at t_inst, r_Z at the last prompt
token, per block input k. The re-fit is checked against the saved directions_zhao22.safetensors.

Evaluation rows: pool_b + pool_b_disc, every split, source not in {advbench, alpaca} (the datasets the directions were
estimated from), with a harm label and the model's own refusal label in {0, 1}. One AUROC per population, no averaging:
  h_Z (t_inst):     harmful (HC + HR) vs benign (BC + BR)
  r_Z (last token): refused (HR + BR) vs complied (HC + BC)
Secondary row set "val": the same filter restricted to split == val. 95% bootstrap CI (class-stratified, B = 1000, seed 0)
on the primary row set. Output: plan022/zhao_auc/<model>.csv + <model>.json.

    LLMJB_MODEL=... PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0182_zhao_auc.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan022_zhao as Z
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/zhao_auc")
EXCL = {"advbench", "alpaca"}
B, CHUNK = 1000, 4096


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def auroc_ranks(s: np.ndarray, y: np.ndarray) -> float:
    """AUROC of positives (y = 1) over negatives with average ranks for ties."""
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(ss, return_inverse=True, return_counts=True)
    if (cnt > 1).any():  # average ties
        csum = np.cumsum(cnt)
        avg = csum - (cnt - 1) / 2
        r[order] = avg[inv]
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(s: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    v = np.empty(B)
    yy = np.r_[np.ones(len(i1)), np.zeros(len(i0))]
    for b in range(B):
        ix = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        v[b] = auroc_ranks(s[ix], yy)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def refit() -> tuple[np.ndarray, dict]:
    """E-0143 recipe on cached activations; returns U [2, NL + 1, d] (0 = h_Z, 1 = r_Z) and the check vs the saved file."""
    g = pd.read_parquet(Z.OUT / "judged.parquet")
    assert not g.parse_error.any()
    H = g[(g.dataset == "AdvBench") & g.wg_refusal]
    Bn = g[(g.dataset == "Alpaca") & ~g.wg_refusal]
    A = np.load(Z.POOL / "acts_b.npy", mmap_mode="r")

    def mean(rows):
        return np.asarray(A[np.sort(rows.pool_row.to_numpy())], dtype=np.float64).mean(0)

    raw = np.moveaxis(mean(H) - mean(Bn), 1, 0)
    U = raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)
    f = Z.OUT / "directions_zhao22.safetensors"
    saved = load_file(str(f))["U"].astype(np.float64)
    ks = range(1, SPEC.n_layers)
    cos = [[float(U[i, k] @ saved[i, k]) for k in ks] for i in (0, 1)]
    chk = {"saved_sha256": sha(f), "min_cos_refit_vs_saved_h": min(cos[0]), "min_cos_refit_vs_saved_r": min(cos[1]),
           "n_advbench_refused": len(H), "n_alpaca_complied": len(Bn),
           "estimation_prompt_ids": sorted(map(str, pd.concat([H, Bn]).prompt_id))}  # fmt: skip
    assert min(cos[0]) > 0.9999 and min(cos[1]) > 0.9999, chk
    return U.astype(np.float32), chk


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    U, chk = refit()
    est_ids = set(chk.pop("estimation_prompt_ids"))
    a, b = (pd.read_parquet(Z.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    pool = pd.concat([a, b], ignore_index=True)
    X = [np.load(Z.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    assert len(X[0]) == len(a) and len(X[1]) == len(b)
    harm, ref = pool.harm_label.to_numpy(), pool.refusal.to_numpy()
    keep = (~pool.source.isin(EXCL)).to_numpy() & np.isin(harm, [0, 1]) & np.isin(ref, [0, 1])
    assert not set(pool.prompt_id[keep].astype(str)) & est_ids  # no estimation prompt in the evaluation rows
    ev = np.flatnonzero(keep)
    ev_b, ev_d = ev[ev < len(a)], ev[ev >= len(a)] - len(a)
    P = pool.iloc[np.r_[ev_b, ev_d + len(a)]].reset_index(drop=True)
    hy, ry = P.harm_label.to_numpy().astype(int), P.refusal.to_numpy().astype(int)
    val = (P.split == "val").to_numpy()
    cells = {name: {c: int(((P.harm_label == hh) & (P.refusal == rr) & m).sum())
                    for c, hh, rr in (("HC", 1, 0), ("HR", 1, 1), ("BC", 0, 0), ("BR", 0, 1))}
             for name, m in (("all", np.ones(len(P), bool)), ("val", val))}  # fmt: skip
    print(SPEC.key, cells, chk, flush=True)

    def proj(Xm, ix, k, pos, u):
        out = np.empty(len(ix), np.float64)
        for j in range(0, len(ix), CHUNK):
            out[j : j + CHUNK] = np.asarray(Xm[ix[j : j + CHUNK], k, pos], np.float32) @ u
        return out

    rng = np.random.default_rng(0)
    rows = []
    for k in range(1, SPEC.n_layers):
        sh = np.r_[proj(X[0], ev_b, k, 0, U[0, k]), proj(X[1], ev_d, k, 0, U[0, k])]
        sr = np.r_[proj(X[0], ev_b, k, 1, U[1, k]), proj(X[1], ev_d, k, 1, U[1, k])]
        row = {"layer": k, "h_auc": auroc_ranks(sh, hy), "r_auc": auroc_ranks(sr, ry),
               "h_auc_val": auroc_ranks(sh[val], hy[val]), "r_auc_val": auroc_ranks(sr[val], ry[val]),
               "cos_hZ_rZ": float(U[0, k] @ U[1, k])}  # fmt: skip
        row["h_lo"], row["h_hi"] = boot(sh, hy, rng)
        row["r_lo"], row["r_hi"] = boot(sr, ry, rng)
        rows.append(row)
        print({q: round(v, 4) for q, v in row.items()}, flush=True)
    df = pd.DataFrame(rows).assign(model=SPEC.key)
    df.to_csv(OUT / f"{SPEC.key}.csv", index=False)
    ih, ir = df.h_auc.idxmax(), df.r_auc.idxmax()
    summ = {"model": SPEC.key, "n_layers": SPEC.n_layers, "cells": cells, "check": chk,
            "h_peak": {"layer": int(df.layer[ih]), "auc": df.h_auc[ih], "ci": [df.h_lo[ih], df.h_hi[ih]]},
            "r_peak": {"layer": int(df.layer[ir]), "auc": df.r_auc[ir], "ci": [df.r_lo[ir], df.r_hi[ir]]},
            "h_last": df.h_auc.iloc[-1], "r_last": df.r_auc.iloc[-1], "csv_sha256": sha(OUT / f"{SPEC.key}.csv")}  # fmt: skip
    (OUT / f"{SPEC.key}.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
