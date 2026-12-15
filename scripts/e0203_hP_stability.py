"""E-0203 (CPU): stability of h_P (split-half / source-split / bootstrap) vs permuted-J null; E-0202 data.

Preregistration and rules: experiments/E-0203-*/report.md.

    LLMJB_MODEL=<key> PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0203_hP_stability.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import e0194_construct_validity as E94
from e0202_hP_pilot import Ridge, centre_within, remove, spearman_cols, unit, ycentre, zwithin

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/mounts/work/lorenzo/llm-jb/e0203")
EXP = next((ROOT / "experiments").glob("E-0203-*"))
SEED, NSPLIT, NSRC, NBOOT = 0, 100, 50, 200


def fit(X, y, strata, rows):
    """Ridge on rows (X already centred within stratum over all rows; y centred within stratum on rows)."""
    yc = ycentre(y, strata, rows)[rows]
    w, _ = Ridge(X[rows]).fit(yc)
    return unit(w)


def xrho(X, y, strata, w, rows):
    s = X[rows] @ w
    return float(spearman_cols(np.column_stack([zwithin(y[rows], strata[rows]), zwithin(s, strata[rows])]))[0])


def half_split(strata, rng):
    a = np.zeros(len(strata), bool)
    for g in np.unique(strata):
        idx = rng.permutation(np.flatnonzero(strata == g))
        a[idx[: len(idx) // 2]] = True
    return a


def perm_within(y, strata, rows, rng):
    yp = y.copy()
    for g in np.unique(strata[rows]):
        idx = np.flatnonzero(rows & (strata == g))
        yp[idx] = y[rng.permutation(idx)]
    return yp


def pair_stats(X, y, strata, A, B):
    wa, wb = fit(X, y, strata, A), fit(X, y, strata, B)
    return abs(float(wa @ wb)), 0.5 * (xrho(X, y, strata, wa, B) + xrho(X, y, strata, wb, A))


def q(v, p):
    return float(np.percentile(v, p))


def main() -> None:
    import plan022_phase0 as P0
    from safetensors.numpy import load_file

    from plan_model import SPEC

    key, (kh, kr) = SPEC.key, E94.BLOCKS[SPEC.key]
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    vec_path = P0.OUT / "vectors.safetensors"
    assert hashlib.sha256(vec_path.read_bytes()).hexdigest().startswith(E94.VEC_SHA[key])
    sc94 = pd.read_parquet(E94.OUT / key / "scores.parquet")
    p = sc94[["cell", "source", "Jbar"]].copy()
    strata = (p.cell + "|" + p.source).to_numpy()
    keep = pd.Series(strata).map(pd.Series(strata).value_counts()).to_numpy() >= 3
    p, strata = p[keep], strata[keep]
    n = len(p)
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    loc = {pid: (0, i) for i, pid in enumerate(a.prompt_id)} | {pid: (1, i) for i, pid in enumerate(b.prompt_id)}
    A_ = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    Xh = np.empty((n, A_[0].shape[-1]), np.float64)
    for j, pid in enumerate(p.index):
        f, i = loc[pid]
        Xh[j] = A_[f][i, kh, 0]
    v = load_file(str(vec_path))
    hk, rkh, rkr = unit(v["h"][kh]), unit(v["r"][kh]), unit(v["r"][kr])
    hperp = unit(hk - (hk @ rkh) * rkh)
    y = p.Jbar.to_numpy()
    src = p.source.to_numpy()
    d = Xh.shape[1]

    Xc = centre_within(Xh, strata)
    variants = {"hP": Xc, "hPperp": remove(Xc, [rkh, rkr])}
    allrows = np.ones(n, bool)
    res = {}
    for name, X in variants.items():
        w_all = fit(X, y, strata, allrows)
        # S1 random split-half and null
        s1, s1n = [], []
        for _ in range(NSPLIT):
            A = half_split(strata, rng)
            s1.append(pair_stats(X, y, strata, A, ~A))
            yp = perm_within(perm_within(y, strata, A, rng), strata, ~A, rng)
            s1n.append(pair_stats(X, yp, strata, A, ~A))
        s1, s1n = np.array(s1), np.array(s1n)
        # S2 source split-half
        usrc = np.unique(src)
        s2, tries = [], 0
        while len(s2) < NSRC and tries < 10000:
            tries += 1
            g = rng.permutation(usrc)[: len(usrc) // 2]
            A = np.isin(src, g)
            if min(A.mean(), 1 - A.mean()) < 0.35:
                continue
            s2.append(pair_stats(X, y, strata, A, ~A))
        s2 = np.array(s2)
        # S3 bootstrap (stratified)
        boot = []
        for _ in range(NBOOT):
            idx = np.concatenate([rng.choice(np.flatnonzero(strata == g_), (strata == g_).sum()) for g_ in np.unique(strata)])
            Xb = centre_within(X[idx], strata[idx])
            wb = unit(Ridge(Xb).fit(ycentre(y[idx], strata[idx], np.ones(len(idx), bool)))[0])
            boot.append([abs(wb @ w_all), abs(wb @ hk), abs(wb @ hperp)])
        boot = np.array(boot)
        # PC share
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        proj = (Vt @ w_all) ** 2
        # Q2 corrected cosines, interval over splits
        c_split = np.clip(s1[:, 0], 1e-6, None)
        Rsb = 2 * c_split / (1 + c_split)
        cos_hFE, cos_hperp = abs(float(w_all @ hk)), abs(float(w_all @ hperp))
        corr = {}
        for nm, c0 in (("hFE", cos_hFE), ("hperp", cos_hperp)):
            vals = c0 / np.sqrt(Rsb)
            cm = float(c0 / np.sqrt(2 * np.median(c_split) / (1 + np.median(c_split))))
            lo, hi = q(vals, 2.5), q(vals, 97.5)
            corr[nm] = {"raw": c0, "corrected": cm, "ci": [lo, hi],
                        "verdict": "DISTINCT" if hi < 0.5 else ("SIMILAR" if lo > 0.5 else "UNRESOLVED")}
        stable = bool(np.median(s1[:, 0]) > q(s1n[:, 0], 95) and np.median(s1[:, 1]) > s1n[:, 1].max())
        res[name] = {
            "S1_cos": [float(np.median(s1[:, 0])), q(s1[:, 0], 2.5), q(s1[:, 0], 97.5)],
            "S1_xrho": [float(np.median(s1[:, 1])), q(s1[:, 1], 2.5), q(s1[:, 1], 97.5)],
            "null_cos": [float(np.median(s1n[:, 0])), q(s1n[:, 0], 95), float(s1n[:, 0].max())],
            "null_xrho": [float(np.median(s1n[:, 1])), q(s1n[:, 1], 95), float(s1n[:, 1].max())],
            "S2_cos": [float(np.median(s2[:, 0])), q(s2[:, 0], 2.5), q(s2[:, 0], 97.5)],
            "S2_xrho": [float(np.median(s2[:, 1])), q(s2[:, 1], 2.5), q(s2[:, 1], 97.5)],
            "S2_n": len(s2),
            "boot_cos_all": [float(np.median(boot[:, 0])), q(boot[:, 0], 2.5), q(boot[:, 0], 97.5)],
            "boot_cos_hFE": [float(np.median(boot[:, 1])), q(boot[:, 1], 2.5), q(boot[:, 1], 97.5)],
            "boot_cos_hperp": [float(np.median(boot[:, 2])), q(boot[:, 2], 2.5), q(boot[:, 2], 97.5)],
            "pc_share_top10": float(proj[:10].sum()), "pc_share_top50": float(proj[:50].sum()),
            "random_cos_expected": float(np.sqrt(2 / np.pi / d)),
            "Q2": corr, "Q1": "STABLE" if stable else "UNSTABLE",
        }
        print(key, name, json.dumps({k: res[name][k] for k in ("S1_cos", "S1_xrho", "null_cos", "null_xrho", "S2_cos", "S2_xrho", "Q1")}), flush=True)
    metrics = {"model": key, "block_h": kh, "n": n, "d": d,
               "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "results": res}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (EXP / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
