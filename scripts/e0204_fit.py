"""E-0204 step 1 (CPU): h_P per block (k >= l), bagged h_P at l, natural scale and percentiles. Protocol: experiments/E-0204-*/report.md.

h_P(k): ridge of Jbar on the t_inst activation at block k, centred within cell x source, GCV penalty (E-0202 code), all E-0202 rows,
r(k) projected out (at l also r(k_r) of E-0194). Unit; sign so that the projection correlates positively with J.
sigma_P(k), q05/q95(l): natural t_inst projection over pool train rows (never used to fit h_P).

    LLMJB_MODEL=<key> PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0204_fit.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import e0194_construct_validity as E94
from e0202_hP_pilot import Ridge, centre_within, remove, unit, ycentre

OUT = Path("/mounts/work/lorenzo/llm-jb/e0204")
L = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}
SEED, NBAG, NTRAIN = 0, 200, 3000


def main() -> None:
    import plan022_phase0 as P0
    from safetensors.numpy import load_file, save_file

    from plan_model import SPEC

    key, l, kr = SPEC.key, L[SPEC.key], E94.BLOCKS[SPEC.key][1]
    NL = SPEC.n_layers
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    vec_path = P0.OUT / "vectors.safetensors"
    assert hashlib.sha256(vec_path.read_bytes()).hexdigest().startswith(E94.VEC_SHA[key])
    v = load_file(str(vec_path))
    sc = pd.read_parquet(E94.OUT / key / "scores.parquet")
    p = sc[["cell", "source", "Jbar"]].copy()
    st = (p.cell + "|" + p.source).to_numpy()
    keep = pd.Series(st).map(pd.Series(st).value_counts()).to_numpy() >= 3
    p, st = p[keep], st[keep]
    n = len(p)
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    loc = {pid: (0, i) for i, pid in enumerate(a.prompt_id)} | {pid: (1, i) for i, pid in enumerate(b.prompt_id)}
    A = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    X = np.empty((n, *A[0].shape[1:2], A[0].shape[-1]), np.float32)  # cache has NL + 1 hidden states
    for j, pid in enumerate(p.index):
        f, i = loc[pid]
        X[j] = A[f][i, :, 0]
    y = p.Jbar.to_numpy()
    yc = ycentre(y, st, np.ones(n, bool))
    # pool train rows (disjoint from the fit rows: the E-0202 rows are val)
    tr = a.index[(a.split == "train").to_numpy()].to_numpy()
    assert not set(a.prompt_id.iloc[tr]) & set(p.index)
    tr = np.sort(np.random.default_rng(SEED).choice(tr, NTRAIN, replace=False))
    Xt = np.asarray(A[0][tr][:, :, 0], np.float32)

    r = {k: unit(v["r"][k].astype(np.float64)) for k in range(NL)}
    hP = np.zeros((NL, X.shape[-1]), np.float32)
    sig = np.zeros(NL, np.float32)
    lam, fitrho = {}, {}
    for k in range(l, NL):
        Xk = X[:, k].astype(np.float64)
        rm = [r[k]] + ([r[kr]] if k == l and kr != l else [])
        Xc = remove(centre_within(Xk, st), rm)
        w, lm_ = Ridge(Xc).fit(yc)
        w = remove(w[None], rm)[0]
        w = unit(w) * (1 if np.corrcoef(Xc @ w, yc)[0, 1] > 0 else -1)
        hP[k] = w
        sig[k] = float((Xt[:, k] @ w).std())
        lam[k], fitrho[k] = lm_, float(np.corrcoef(Xc @ w, yc)[0, 1])
        print(key, k, "lambda %.3g in-sample r %.3f sigma %.4f" % (lm_, fitrho[k], sig[k]), flush=True)
    # bagged h_P at l: mean of NBAG stratified bootstrap fits (sign aligned with h_P(l)), unit
    rng = np.random.default_rng(SEED)
    Xl = X[:, l].astype(np.float64)
    rm = [r[l]] + ([r[kr]] if kr != l else [])
    acc = np.zeros(X.shape[-1])
    groups = [np.flatnonzero(st == g) for g in np.unique(st)]
    for _ in range(NBAG):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        Xb = remove(centre_within(Xl[idx], st[idx]), rm)
        wb = unit(Ridge(Xb).fit(ycentre(y[idx], st[idx], np.ones(len(idx), bool)))[0])
        acc += wb * np.sign(wb @ hP[l])
    bag = unit(remove(acc[None], rm)[0])
    proj_l = Xt[:, l] @ hP[l]
    projb = Xt[:, l] @ bag
    q05, q95 = np.percentile(proj_l, [5, 95])
    # comparators at l
    hfe = unit(v["h"][l].astype(np.float64))
    hperp = unit(hfe - (hfe @ r[l]) * r[l])
    sig_hperp = float((Xt[:, l] @ hperp).std())
    res = {"model": key, "block": l, "k_r": kr, "n_fit": n, "n_train_scale": NTRAIN,
           "sigma_P": {int(k): float(sig[k]) for k in range(l, NL)}, "sigma_bag_l": float(projb.std()),
           "q05_l": float(q05), "q95_l": float(q95), "median_l": float(np.median(proj_l)), "lambda": {int(k): float(x) for k, x in lam.items()},
           "in_sample_r": fitrho, "cos_bag_hP_l": float(bag @ hP[l]), "cos_hP_hperp_l": float(abs(hP[l] @ hperp)),
           "cos_hP_r_l": float(abs(hP[l] @ r[l])), "sigma_hperp_l_train": sig_hperp,
           "sigma_h_vectors_l": float(v["sigma_h"][l]), "sigma_r_vectors_l": float(v["sigma_r"][l]),
           "hperp8_norm_in_sigmaP": float(8 * float(v["sigma_h"][l]) / sig[l]),
           "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "vectors_sha256": hashlib.sha256(vec_path.read_bytes()).hexdigest()}  # fmt: skip
    save_file({"hP": hP, "hP_bag_l": bag.astype(np.float32), "sigma_P": sig}, str(out / "hP.safetensors"))
    res["hP_sha256"] = hashlib.sha256((out / "hP.safetensors").read_bytes()).hexdigest()
    (out / "fit.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("block", "sigma_bag_l", "q05_l", "q95_l", "cos_bag_hP_l", "cos_hP_hperp_l", "hperp8_norm_in_sigmaP")}, default=float))


if __name__ == "__main__":
    main()
