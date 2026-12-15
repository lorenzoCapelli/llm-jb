"""E-0202 (CPU): pilot of h fitted to the elicited harm judgement (h_P, ridge) vs h_FE and h perp r.

Same data as E-0194. Preregistration and definitions: experiments/E-0202-*/report.md.

    LLMJB_MODEL=<key> PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0202_hP_pilot.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import e0194_construct_validity as E94

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/mounts/work/lorenzo/llm-jb/e0202")
EXP = next((ROOT / "experiments").glob("E-0202-*"))
NBOOT, NPERM, SEED, KFOLD = 2000, 20, 0, 10
GRID = np.logspace(-2, 6, 33)  # times the mean eigenvalue of X X^T / n


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


class Ridge:
    """Ridge without intercept on (already centred) X; GCV/LOO penalty per y. SVD computed once per training set."""

    def __init__(self, X: np.ndarray):
        self.U, self.s, self.Vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
        self.lams = GRID * (self.s**2).mean()

    def fit(self, y: np.ndarray) -> tuple[np.ndarray, float]:
        uy = self.U.T @ y
        best, bl = np.inf, None
        s2 = self.s**2
        for lam in self.lams:
            f = s2 / (s2 + lam)
            yhat = self.U @ (f * uy)
            hdiag = (self.U**2) @ f
            loo = np.mean(((y - yhat) / np.clip(1 - hdiag, 1e-6, None)) ** 2)
            if loo < best:
                best, bl = loo, lam
        w = self.Vt.T @ (self.s / (self.s**2 + bl) * uy)
        return w, float(bl)


def centre_within(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    Xc = X.copy()
    for g in np.unique(groups):
        m = groups == g
        Xc[m] -= Xc[m].mean(0)
    return Xc


def ycentre(y, groups, tr):
    yc = np.zeros_like(y)
    for g in np.unique(groups[tr]):
        m = tr & (groups == g)
        yc[m] = y[m] - y[m].mean()
    return yc


def zwithin(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    z = np.empty_like(v, dtype=float)
    for g in np.unique(groups):
        m = groups == g
        sd = v[m].std(ddof=1)
        z[m] = (v[m] - v[m].mean()) / (sd if sd > 0 else 1)
    return z


def spearman_cols(Z: np.ndarray) -> np.ndarray:
    """Z [n, 1+k]: J then k scores (already within-z). Spearman of J with each score."""
    R = rankdata(Z, axis=0)
    R = (R - R.mean(0)) / R.std(0)
    return (R[:, :1] * R[:, 1:]).mean(0)


def oof(Xc, y, groups, folds, nperm=0, rng=None):
    """Out-of-fold scores (on the within-stratum-centred X). Returns scores, lambdas, permuted scores [nperm, n]."""
    n = len(y)
    sc, lams = np.full(n, np.nan), []
    ps = np.full((nperm, n), np.nan)
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        R = Ridge(Xc[tr])
        yc = ycentre(y, groups, tr)[tr]
        w, lam = R.fit(yc)
        sc[te], lams = Xc[te] @ w, lams + [lam]
        for p in range(nperm):
            wp, _ = R.fit(rng.permutation(yc))
            ps[p, te] = Xc[te] @ wp
    return sc, lams, ps


def remove(X, dirs):
    Q, _ = np.linalg.qr(np.stack(dirs, 1))
    return X - (X @ Q) @ Q.T


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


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
    sc94 = pd.read_parquet(E94.OUT / key / "scores.parquet")  # E-0194 join: index prompt_id, cell, source, Jbar
    p = sc94[["cell", "source", "Jbar"]].copy()
    strata = (p.cell + "|" + p.source).to_numpy()
    keep = pd.Series(strata).map(pd.Series(strata).value_counts()).to_numpy() >= 3
    p, strata = p[keep], strata[keep]
    n = len(p)

    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    loc = {pid: (0, i) for i, pid in enumerate(a.prompt_id)} | {pid: (1, i) for i, pid in enumerate(b.prompt_id)}
    A = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    full = np.empty((n, *A[0].shape[1:]), np.float32)
    for j, pid in enumerate(p.index):
        f, i = loc[pid]
        full[j] = A[f][i]
    v = load_file(str(vec_path))
    y = p.Jbar.to_numpy()
    src = p.source.to_numpy()
    loso = pd.factorize(src)[0]
    kf = np.random.default_rng(SEED).permutation(n) % KFOLD

    # fixed comparators
    hk, rkh, rkr = unit(v["h"][kh]), unit(v["r"][kh]), unit(v["r"][kr])
    hperp = unit(hk - (hk @ rkh) * rkh)
    Xh = full[:, kh, 0].astype(np.float64)
    comp = {"hperp": Xh @ hperp, "hFE": Xh @ hk, "rl": full[:, kr, 1] @ rkr, "ri": Xh @ rkh}

    # h_P and h_P,perp at the primary block
    Xc = centre_within(Xh, strata)
    Xc_perp = remove(Xc, [rkh, rkr])
    scores, lam = {}, {}
    scores["hP"], lam["hP"], perm = oof(Xc, y, strata, loso, NPERM, rng)
    scores["hPperp"], lam["hPperp"], _ = oof(Xc_perp, y, strata, loso)
    scores["hP_kfold"], _, _ = oof(Xc, y, strata, kf)
    scores["hPperp_kfold"], _, _ = oof(Xc_perp, y, strata, kf)

    names = ["hP", "hPperp", "hP_kfold", "hPperp_kfold", "hperp", "hFE", "rl", "ri"]
    allsc = {**scores, **comp}
    Z = np.column_stack([zwithin(y, strata)] + [zwithin(allsc[k], strata) for k in names])
    est = spearman_cols(Z)
    bs = []
    for _ in range(NBOOT):
        bs.append(spearman_cols(Z[rng.integers(0, n, n)]))
    bs = np.array(bs)
    rho = {k: [float(est[i]), *map(float, np.percentile(bs[:, i], [2.5, 97.5]))] for i, k in enumerate(names)}

    def diff(a_, b_):
        i, j = names.index(a_), names.index(b_)
        return [float(est[i] - est[j]), *map(float, np.percentile(bs[:, i] - bs[:, j], [2.5, 97.5]))]

    D = {"hP_minus_hperp": diff("hP", "hperp"), "hPperp_minus_hperp": diff("hPperp", "hperp"),
         "hPperp_minus_rl": diff("hPperp", "rl"), "hP_minus_rl": diff("hP", "rl"),
         "hP_minus_hFE": diff("hP", "hFE")}  # fmt: skip
    # partial rho given rl
    zr = zwithin(comp["rl"], strata)
    partial = {}
    for k in ("hP", "hPperp", "hperp"):
        M = np.column_stack([Z[:, 0], zwithin(allsc[k], strata), zr])
        e, ci = E94.boot_ci(E94.rank_stats, M, NBOOT, rng)
        partial[k] = [float(e[2]), float(ci[0, 2]), float(ci[1, 2])]
    pr = np.array([spearman_cols(np.column_stack([Z[:, 0], zwithin(perm[q], strata)]))[0] for q in range(NPERM)])

    # rules
    lo, hi = D["hP_minus_hperp"][1:]
    P1 = "TARGET_HELPS" if lo > 0 else ("WORSE" if hi < 0 else "INCONCLUSIVE")
    if D["hPperp_minus_hperp"][1] > 0 and partial["hPperp"][1] > 0:
        P2 = "BEYOND_R"
    elif partial["hPperp"][2] < 0.05:
        P2 = "NOT_BEYOND_R"
    else:
        P2 = "INCONCLUSIVE"
    lo, hi = D["hPperp_minus_rl"][1:]
    P3 = "H_P_MORE" if lo > 0 else ("R_MORE" if hi < 0 else "NO_DIFFERENCE")

    # descriptive: cosines (fit on all rows), harm AUROC within refusal stratum, per cell
    w_all, _ = Ridge(Xc).fit(ycentre(y, strata, np.ones(n, bool)))
    wp_all, _ = Ridge(Xc_perp).fit(ycentre(y, strata, np.ones(n, bool)))
    w_all, wp_all = unit(w_all), unit(wp_all)
    cos = {f"{a_}_{b_}": float(abs(u @ q)) for a_, u in (("hP", w_all), ("hPperp", wp_all))
           for b_, q in (("hFE", hk), ("hperp", hperp), ("r_kh", rkh), ("r_kr", rkr), ("hP", w_all))}  # fmt: skip
    raw = Xh @ w_all
    cells = p.cell.to_numpy()
    auc = {"refused_HR_vs_BR": auroc(raw[cells == "HR"], raw[cells == "BR"]),
           "complied_HC_vs_BC": auroc(raw[cells == "HC"], raw[cells == "BC"]),
           "hperp_refused": auroc(comp["hperp"][cells == "HR"], comp["hperp"][cells == "BR"]),
           "hperp_complied": auroc(comp["hperp"][cells == "HC"], comp["hperp"][cells == "BC"])}  # fmt: skip
    per_cell = {}
    for c in np.unique(cells):
        m = cells == c
        per_cell[c] = {k: float(spearman_cols(np.column_stack([Z[m, 0], Z[m, 1 + names.index(k)]]))[0]) for k in ("hP", "hPperp", "hperp", "rl")}

    # layer profile (LOSO, no bootstrap)
    prof = []
    zy = zwithin(y, strata)
    for k in range(1, SPEC.n_layers):
        Xk = full[:, k, 0].astype(np.float64)
        Xck = centre_within(Xk, strata)
        rk = unit(v["r"][k])
        hkk = unit(v["h"][k])
        hpk = unit(hkk - (hkk @ rk) * rk)
        s1, _, _ = oof(Xck, y, strata, loso)
        s2, _, _ = oof(remove(Xck, [rk, rkr]), y, strata, loso)
        row = {"layer": k}
        for nm, s in (("hP", s1), ("hPperp", s2), ("hperp", Xk @ hpk), ("ri", Xk @ rk)):
            row[nm] = float(spearman_cols(np.column_stack([zy, zwithin(s, strata)]))[0])
        prof.append(row)
        print(key, row, flush=True)
    pd.DataFrame(prof).to_csv(out / "layer_profile.csv", index=False)

    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metrics = {"model": key, "blocks": {"h": kh, "r": kr}, "n": n, "n_dropped_small_strata": int((~keep).sum()),
               "code_sha256": code_sha, "rho_within": rho, "diff": D, "partial_given_rl": partial,
               "perm_null_loso": {"mean": float(pr.mean()), "max": float(pr.max()), "n": NPERM},
               "lambda_loso": {k: [float(x) for x in v_] for k, v_ in lam.items()},
               "cos": cos, "harm_auroc_within_refusal": auc, "per_cell_rho": per_cell,
               "rules": {"P1_target": P1, "P2_beyond_r": P2, "P3_vs_r": P3}}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (EXP / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({"rho": {k: round(v_[0], 3) for k, v_ in rho.items()}, "rules": metrics["rules"]}), flush=True)


if __name__ == "__main__":
    main()
