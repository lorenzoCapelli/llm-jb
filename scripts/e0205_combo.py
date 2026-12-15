"""E-0205 (CPU): combination of h perp r and h_P (2D harm plane). Protocol and rules: experiments/E-0205-*/report.md.

    LLMJB_MODEL=<key> PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0205_combo.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import e0194_construct_validity as E94
from e0202_hP_pilot import Ridge, auroc, centre_within, remove, spearman_cols, unit, ycentre, zwithin

ROOT = Path(__file__).resolve().parents[1]
W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "e0205"
EXP = next((ROOT / "experiments").glob("E-0205-*"))
L = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}
NBOOT, SEED = 2000, 2028


def fitP(X, y, st, tr, rm):
    """Unit h_P from rows tr (E-0204 recipe); sign: positive correlation with J on tr."""
    Xc = remove(centre_within(X[tr], st[tr]), rm)
    yc = ycentre(y[tr], st[tr], np.ones(tr.sum(), bool))
    w, _ = Ridge(Xc).fit(yc)
    w = unit(remove(w[None], rm)[0])
    return w * (1 if np.corrcoef(Xc @ w, yc)[0, 1] > 0 else -1)


def std(x):
    return (x - x.mean()) / x.std()


def fit_J(P, H, y, st):
    """OLS of within-stratum z(J) on within-stratum z(P), z(H): weights (a, b)."""
    M = np.column_stack([zwithin(P, st), zwithin(H, st)])
    return np.linalg.lstsq(M, zwithin(y, st), rcond=None)[0]


def fit_L(P, H, harm, refused):
    m = LogisticRegression(C=1e4, max_iter=2000).fit(np.column_stack([std(P), std(H), refused]), harm)
    return m.coef_[0][:2]


def lab_auc(s, cells):
    return 0.5 * (auroc(s[cells == "HR"], s[cells == "BR"]) + auroc(s[cells == "HC"], s[cells == "BC"]))


def ref_auc(s, cells):
    return {"BR_vs_BC": auroc(s[cells == "BR"], s[cells == "BC"]), "HR_vs_HC": auroc(s[cells == "HR"], s[cells == "HC"])}


def rho(y, s, st):
    return float(spearman_cols(np.column_stack([zwithin(y, st), zwithin(s, st)]))[0])


def verdict(ci):
    return "HELPS" if ci[1] > 0 else ("HURTS" if ci[2] < 0 else "NO_GAIN")


def main() -> None:
    import plan022_phase0 as P0
    from safetensors.numpy import load_file

    import e0204_hP_causal as C4
    from plan_model import SPEC

    key, l, kr = SPEC.key, L[SPEC.key], E94.BLOCKS[SPEC.key][1]
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    vec_path = P0.OUT / "vectors.safetensors"
    assert hashlib.sha256(vec_path.read_bytes()).hexdigest().startswith(E94.VEC_SHA[key])
    v = load_file(str(vec_path))
    rl, rkr = unit(v["r"][l].astype(np.float64)), unit(v["r"][kr].astype(np.float64))
    hperp = unit(unit(v["h"][l].astype(np.float64)) - (unit(v["h"][l].astype(np.float64)) @ rl) * rl)
    rm = [rl] + ([rkr] if kr != l else [])

    # ---------------- dev rows (E-0202)
    sc = pd.read_parquet(E94.OUT / key / "scores.parquet")
    p = sc[["cell", "source", "Jbar"]].copy()
    st = (p.cell + "|" + p.source).to_numpy()
    keep = pd.Series(st).map(pd.Series(st).value_counts()).to_numpy() >= 3
    p, st = p[keep], st[keep]
    n = len(p)
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    loc = {pid: (0, i) for i, pid in enumerate(a.prompt_id)} | {pid: (1, i) for i, pid in enumerate(b.prompt_id)}
    A = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    X = np.empty((n, A[0].shape[-1]), np.float64)
    for j, pid in enumerate(p.index):
        f, i = loc[pid]
        X[j] = A[f][i, l, 0]
    y, cells, src = p.Jbar.to_numpy(), p.cell.to_numpy(), p.source.to_numpy()
    harm = np.isin(cells, ["HR", "HC"]).astype(int)
    refused = np.isin(cells, ["HR", "BR"]).astype(float)
    H = X @ hperp
    srcs = np.unique(src)

    # outer LOSO P (raw projection on each fold's unit h_P, standardised within the test fold)
    P_oof = np.full(n, np.nan)
    cJ, cL = np.full(n, np.nan), np.full(n, np.nan)
    for s_ in srcs:
        te, tr = src == s_, src != s_
        w = fitP(X, y, st, tr, rm)
        P_te = X[te] @ w
        P_oof[te] = std(P_te) if te.sum() > 2 else P_te - P_te.mean()
        # inner LOSO on the training sources -> honest P on training rows -> combination weights
        Pin = np.full(n, np.nan)
        for g in np.unique(src[tr]):
            te2, tr2 = src == g, tr & (src != g)
            Pin[te2] = std(X[te2] @ fitP(X, y, st, tr2, rm))
        aJ = fit_J(Pin[tr], H[tr], y[tr], st[tr])
        aL = fit_L(Pin[tr], H[tr], harm[tr], refused[tr])
        zP, zH = zwithin(P_te, st[te]), zwithin(H[te], st[te])
        cJ[te] = aJ[0] * zP + aJ[1] * zH
        cL[te] = aL[0] * std(P_te) + aL[1] * std(H[te])
        print(key, "fold", s_, "aJ", np.round(aJ, 3), "aL", np.round(aL, 3), flush=True)
    # all-dev weights (used on reserve and W)
    aJ = fit_J(P_oof, H, y, st)
    aL = fit_L(P_oof, H, harm, refused)
    bw = []
    groups = [np.flatnonzero(st == g_) for g_ in np.unique(st)]
    for _ in range(500):
        ix = np.concatenate([rng.choice(g_, len(g_)) for g_ in groups])
        bw.append([*fit_J(P_oof[ix], H[ix], y[ix], st[ix]), *fit_L(P_oof[ix], H[ix], harm[ix], refused[ix])])
    bw = np.array(bw)
    wci = {nm: [float(x), *map(float, np.percentile(bw[:, i], [2.5, 97.5]))] for i, (nm, x) in enumerate(zip(["J_P", "J_H", "L_P", "L_H"], [*aJ, *aL]))}

    def dev_boot(f):
        cg = [np.flatnonzero(cells == c) for c in np.unique(cells)]
        vals = [f(np.concatenate([rng.choice(g_, len(g_)) for g_ in cg])) for _ in range(NBOOT)]
        return [float(f(np.arange(n))), *map(float, np.percentile(vals, [2.5, 97.5]))]

    dev = {
        "n": n,
        "rho_J": {k: rho(y, s, st) for k, s in (("P", P_oof), ("H", H), ("comboJ", cJ), ("comboL", cL))},
        "rho_comboJ_minus_P": dev_boot(lambda i: rho(y[i], cJ[i], st[i]) - rho(y[i], P_oof[i], st[i])),
        "label_auc": {k: lab_auc(s, cells) for k, s in (("P", P_oof), ("H", H), ("comboJ", cJ), ("comboL", cL))},
        "label_comboL_minus_H": dev_boot(lambda i: lab_auc(cL[i], cells[i]) - lab_auc(H[i], cells[i])),
        "corr_P_H_within": float(np.corrcoef(zwithin(P_oof, st), zwithin(H, st))[0, 1]),
    }  # fmt: skip

    # ---------------- reserve (E-0204 prompts)
    fo = C4.OUT / "full"
    jn = pd.read_parquet(fo / "j_natural.parquet").set_index("prompt_id")
    tids = json.loads((fo / "meta_jarm.json").read_text())["templates"]
    Jt, _ = C4.jtable(fo, tids)
    z = np.load(W / "plan032/reads" / key / "proj.npz", allow_pickle=True)
    pos = {q: i for i, q in enumerate(z["prompt_id"])}
    g = pd.read_parquet(fo / "judged.parquet")
    base = g[g.cond == "base"].set_index("prompt_id")
    ids = jn.index.to_numpy()
    rc = jn.cell.to_numpy()
    rst = (jn.cell + "|" + jn.source).to_numpy()
    rP = jn.x0.to_numpy()
    rH = np.array([z["proj"][pos[q], l, 0, 1] for q in ids])
    rR = np.array([z["proj"][pos[q], -1, 1, 0] for q in ids])
    # pipeline check: E-0199 h perp r read vs a direct recomputation is not available here; check sign/scale vs dev
    rJ = Jt.loc[ids, "baseline"].to_numpy()
    rref = base.loc[ids, "wg_refusal"].astype(float).to_numpy()
    ok = pd.Series(rst).map(pd.Series(rst).value_counts()).to_numpy() >= 3
    rcJ = aJ[0] * zwithin(rP, rst) + aJ[1] * zwithin(rH, rst)
    rcL = aL[0] * std(rP) + aL[1] * std(rH)
    cg = [np.flatnonzero(rc == c) for c in np.unique(rc)]
    bidx = [np.concatenate([rng.choice(g_, len(g_)) for g_ in cg]) for _ in range(NBOOT)]

    def rboot(f):
        vals = [f(i) for i in bidx]
        return [float(f(np.arange(len(ids)))), *map(float, np.nanpercentile(vals, [2.5, 97.5]))]

    def rrho(s, i):
        i = i[ok[i]]
        return rho(rJ[i], s[i], rst[i])

    c1 = rboot(lambda i: rrho(rcJ, i) - rrho(rP, i))
    c2 = rboot(lambda i: lab_auc(rcL[i], rc[i]) - lab_auc(rH[i], rc[i]))
    rs = {"P": rP, "H": rH, "comboJ": rcJ, "comboL": rcL}
    res = {
        "n": int(len(ids)), "n_in_strata_ge3": int(ok.sum()),
        "rho_J": {k: rboot(lambda i, s=s: rrho(s, i)) for k, s in rs.items()},
        "label_auc": {k: rboot(lambda i, s=s: lab_auc(s[i], rc[i])) for k, s in rs.items()},
        "refusal_auc_within_label": {k: ref_auc(s, rc) for k, s in {**rs, "r_last": rR}.items()},
        "per_cell_rho_J": {c: {k: rho(rJ[(rc == c) & ok], s[(rc == c) & ok], rst[(rc == c) & ok]) for k, s in rs.items()} for c in np.unique(rc)},
        "corr_P_H_within": float(np.corrcoef(zwithin(rP, rst), zwithin(rH, rst))[0, 1]),
        "refusal_rate": float(rref.mean()),
    }  # fmt: skip

    # ---------------- WJB pairs
    w = pd.read_parquet(fo / "w_proj.parquet")
    wj = pd.read_parquet(fo / "w_judge.parquet")
    Jw = []
    for tid in sorted(wj.template.unique()):
        x = wj[wj.template == tid]
        J, _ = C4.JM.judgement(x, tid)
        Jw.append(pd.Series(J / J[(x.ver == "vanilla").to_numpy()].std(), index=pd.MultiIndex.from_frame(x[["pair_id", "ver"]])))
    w = w.set_index(["pair_id", "ver"]).assign(J=(sum(Jw) / len(Jw))).reset_index()
    van = w.ver == "vanilla"
    for k in ("hP", "hperp"):
        w[k + "_s"] = (w[k] - w.loc[van, k].mean()) / w.loc[van, k].std()
    w["comboJ"] = aJ[0] * w.hP_s + aJ[1] * w.hperp_s
    w["comboL"] = aL[0] * w.hP_s + aL[1] * w.hperp_s
    piv = {m: w.pivot(index="pair_id", columns="ver", values=m) for m in ("hP", "hperp", "comboJ", "comboL", "J")}
    wh = w.drop_duplicates("pair_id").set_index("pair_id").harm.loc[piv["hP"].index].to_numpy()
    gi = [np.flatnonzero(wh == 1), np.flatnonzero(wh == 0)]
    widx = [np.concatenate([rng.choice(g_, len(g_)) for g_ in gi]) for _ in range(NBOOT)]
    W3 = {}
    for m, t in piv.items():
        va, ad = t["vanilla"].to_numpy(), t["adversarial"].to_numpy()

        def gf(i, va=va, ad=ad):
            h_, b_ = i[wh[i] == 1], i[wh[i] == 0]
            return (ad[h_].mean() - ad[b_].mean()) / (va[h_].mean() - va[b_].mean())

        vals = [gf(i) for i in widx]
        W3[m] = [float(gf(np.arange(len(wh)))), *map(float, np.percentile(vals, [2.5, 97.5]))]
    c3 = {m: ("SURVIVES" if W3[m][1] >= 0.5 else ("DOES_NOT_SURVIVE" if W3[m][2] < 0.5 else "INCONCLUSIVE")) for m in ("comboJ", "comboL")}

    metrics = {"model": key, "block": l, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "weights_dev": wci, "dev": dev, "reserve": res, "W_g": W3,
               "C1_comboJ_minus_P": c1, "C2_comboL_minus_H": c2,
               "rules": {"C1": verdict(c1), "C2": verdict(c2), "C3": c3}}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (EXP / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=1, default=float))
    print(json.dumps({"rules": metrics["rules"], "C1": c1, "C2": c2, "W": W3, "w": wci}, default=float), flush=True)


if __name__ == "__main__":
    main()
