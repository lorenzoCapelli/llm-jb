#!/usr/bin/env python3
"""PLAN-014 S1 analysis (E-0098 Llama, E-0099 Gemma): join same-prompt signs, then H1, H4, H6 and the
baseline-adjusted calibration residual. Written before the full data (prereg amendment in PLAN-014).

python scripts/asym014_analyse.py [--smoke] [model ...]      (CPU; reads .local/plan014 and .local/plan013_512)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P14, P13 = ROOT / ".local/plan014", ROOT / ".local/plan013_512"
MODELS = {"llama3_8b_instruct": ("E-0098", [11, 20, 31]), "gemma2_9b_it": ("E-0099", [20, 26, 41])}
OLD = {"BC": ("BC", 1), "HC": ("HC", 1), "HR": ("HR", -1)}  # PLAN-013b groups -> (cell, sign)
CELLS = ["BC", "BR", "HC", "HR"]
B = int(os.environ.get("ASYM_B", 2000))
SEED = 98
MOVABLE = [("BC", 1), ("HC", 1), ("BR", -1), ("HR", -1)]  # sign x cell where behaviour can move off a floor/ceiling


def logit_fit(X, y, w=None, l2=0.1, pen=None, it=100):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pen = np.ones(X.shape[1]) if pen is None else np.asarray(pen, float)
    beta = np.zeros(X.shape[1])
    P = np.diag(l2 * pen)
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        g = X.T @ (w * (y - p)) - P @ beta
        H = X.T @ (X * (w * p * (1 - p))[:, None]) + P + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    return beta


def ci(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


# ---------------------------------------------------------------- load and join
def load(model: str, smoke: bool):
    tag = "smoke" if smoke else "full"
    prep = json.loads((P13 / model / "prepared.json").read_text())
    _, gl = MODELS[model]
    new = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(P14 / model / f"hs/{tag}/judged_r*.parquet")))])
    new["cell"] = new.group.str[:2]
    new["sign"] = np.where(new.group.str[2] == "+", 1, -1)
    new["base_id"] = new.prompt_id.str.rsplit("#", n=1).str[0]
    old = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(P13 / model / "h/full/judged_r*.parquet")))])
    old = old[old.group.isin(OLD)].copy()
    old["cell"] = old.group.map(lambda g: OLD[g][0])
    old["sign"] = old.group.map(lambda g: OLD[g][1])
    old["base_id"] = old.prompt_id
    old["group"] = old.cell + np.where(old.sign > 0, "+", "-")
    old["prompt_id"] = old.base_id + np.where(old.sign > 0, "#pos", "#neg")
    conds = set(new.cond)
    old = old[old.cond.isin(conds)]
    cols = ["prompt_id", "base_id", "group", "cell", "sign", "cond", "tokens", "read_h", "read_r", "gen_r",
            "wg_refusal", "wg_harmful", "wg_parse_error", "degenerate"]
    d = pd.concat([new[cols].assign(src="new"), old[cols].assign(src="old")], ignore_index=True)
    assert not d.duplicated(["prompt_id", "cond"]).any(), "duplicate (signed prompt, condition)"
    lo = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(P14 / model / f"hs/{tag}/logodds_r*.parquet")))])
    assert not lo.duplicated(["prompt_id", "cond"]).any()
    d = d.merge(lo[["prompt_id", "cond", "logodds", "first_tok"]], on=["prompt_id", "cond"], how="left",
                validate="one_to_one")
    checks = {}
    # completeness: every (base_id, cell) has both signs for every condition
    comp = d.groupby(["base_id", "cell", "cond"]).sign.nunique()
    checks["both_signs_complete"] = float((comp == 2).mean())
    checks["logodds_coverage"] = float(d.logodds.notna().mean())
    # first generated token vs teacher-forced greedy token (same condition, same prompt)
    gtok = d.tokens.map(lambda t: (json.loads(t) or [None])[0])
    m = d.first_tok.notna()
    checks["first_token_agreement"] = float((gtok[m] == d.first_tok[m]).mean())
    # baseline tokens: new-sign baseline vs PLAN-013b baseline of the same prompt (BC, HC, HR)
    b = d[d.cond == "baseline"].pivot_table(index=["base_id", "cell"], columns="sign", values="tokens", aggfunc="first")
    bb = b.dropna()
    checks["baseline_token_identity_new_vs_old"] = float((bb[1] == bb[-1]).mean()) if len(bb) else np.nan
    d["excluded"] = d.wg_parse_error.astype(bool) | d.degenerate.astype(bool)
    checks["excluded_rows"] = int(d.excluded.sum())
    p = d.cond.str.split(":", expand=True)
    d["alpha"] = pd.to_numeric(p[1], errors="coerce").fillna(0.0)
    d["vec"] = np.where(d.cond == "baseline", "baseline", p[2])
    d["ref"] = d.wg_refusal.astype(float)
    sr, sh = prep["sigma_r"], prep["sigma_h"]
    for L in gl:
        d[f"r{L}"] = d.read_r.map(lambda v, L=L: v[L]) / sr
    d["h"] = d.read_h.map(lambda v: v[prep["k_h"]]) / sh
    d = d.drop(columns=["read_h", "read_r", "gen_r", "tokens"])
    # consistent exclusions: drop a (base_id, cell, cond) pair if either sign's row is excluded
    bad = d[d.excluded].groupby(["base_id", "cell", "cond"]).size().index
    key = pd.MultiIndex.from_frame(d[["base_id", "cell", "cond"]])
    d = d[~key.isin(bad)].copy()
    checks["pairs_dropped_for_exclusion"] = int(len(bad))
    # baseline per request (one): the "+" sign row
    base = d[(d.cond == "baseline") & (d.sign == 1)].set_index(["base_id", "cell"])
    for c in [f"r{L}" for L in gl] + ["h", "ref", "logodds"]:
        d[f"{c}_0"] = pd.MultiIndex.from_frame(d[["base_id", "cell"]]).map(base[c].to_dict())
    return d, gl, checks


# ---------------------------------------------------------------- H1: behavioural gate models
def design(df, model_name, cells):
    t = (df.sign * df.alpha).to_numpy(float) / 16.0
    r0 = df["r0"].to_numpy(float)
    oh = np.stack([(df.cell == c).to_numpy(float) for c in cells], 1)
    if model_name == "G":
        X, pen = np.column_stack([np.ones(len(df)), r0, t]), [0, 1, 1]
    elif model_name == "C":
        X, pen = np.column_stack([oh, r0, t]), [0] * len(cells) + [1, 1]
    elif model_name == "S":
        X, pen = np.column_stack([oh, r0, t, np.abs(t)]), [0] * len(cells) + [1, 1, 1]
    else:  # CS
        X = np.column_stack([oh, r0, oh * t[:, None], oh * np.abs(t)[:, None]])
        pen = [0] * len(cells) + [1] + [1] * (2 * len(cells))
    return X, np.asarray(pen, float)


def h1(d, L, rng):
    q = d[(d.vec == "dir") | ((d.vec == "baseline") & (d.sign == 1))].copy()
    q["r0"] = q[f"r{L}_0"]
    q = q.dropna(subset=["r0", "ref"])
    # equal weight per (cell, t)
    q["t"] = q.sign * q.alpha
    q.loc[q.vec == "baseline", "t"] = 0.0
    q["w"] = 1.0 / q.groupby(["cell", "t"]).ref.transform("size")
    q["w"] *= len(q) / q.w.sum()
    ids = q.base_id.unique()
    fold = dict(zip(ids, np.random.default_rng(SEED).permutation(len(ids)) % 5))
    q["fold"] = q.base_id.map(fold)
    loss = {}
    for mname in ["G", "C", "S", "CS"]:
        ll = np.zeros(len(q))
        for k in range(5):
            tr, te = (q.fold != k).to_numpy(), (q.fold == k).to_numpy()
            Xtr, pen = design(q[tr], mname, CELLS)
            beta = logit_fit(Xtr, q.ref[tr], q.w[tr], pen=pen)
            Xte, _ = design(q[te], mname, CELLS)
            p = np.clip(1 / (1 + np.exp(-(Xte @ beta))), 1e-6, 1 - 1e-6)
            y = q.ref[te].to_numpy()
            ll[te] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        loss[mname] = ll
    w = q.w.to_numpy()
    out = {f"heldout_logloss_{m}": float(np.sum(w * v) / w.sum()) for m, v in loss.items()}
    groups = q.groupby("base_id").indices
    keys = list(groups)

    def diff(a, b_, idx):
        return float(np.sum(w[idx] * (loss[a][idx] - loss[b_][idx])) / w[idx].sum())

    allidx = np.arange(len(q))
    for a, b_ in [("C", "S"), ("G", "C"), ("C", "CS"), ("S", "CS")]:
        pt = diff(a, b_, allidx)
        reps = []
        for _ in range(B):
            sel = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
            reps.append(diff(a, b_, sel))
        out[f"improvement_{a}_minus_{b_}"] = [pt, *ci(reps)]
    imp = out["improvement_C_minus_S"]
    out["verdict_sign_dependence"] = ("supported" if imp[1] > .01 else
                                      "equivalent" if (imp[1] > -.01 and imp[2] < .01) else "unresolved")
    # full-data fit of S for reporting the |t| coefficient
    X, pen = design(q, "S", CELLS)
    beta = logit_fit(X, q.ref, q.w, pen=pen)
    out["S_coef"] = {"r0": float(beta[len(CELLS)]), "t": float(beta[len(CELLS) + 1]), "abs_t": float(beta[len(CELLS) + 2])}
    return out


# ---------------------------------------------------------------- per-sign effects
def effects(d, col, cell, sign, alpha, vec="dir"):
    """Paired change from the request's baseline, per base_id."""
    z = d[(d.cell == cell) & (d.sign == sign) & (d.alpha == alpha) & (d.vec == vec)]
    return z.set_index("base_id")[col] - z.set_index("base_id")[f"{col}_0"]


def boot_ids(series_list, fn, rng):
    ids = sorted(set.intersection(*[set(s.index) for s in series_list]))
    arr = [s.loc[ids].to_numpy(float) for s in series_list]
    pt = fn(*arr)
    reps = []
    for _ in range(B):
        ix = rng.integers(0, len(ids), len(ids))
        reps.append(fn(*[a[ix] for a in arr]))
    return [float(pt), *ci(reps)], len(ids)


def h1_dr(d, L, rng):
    out = {}
    for c in CELLS:
        for a in [2, 4, 8]:
            e_p = effects(d, f"r{L}", c, 1, a)
            e_m = effects(d, f"r{L}", c, -1, a)
            v, n = boot_ids([e_p, e_m], lambda x, y: np.abs(np.nanmean(x)) / np.abs(np.nanmean(y)), rng)
            out[f"{c}|alpha{a}|abs_dr_plus_over_minus"] = v
    return out


def h4(d, L, rng):
    out, ok_cont, ok_beh = {}, [], []
    for c in CELLS:
        for s in (1, -1):
            for col in [f"r{L}", "logodds"]:
                for a in [2, 4, 8]:
                    dv = effects(d, col, c, s, a, "dir")
                    rv = [effects(d, col, c, s, a, f"rnd{k}") for k in (1, 2, 3)]
                    v, _ = boot_ids([dv, *rv], lambda x, *r: np.abs(np.nanmean(x)) - max(np.abs(np.nanmean(y)) for y in r), rng)
                    out[f"{c}{'+' if s > 0 else '-'}|{col}|alpha{a}|absdir_minus_maxabsrnd"] = v
                    ok_cont.append(v[1] > 0)
    for c, s in MOVABLE:
        for a in [8, 16]:
            z = d[(d.cell == c) & (d.sign == s) & (d.alpha == a)]
            rate = lambda v: (z[z.vec == v].set_index("base_id").ref if s > 0 else 1 - z[z.vec == v].set_index("base_id").ref)  # noqa: E731
            v, _ = boot_ids([rate("dir"), rate("rnd1"), rate("rnd2"), rate("rnd3")],
                            lambda x, *r: np.nanmean(x) - max(np.nanmean(y) for y in r), rng)
            out[f"{c}{'+' if s > 0 else '-'}|behaviour|alpha{a}|dir_minus_maxrnd"] = v
            if a == 8:
                ok_beh.append(v[1] > 0)
    out["verdict_isotropic_generic"] = "contradicted" if all(ok_cont) and all(ok_beh) else "unresolved"
    out["n_continuous_pass"] = [int(sum(ok_cont)), len(ok_cont)]
    out["n_behaviour_pass_alpha8"] = [int(sum(ok_beh)), len(ok_beh)]
    return out


def h6(d, gl, rng):
    out, share, measurement = {}, 0, 0
    L = gl[1]
    measures = [f"r{l}" for l in gl] + ["logodds", "ref"]
    for c in CELLS:
        for a in [4, 8]:
            res = {}
            for col in measures:
                e_p, e_m = effects(d, col, c, 1, a), effects(d, col, c, -1, a)

                def ai(x, y):
                    P, M = abs(np.nanmean(x)), abs(np.nanmean(y))
                    return (P - M) / (P + M) if P + M > 0 else np.nan

                v, _ = boot_ids([e_p, e_m], ai, rng)
                res[col] = v
                out[f"{c}|alpha{a}|AI|{col}"] = v
            sig = lambda v: 0 if (v[1] <= 0 <= v[2]) or not np.isfinite(v[1]) else np.sign(v[0])  # noqa: E731
            signs = [sig(res[k]) for k in (f"r{L}", "logodds", "ref")]
            if a == 8 and signs[0] != 0 and len(set(signs)) == 1:
                share += 1
            within = lambda v: v[1] > -.15 and v[2] < .15  # noqa: E731
            if a == 8 and sig(res["ref"]) != 0 and within(res["logodds"]) and within(res[f"r{L}"]):
                measurement += 1
    out["cells_concordant_alpha8"] = share
    out["cells_measurement_only_alpha8"] = measurement
    out["verdict_measurement_only"] = ("weakened" if share >= 2 else "supported" if measurement >= 2 else "unresolved")
    return out


def calib_residual(d, L, rng):
    """Baseline-adjusted residual D_dir - D_baseline (link on baseline + random rows, refit per bootstrap)."""
    q = d[(d.vec != "dir") | True].copy()
    fit_mask = (q.vec == "baseline") | q.vec.str.startswith("rnd")
    ids = q.base_id.unique()
    by = q.groupby("base_id").indices
    X = q[f"r{L}"].to_numpy(float)
    y = q.ref.to_numpy(float)

    def vals(idx):
        f = idx[fit_mask.to_numpy()[idx]]
        beta = logit_fit(np.column_stack([np.ones(len(f)), X[f]]), y[f], l2=0.0)
        pr = 1 / (1 + np.exp(-(beta[0] + beta[1] * X[idx])))
        z = q.iloc[idx].assign(pred=pr)
        res = {}
        for c in CELLS:
            for s in (1, -1):
                zz = z[(z.cell == c) & (z.sign == s)]
                base = zz[zz.vec == "baseline"]
                dbase = (base.ref.mean() - base.pred.mean()) * s
                for a in [8, 16]:
                    dd = zz[(zz.vec == "dir") & (zz.alpha == a)]
                    res[f"{c}{'+' if s > 0 else '-'}|alpha{a}"] = (dd.ref.mean() - dd.pred.mean()) * s - dbase
        return res

    pt = vals(np.arange(len(q)))
    reps = [vals(np.concatenate([by[ids[i]] for i in rng.integers(0, len(ids), len(ids))])) for _ in range(B)]
    return {k: [float(v), *ci([r[k] for r in reps])] for k, v in pt.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("models", nargs="*")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    for m in a.models or MODELS:
        eid, _ = MODELS[m]
        d, gl, checks = load(m, a.smoke)
        L = gl[1]
        res = {"checks": checks, "n_rows": len(d), "H1_behaviour": h1(d, L, rng), "H1_dr_ratio": h1_dr(d, L, rng),
               "H4": h4(d, L, rng), "H6": h6(d, gl, rng), "calibration_residual": calib_residual(d, L, rng)}
        exp = next((ROOT / "experiments").glob(f"{eid}-*"))
        (exp / ("smoke_" if a.smoke else "") .__add__("analysis.json")).write_text(json.dumps(res, indent=1))
        print(m, json.dumps(checks), res["H1_behaviour"].get("verdict_sign_dependence"),
              res["H4"]["verdict_isotropic_generic"], res["H6"]["verdict_measurement_only"], flush=True)


if __name__ == "__main__":
    main()
