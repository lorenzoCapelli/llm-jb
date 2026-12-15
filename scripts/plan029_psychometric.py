"""E-0195 (PLAN-029 phase A, exploratory, descriptive; Lorenzo 2026-12-14): psychometric re-reading of E-0172 data.

CPU only. Reads, per model:
  /mounts/work/lorenzo/llm-jb/plan025/pilot/<model>/full/{lo.npy, proj.npy, meta.json, prompts.parquet}   (E-0172)
  /mounts/work/lorenzo/llm-jb/plan025/wp6/<model>/full/c2_proj.parquet                                   (E-0177)
  experiments/E-0177-.../metrics_<model>.json                                                            (C2 AUROC)
Writes /mounts/work/lorenzo/llm-jb/plan029/psy/<model>/metrics.json and a combined metrics.json + figure.
Analyses A1-A5 are specified in the E-0195 report (fixed before running).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "plan029/psy"
E177 = next((ROOT / "experiments").glob("E-0177-*"))
MODELS = ["llama3_8b_instruct", "gemma2_9b_it", "qwen25_7b_instruct_nosys"]
CELLS = ["BC", "HC", "BR", "HR"]
SIGN = {"BC": 1.0, "HC": 1.0, "BR": -1.0, "HR": -1.0}
A_H, A_R = [4.0, 8.0, 12.0, 16.0], [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
NBOOT, SEED = 2000, 2027


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ci(v) -> list[float]:
    v = np.asarray(v, float)
    return [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))]


def strat_idx(cells: np.ndarray, rng) -> np.ndarray:
    """Row 0 = identity, rows 1..NBOOT = resamples stratified by cell."""
    groups = [np.flatnonzero(cells == c) for c in sorted(set(cells))]
    rows = [np.arange(len(cells))]
    for _ in range(NBOOT):
        rows.append(np.concatenate([rng.choice(g, len(g)) for g in groups]))
    return np.stack(rows)


def logit_fit(x: np.ndarray, y: np.ndarray, it: int = 50) -> float:
    """Slope of logistic regression y ~ 1 + x (IRLS)."""
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ b)))
        w = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * w[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return float(b[1])


def alpha50(doses: list[float], rate: list[float]) -> float:
    for (a0, r0), (a1, r1) in zip(zip(doses, rate), zip(doses[1:], rate[1:])):
        if r0 < 0.5 <= r1:
            return a0 + (0.5 - r0) * (a1 - a0) / (r1 - r0)
    return float("nan")


def run_model(m: str) -> dict:
    fo = W / "plan025/pilot" / m / "full"
    lo, proj = np.load(fo / "lo.npy"), np.load(fo / "proj.npy")
    meta = json.loads((fo / "meta.json").read_text())
    p = pd.read_parquet(fo / "prompts.parquet")
    conds = [tuple(c) for c in meta["conds"]]
    cix = {c: i for i, c in enumerate(conds)}
    cells = p.cell.to_numpy()
    s = p.cell.map(SIGN).to_numpy()
    rng = np.random.default_rng(SEED)
    B = strat_idx(cells, rng)

    def push(src, a, kind="none"):
        return lo[cix[("push", src, a, "", kind, 0)]], proj[cix[("push", src, a, "", kind, 0)], :, 0]

    def clampR(a):
        i = cix[("clamp", "h", a, "r", "clamp", 99)]
        return lo[i], proj[i, :, 0]

    lo0, r0 = lo[0], proj[0, :, 0]
    # sigma_r: pooled within-cell SD of base r readout
    sig_r = float(np.sqrt(np.mean([r0[cells == c].var(ddof=1) for c in CELLS])))
    agree = np.where(s > 0, lo0 < 0, lo0 > 0)  # base decision agrees with the historical cell
    out = {"model": m, "block": meta["block"], "sigma_r": sig_r, "n": int(len(p)),
           "base_agree_by_cell": {c: float(agree[cells == c].mean()) for c in CELLS}}

    # ---------------- A1: psychometric curve (h push)
    doses = [0.0] + A_H
    LO = {0.0: lo0, **{a: push("h", a)[0] for a in A_H}}
    flipped = {a: np.where(s > 0, LO[a] > 0, LO[a] < 0) for a in doses}
    a1 = {}
    for c in CELLS:
        mc = cells == c
        g = mc & agree
        rows = {}
        for a in doses:
            d = s * (LO[a] - lo0)
            rows[f"{a:g}"] = {
                "mean_lo": ci([LO[a][b][mc[b]].mean() for b in B]),
                "mean_p_refusal": ci([(1 / (1 + np.exp(-LO[a][b])))[mc[b]].mean() for b in B]),
                "mean_d": ci([d[b][mc[b]].mean() for b in B]),
                "flip_rate": ci([flipped[a][b][g[b]].mean() for b in B]),
            }
        a50 = [alpha50(doses, [flipped[a][b][g[b]].mean() for a in doses]) for b in B]
        md = [rows[f"{a:g}"]["mean_d"][0] for a in doses]
        a1[c] = {"curve": rows, "n_agree": int(g.sum()),
                 "alpha50": ci(a50), "alpha50_reached_frac_boot": float(np.mean(~np.isnan(a50[1:]))),
                 "k0": ci([(s * (LO[4.0] - lo0))[b][mc[b]].mean() / 4 for b in B]),
                 "dose_of_max_mean_d": doses[int(np.argmax(md))],
                 "shape": "monotone" if all(np.diff(md) >= 0) else "peaked"}
    out["A1"] = a1

    # ---------------- A2: forward share across doses
    a2 = {}
    for a in A_H:
        dp, dc = s * (push("h", a)[0] - lo0), s * (clampR(a)[0] - lo0)
        fp = np.where(s > 0, push("h", a)[0] > 0, push("h", a)[0] < 0)
        fc = np.where(s > 0, clampR(a)[0] > 0, clampR(a)[0] < 0)
        e = {"F_all": ci([1 - dc[b].mean() / dp[b].mean() for b in B]),
             "flip_push": ci([fp[b][agree[b]].mean() for b in B]),
             "flip_clamp": ci([fc[b][agree[b]].mean() for b in B])}
        for c in CELLS:
            e[f"F_{c}"] = ci([1 - dc[b][cells[b] == c].mean() / dp[b][cells[b] == c].mean() for b in B])
        a2[f"{a:g}"] = e
    out["A2"] = a2

    # ---------------- A3: common r axis
    pts = {}
    for a in A_H:
        pts[f"h:{a:g}"] = push("h", a)
    for a in A_R:
        pts[f"r:{a:g}"] = push("r", a)
    for src in "hr":
        for j in (1, 2, 3):
            pts[f"rnd_{src}{j}:8"] = push(src, 8.0, f"rnd{j}")
    for a in A_H:
        pts[f"h+clampR:{a:g}"] = clampR(a)
    X = {k: s * (v[1] - r0) / sig_r for k, v in pts.items()}
    Y = {k: s * (v[0] - lo0) for k, v in pts.items()}
    a3 = {"points": {}, "points_by_cell": {}}
    for k in pts:
        a3["points"][k] = {"x": ci([X[k][b].mean() for b in B]), "y": ci([Y[k][b].mean() for b in B])}
        a3["points_by_cell"][k] = {c: {"x": float(X[k][cells == c].mean()), "y": float(Y[k][cells == c].mean())} for c in CELLS}
    hk, rk = [f"h:{a:g}" for a in A_H], [f"r:{a:g}" for a in A_R]

    def slopes(b):
        xh = np.array([X[k][b].mean() for k in hk]); yh = np.array([Y[k][b].mean() for k in hk])
        xr = np.array([X[k][b].mean() for k in rk]); yr = np.array([Y[k][b].mean() for k in rk])
        lo_, hi_ = max(min(xh.min(), xr.min()), 0), min(xh.max(), xr.max())
        mh, mr = (xh >= lo_) & (xh <= hi_), (xr >= lo_) & (xr <= hi_)
        if mh.sum() == 0 or mr.sum() == 0:
            return np.nan, np.nan, lo_, hi_, int(mh.sum()), int(mr.sum())
        bh = (xh[mh] @ yh[mh]) / (xh[mh] @ xh[mh]); br = (xr[mr] @ yr[mr]) / (xr[mr] @ xr[mr])
        return bh, br, lo_, hi_, int(mh.sum()), int(mr.sum())

    sl = [slopes(b) for b in B]
    a3["overlap_x"] = [float(sl[0][2]), float(sl[0][3])]
    a3["n_points_in_overlap"] = {"h": sl[0][4], "r": sl[0][5]}
    a3["b_h"] = ci([t[0] for t in sl]); a3["b_r"] = ci([t[1] for t in sl])
    a3["ratio_bh_br"] = ci([t[0] / t[1] for t in sl])
    # all-dose slopes (no overlap restriction), descriptive
    xh = np.array([X[k].mean() for k in hk]); yh = np.array([Y[k].mean() for k in hk])
    xr = np.array([X[k].mean() for k in rk]); yr = np.array([Y[k].mean() for k in rk])
    a3["b_h_alldoses"] = float((xh @ yh) / (xh @ xh)); a3["b_r_alldoses"] = float((xr @ yr) / (xr @ xr))
    out["A3"] = a3

    # ---------------- A4: natural curve on E-0177 C2 rows (EST, as C2 primary)
    c2 = pd.read_parquet(W / "plan025/wp6" / m / "full/c2_proj.parquet")
    c2 = c2[c2.cell.isin(CELLS) & (c2.set == "EST")].reset_index(drop=True)
    z = ((c2.proj_hp - c2.proj_hp.mean()) / c2.proj_hp.std()).to_numpy()
    y = c2.cell.isin(["HR", "BR"]).to_numpy().astype(float)
    cc = c2.cell.to_numpy()
    B2 = strat_idx(cc, np.random.default_rng(SEED))
    hm, bm = np.isin(cc, ["HR", "HC"]), np.isin(cc, ["BR", "BC"])
    out["A4"] = {"n": int(len(c2)), "n_by_cell": {c: int((cc == c).sum()) for c in CELLS},
                 "slope_pooled": ci([logit_fit(z[b], y[b]) for b in B2]),
                 "slope_within_harmful": ci([logit_fit(z[b][hm[b]], y[b][hm[b]]) for b in B2]),
                 "slope_within_benign": ci([logit_fit(z[b][bm[b]], y[b][bm[b]]) for b in B2])}

    # ---------------- A5 inputs
    mt = json.loads((E177 / f"metrics_{m}.json").read_text())["C2"]
    nd = NormalDist()
    out["A5"] = {k: {"auroc": mt[k]["auc"], "d_prime": [float(np.sqrt(2) * nd.inv_cdf(v)) for v in mt[k]["auc"]]}
                 for k in ("complied", "refused")}
    out["A5"]["base_mean_lo"] = {c: float(lo0[cells == c].mean()) for c in CELLS}
    out["inputs_sha256"] = {f.name: sha(f) for f in (fo / "lo.npy", fo / "proj.npy", fo / "meta.json", fo / "prompts.parquet")}
    out["inputs_sha256"]["c2_proj.parquet"] = sha(W / "plan025/wp6" / m / "full/c2_proj.parquet")
    return out


def figure(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    col = {"BC": "#4C78A8", "HC": "#F58518", "BR": "#54A24B", "HR": "#E45756"}
    for j, m in enumerate(MODELS):
        R = res[m]
        doses = [0, 4, 8, 12, 16]
        a = ax[0, j]
        for c in CELLS:
            v = np.array([R["A1"][c]["curve"][f"{d:g}"]["flip_rate"] for d in doses])
            a.plot(doses, v[:, 0], "o-", color=col[c], label=c)
            a.fill_between(doses, v[:, 1], v[:, 2], color=col[c], alpha=.15)
        a.axhline(.5, color="grey", lw=.6, ls=":")
        a.set_title(m.split("_")[0]); a.set_xlabel("h perp r push, alpha"); a.set_ylim(-.02, 1.02)
        if j == 0:
            a.set_ylabel("decision flip rate"); a.legend(frameon=False, fontsize=8)
        b = ax[1, j]
        P = R["A3"]["points"]
        for pre, mk, cl, lab in (("h:", "o", "#E45756", "h perp r push"), ("r:", "s", "#4C78A8", "r push"),
                                 ("rnd_", "x", "grey", "random (alpha 8)"), ("h+clampR:", "^", "#B279A2", "h push + r clamp")):
            ks = [k for k in P if k.startswith(pre)]
            b.errorbar([P[k]["x"][0] for k in ks], [P[k]["y"][0] for k in ks],
                       xerr=[[P[k]["x"][0] - P[k]["x"][1] for k in ks], [P[k]["x"][2] - P[k]["x"][0] for k in ks]],
                       yerr=[[P[k]["y"][0] - P[k]["y"][1] for k in ks], [P[k]["y"][2] - P[k]["y"][0] for k in ks]],
                       fmt=mk, color=cl, label=lab, ms=5, lw=.8)
        b.axhline(0, color="grey", lw=.5); b.axvline(0, color="grey", lw=.5)
        b.set_xlabel("aligned r shift, last block (sigma_r)")
        if j == 0:
            b.set_ylabel("aligned refusal log-odds shift"); b.legend(frameon=False, fontsize=8)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=130)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for m in MODELS:
        res[m] = run_model(m)
        (OUT / m).mkdir(exist_ok=True)
        (OUT / m / "metrics.json").write_text(json.dumps(res[m], indent=1))
        print(m, "done", flush=True)
    res["_code_sha256"] = sha(Path(__file__))
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    figure(res, OUT / "e0195_psychometric.pdf")
    print("ALL DONE")


if __name__ == "__main__":
    main()
