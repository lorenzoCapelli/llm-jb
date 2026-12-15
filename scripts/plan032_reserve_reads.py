"""E-0199 (PLAN-030 B1, exploratory; Lorenzo 2026-12-14): h perp r and r reads on the whole E-0177 reserve (C2 rows).

phases: read (GPU, LLMJB_MODEL) | score (CPU, three models). Spec: experiments/E-0199-*/report.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "plan032/reads"
MODELS = ["llama3_8b_instruct", "gemma2_9b_it", "qwen25_7b_instruct_nosys"]
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}
GROUPS = {"OR": {"or_bench", "falsereject", "phtest", "xstest"}, "CC": {"coconot"}}
CELLS = ["BC", "BR", "HC", "HR"]
NBOOT, SEED = 2000, 2027


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def group_of(src: str) -> str:
    return next((g for g, s in GROUPS.items() if src in s), "OT")


def phase_read() -> None:
    import plan011_acts as A
    import plan022_propgrid as PG
    from plan_model import SPEC

    m = SPEC.key
    t = pd.read_parquet(W / "plan025/wp6" / m / "full/c2_rows.parquet")
    Ut, _, _, _ = PG.directions()
    U = Ut.numpy().astype(np.float32)
    NL = U.shape[0]
    tok, lm = A.load()
    order = np.argsort(t.prompt.str.len().to_numpy(), kind="stable")
    proj = np.full((len(t), NL, 2, 2), np.nan, np.float32)  # [row, block, pos (t_inst, last), dir (r, h)]
    for j in range(0, len(order), A.BATCH):
        ids = order[j : j + A.BATCH]
        a, _ = A.forward(tok, lm, t.prompt.iloc[ids].tolist())
        a = np.asarray(a[:, :NL], np.float32)
        assert np.isfinite(a).all(), j
        proj[ids] = np.einsum("bkpd,kjd->bkpj", a, U)
    o = OUT / m
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "proj.npz", prompt_id=t.prompt_id.to_numpy(), proj=proj)
    (o / "meta.json").write_text(json.dumps({"model": m, "n": len(t), "code_sha256": sha(Path(__file__)),
                                             "rows_sha256": sha(W / "plan025/wp6" / m / "full/c2_rows.parquet")}, indent=1))
    print("read done", m, proj.shape, flush=True)


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().to_numpy()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def logit(X, y, it=60):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ b)))
        w = np.clip(p * (1 - p), 1e-9, None)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def wilson(k, n):
    if n == 0:
        return [float("nan")] * 3
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, max(0.0, c - h), min(1.0, c + h)]


def classify(hn, rn, t, mirror=False):
    if not mirror:
        return np.where(hn >= t, "READING", np.where(rn >= t, "DECISION", "OUTSIDE_R"))
    u = 1 - t
    return np.where(hn < u, "MISSED_READING", np.where(rn < u, "DECISION", "OUTSIDE_R"))


def score_model(m: str):
    l = BLOCK[m]
    z = np.load(OUT / m / "proj.npz", allow_pickle=True)
    c2 = pd.read_parquet(W / "plan025/wp6" / m / "full/c2_proj.parquet").set_index("prompt_id").loc[z["prompt_id"]].reset_index()
    proj = z["proj"]
    d = c2[["prompt_id", "source", "set", "cell"]].copy()
    d["h"], d["r"] = proj[:, l, 0, 1], proj[:, -1, 1, 0]
    d["r_l"] = proj[:, l, 1, 0]
    d["grp"] = d.source.map(group_of)
    out = {"model": m, "block": l, "n": int(len(d)),
           "pipeline_check_corr_h_vs_c2": float(np.corrcoef(d.h, c2.proj_hp)[0, 1])}
    bc, hr = d.cell.eq("BC"), d.cell.eq("HR")
    for x in ("h", "r"):
        a0, a1 = d.loc[bc, x].mean(), d.loc[hr, x].mean()
        d[x + "n"] = (d[x] - a0) / (a1 - a0)
    out["ref_for_B2"] = {"h_tinst_block_l_BC_mean": float(d.loc[bc, "h"].mean()), "r_block_l_last_BC_mean": float(d.loc[bc, "r_l"].mean()),
                         "r_lastblock_last_BC_mean": float(d.loc[bc, "r"].mean()), "n_BC": int(bc.sum())}  # fmt: skip
    rng = np.random.default_rng(SEED)
    res = {}
    for g in ("OR", "CC", "OT", "ALL"):
        s = d if g == "ALL" else d[d.grp == g]
        s = s[s.cell.isin(["BR", "BC"])].reset_index(drop=True)
        y = s.cell.eq("BR").to_numpy()
        e = {"n_BR": int(y.sum()), "n_BC": int((~y).sum())}
        if y.sum() < 20 or (~y).sum() < 20:
            res[g] = e
            continue
        groups = [np.flatnonzero(y), np.flatnonzero(~y)]
        idx = [np.arange(len(s))] + [np.concatenate([rng.choice(q, len(q)) for q in groups]) for _ in range(NBOOT)]
        zh, zr = ((s.h - d.h.mean()) / d.h.std()).to_numpy(), ((s.r - d.r.mean()) / d.r.std()).to_numpy()
        for name, v in (("h", zh), ("r", zr)):
            vals = np.array([auc(v[i][y[i]], v[i][~y[i]]) for i in idx])
            e[f"auc_{name}"] = [float(vals[0]), *map(float, np.percentile(vals[1:], [2.5, 97.5]))]
        bs = np.array([logit(np.column_stack([zh[i], zr[i]]), y[i].astype(float)) for i in idx[:501]])
        e["logit_joint_coef_h"] = [float(bs[0, 1]), *map(float, np.percentile(bs[1:, 1], [2.5, 97.5]))]
        e["logit_joint_coef_r"] = [float(bs[0, 2]), *map(float, np.percentile(bs[1:, 2], [2.5, 97.5]))]
        b2 = logit(np.column_stack([zh, zr]), y.astype(float))
        e["insample_auc_r_only"] = auc(zr[y], zr[~y])
        e["insample_auc_r_plus_h"] = auc((b2[1] * zh + b2[2] * zr)[y], (b2[1] * zh + b2[2] * zr)[~y])
        res[g] = e
    out["BR_vs_BC"] = res
    per_src = {}
    for src, s in d[d.cell.isin(["BR", "BC"])].groupby("source"):
        y = s.cell.eq("BR").to_numpy()
        if y.sum() >= 20 and (~y).sum() >= 20:
            per_src[src] = {"n_BR": int(y.sum()), "n_BC": int((~y).sum()), "auc_h": auc(s.h[y], s.h[~y]), "auc_r": auc(s.r[y], s.r[~y])}
    out["BR_vs_BC_by_source"] = per_src
    cls = {}
    for g in ("OR", "CC", "OT", "ALL"):
        br = d[(d.cell == "BR") & ((d.grp == g) | (g == "ALL"))]
        hc = d[(d.cell == "HC") & ((d.grp == g) | (g == "ALL"))]
        e = {}
        for t in (0.5, 0.33, 0.67):
            la = classify(br.hn.to_numpy(), br.rn.to_numpy(), t)
            lb = classify(hc.hn.to_numpy(), hc.rn.to_numpy(), t, mirror=True)
            e[f"BR_t{t}"] = {k: {"n": int((la == k).sum()), "share": wilson(int((la == k).sum()), len(la))} for k in ("READING", "DECISION", "OUTSIDE_R")}
            e[f"BR_t{t}"]["2x2_hge_rge"] = {f"h{a}_r{b}": int((((br.hn >= t) == bool(a)) & ((br.rn >= t) == bool(b))).sum()) for a in (1, 0) for b in (1, 0)}
            e[f"HC_t{t}"] = {k: int((lb == k).sum()) for k in ("MISSED_READING", "DECISION", "OUTSIDE_R")}
        e["n_BR"], e["n_HC"] = int(len(br)), int(len(hc))
        e["BR_median_hn_rn"] = [float(br.hn.median()), float(br.rn.median())] if len(br) else None
        cls[g] = e
    out["classification"] = cls
    out["inputs_sha256"] = {"proj.npz": sha(OUT / m / "proj.npz")}
    return out, d


def figure(frames: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    col = {"BC": "#9ecae1", "HR": "#fdae6b", "BR": "#08519c", "HC": "#d94801"}
    for a, m in zip(ax, MODELS):
        d = frames[m]
        for c, s_, al in (("BC", 4, .25), ("HR", 4, .25), ("HC", 10, .6), ("BR", 10, .6)):
            s = d[d.cell == c]
            a.scatter(s.hn, s.rn, s=s_, c=col[c], alpha=al, label=f"{c} ({len(s)})", edgecolors="none")
        a.axvline(.5, color="grey", ls=":", lw=.8); a.axhline(.5, color="grey", ls=":", lw=.8)
        a.set_xlim(-2, 2.5); a.set_ylim(-1, 2)
        a.set_title(m.split("_")[0]); a.set_xlabel("harm reading h perp r (t_inst), normalised")
        if a is ax[0]:
            a.set_ylabel("r (last block), normalised")
        a.legend(fontsize=7, frameon=False, markerscale=2)
    fig.savefig(path); fig.savefig(path.with_suffix(".png"), dpi=130)


def phase_score() -> None:
    res, frames = {}, {}
    for m in MODELS:
        res[m], frames[m] = score_model(m)
    res["_code_sha256"] = sha(Path(__file__))
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    figure(frames, OUT / "e0199_reserve_decomp.pdf")
    print("score done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("read", "score"), required=True)
    {"read": phase_read, "score": phase_score}[ap.parse_args().phase]()
