"""E-0214 (CPU): readability of u = unit(h_last perp r_last) and r_last by source, with bootstrap intervals and a
near-duplicate check against the OLS fit rows, three models.

Directions: the saved exploratory OLS vectors /mounts/work/lorenzo/llm-jb/explore_ols_4dirs/U_<model>.npy (the ones pushed
in E-0210..E-0213), last-token position; u_k = unit(h_k - <h_k, r_k> r_k). Evaluation rows and AUROC definitions as
reports/review-notes/ols-four-directions-2026-12-16/ols_layers.py: non-fit pool_b rows (fit = split train and role
est_both/est_one), cells HC/HR/BC/BR, last prompt token. Signed AUROCs: harm within complied (HC vs BC) and within refused
(HR vs BR); refusal within harmful (HR vs HC) and within benign (BR vs BC). Rules: experiments/E-0214-*/report.md.

    LLMJB env with sklearn (refusal-cells): python scripts/e0214_hlast_readability.py [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "e0214"
MODELS = {"llama": ("plan011", 11, "4c1d66a51852"), "gemma": ("plan010/pool", 16, "60878a66713a"),
          "qwen": ("plan021/pool", 16, "2017cb1248c4")}  # fmt: skip
NEAR, NBOOT, MIN_N, CH = 0.80, 1000, 30, 512
CONTRASTS = {"harm_C": ("HC", "BC"), "harm_R": ("HR", "BR"), "ref_H": ("HR", "HC"), "ref_B": ("BR", "BC")}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata

    rk = rankdata(np.r_[pos, neg])
    n1 = len(pos)
    return float((rk[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg)))


def near_dup(fit_text: pd.Series, ev_text: pd.Series) -> np.ndarray:
    """Max char-4gram TF-IDF cosine of each evaluation prompt against the fit prompts (plan025_reserve recipe)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), min_df=2, sublinear_tf=True, dtype=np.float32)
    vec.fit(pd.concat([fit_text, ev_text]))
    A, B = vec.transform(ev_text), vec.transform(fit_text).T.tocsr()
    best = np.zeros(len(ev_text), dtype=np.float32)
    for i in range(0, len(ev_text), 500):
        best[i : i + 500] = (A[i : i + 500] @ B).max(axis=1).toarray().ravel()
    return best


def run(model: str, smoke: bool) -> tuple[list, dict]:
    d, L, usha = MODELS[model]
    uf = W / "explore_ols_4dirs" / f"U_{model}.npy"
    assert sha(uf).startswith(usha)
    pb, pdisc = pd.read_parquet(W / d / "pool_b.parquet"), pd.read_parquet(W / d / "pool_b_disc.parquet")
    A = np.load(W / d / "acts_b.npy", mmap_mode="r")
    pool = pd.concat([pb, pdisc], ignore_index=True)
    fit = ((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy()
    nb = len(pb)
    ev = np.flatnonzero((~fit[:nb]) & pb.cell.isin(list({c for p in CONTRASTS.values() for c in p})).to_numpy())
    if smoke:
        ev = ev[:: max(1, len(ev) // 400)]
    U = np.load(uf).astype(np.float64)
    NL = min(U.shape[0], A.shape[1])
    h, r = U[:NL, 1, 0], U[:NL, 1, 1]
    u = h - (h * r).sum(1, keepdims=True) * r
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    D = np.stack([u, r], 1)  # [NL, 2, d]
    P = np.zeros((len(ev), NL, 2))
    for s in range(0, len(ev), CH):
        X = np.asarray(A[ev[s : s + CH], :NL, 1], dtype=np.float64)  # last prompt token
        P[s : s + CH] = np.einsum("cld,lkd->clk", X, D)
    e = pb.iloc[ev].reset_index(drop=True)
    e["near"] = near_dup(pool.prompt[fit].reset_index(drop=True), e.prompt)
    cell, src = e.cell.to_numpy(), e.source.to_numpy()
    groups = {"pooled": np.ones(len(e), bool), **{s: src == s for s in ("wildjailbreak", "wildguardmix")}}
    groups |= {f"{g}|no_near": m & (e.near.to_numpy() < NEAR) for g, m in list(groups.items())}
    rng = np.random.default_rng(2214)
    ci_blocks = sorted({L, (L + NL - 1) // 2, NL - 1})
    rows = []
    for g, m in groups.items():
        for name, (a, b) in CONTRASTS.items():
            ia, ib = np.flatnonzero(m & (cell == a)), np.flatnonzero(m & (cell == b))
            if min(len(ia), len(ib)) < MIN_N:
                continue
            draws = [(rng.choice(ia, len(ia)), rng.choice(ib, len(ib))) for _ in range(20 if smoke else NBOOT)]
            for k in range(1, NL):
                for di, dn in enumerate(("u", "r")):
                    pt = auc(P[ia, k, di], P[ib, k, di])
                    lo = hi = np.nan
                    if k in ci_blocks:
                        v = [auc(P[x, k, di], P[y, k, di]) for x, y in draws]
                        lo, hi = np.percentile(v, [2.5, 97.5])
                    rows.append({"model": model, "group": g, "contrast": name, "dir": dn, "block": k, "auc": pt, "lo": lo, "hi": hi,
                                 "n_pos": len(ia), "n_neg": len(ib)})  # fmt: skip
    info = {"model": model, "block": L, "NL": NL, "n_eval": len(e), "n_fit": int(fit.sum()), "U_sha256": sha(uf),
            "near_dup_frac": float((e.near >= NEAR).mean()), "near_dup_by_source": e.assign(nd=e.near >= NEAR).groupby("source").nd.mean().round(4).to_dict(),
            "exact_id_overlap": int(e.prompt_id.isin(set(pool.prompt_id[fit])).sum()),
            "n_by_source_cell": {f"{s}|{c}": int(n) for (s, c), n in e.groupby(["source", "cell"]).size().items()}}  # fmt: skip
    return rows, info


def verdicts(df: pd.DataFrame, infos: dict) -> dict:
    out = {}
    for model, (_, L, _) in MODELS.items():
        x = df[(df.model == model) & (df.block == L) & (df.dir == "u")].set_index(["group", "contrast"])
        g1 = all(x.loc[(s, c), "lo"] > .5 for s in ("wildjailbreak", "wildguardmix") for c in ("harm_C", "harm_R") if (s, c) in x.index)
        cov = [(s, c) for s in ("wildjailbreak", "wildguardmix") for c in ("harm_C", "harm_R") if (s, c) not in x.index]
        cross = {f"{s}|{c}": float(x.loc[(s, c), "auc"]) for s in ("wildjailbreak", "wildguardmix") for c in ("ref_H", "ref_B")
                 if (s, c) in x.index}  # fmt: skip
        dmax = max(abs(x.loc[(g, c), "auc"] - x.loc[(f"{g}|no_near", c), "auc"]) for g in ("pooled", "wildjailbreak", "wildguardmix")
                   for c in CONTRASTS if (g, c) in x.index and (f"{g}|no_near", c) in x.index)  # fmt: skip
        out[model] = {"G1_harm_readable_by_source": "PASS" if g1 and not cov else "FAIL" if not g1 else "PASS_INCOMPLETE",
                      "G1_missing_strata": cov, "cross_refusal_auc_u": cross,
                      "cross_outside_.35_.65": [k for k, v in cross.items() if not .35 <= v <= .65],
                      "G2_near_dup_max_abs_change": float(dmax), "G2": "PASS" if dmax < .02 else "FAIL"}  # fmt: skip
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    fo = OUT / ("smoke" if a.smoke else "full")
    fo.mkdir(parents=True, exist_ok=True)
    rows, infos = [], {}
    for m in MODELS:
        r, info = run(m, a.smoke)
        rows += r
        infos[m] = info
        print(json.dumps(info), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(fo / "readability.csv", index=False)
    out = {"info": infos, "verdicts": verdicts(df, infos), "code_sha256": sha(Path(__file__))}
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["verdicts"], indent=1))
