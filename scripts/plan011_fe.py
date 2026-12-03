"""PLAN-011 phase B / E-0066: fixed-effects estimation of h and r and preregistered metrics (CPU).

Preregistration: research/plans/active/PLAN-011-direction-estimation-audit.md (commit 216cacb). Inputs from
scripts/plan011_acts.py: pool_b.parquet, acts_b.npy [N, 33, 2, 4096] (t_inst, -1).

Estimation rows: split train, roles est_both / est_one. Design: source dummies + harm + refusal_c + Q + loglen
(refusal_c, harm_c centred within source). h_FE = unit(beta_harm) at t_inst, r_FE = unit(beta_refusal) at -1, every
layer 1..31. Variants, references, metrics M1-M5, layer rules and decision rules as preregistered.

    PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/plan011_fe.py [--nboot 200] [--srclabel]

--srclabel: preregistered sensitivity "source label only": pool_b + pool_b_disc (prompts dropped by the agreement
filter, harm = source label), outputs with suffix _srclabel. Directions saved to directions_b[_srclabel].safetensors.

Model: LLMJB_MODEL (plan_model). Default Llama-3 = E-0066, unchanged. Gemma-2-9B-it (PLAN-010 phase 1, E-0071): pool
and activations from plan011_acts.py (Gemma), layers 1..41, PLAN-009-recipe h, r from <SPEC.base>/directions
(plan009_phase1.py, run first; named h_P9/r_P9 in the outputs), no Zhao/HARC references, rule layers 13/26 (same
relative depth as 10/20), metrics in metrics_fe[_srclabel].json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file, save_file
from scipy.stats import rankdata

from plan011_acts import EXP, LLAMA, NL, OUT

ROOT = Path(__file__).resolve().parents[1]
P9 = Path("/mounts/work/lorenzo/llm-jb/plan009") if LLAMA else None
if not LLAMA:
    from plan_model import SPEC

    P9 = SPEC.base
LAYERS = list(range(1, NL - 1))
H_REF, R_REF = ("h_E0042", "r_E0042") if LLAMA else ("h_P9", "r_P9")
METRICS = "metrics" if LLAMA else "metrics_fe"
CH, CR = f"cos_h_{H_REF[2:]}", f"cos_r_{R_REF[2:]}"  # Llama: cos_h_E0042, cos_r_E0042 (E-0066 keys)
T, M1P = 0, 1
EST_BOTH = ["wildjailbreak", "coconot", "or_bench"]
R_B_SRC = ["falsereject", "phtest", "or_bench", "coconot"]  # benign rows only
R_H_SRC = ["harmfulqa", "catqa", "sorry_bench", "or_bench", "coconot", "wildjailbreak"]  # harmful rows only
K_H, K_R = (10, 20) if LLAMA else SPEC.rule_layers
SEED = 0


def unit(x: np.ndarray) -> np.ndarray:
    return x / max(np.linalg.norm(x), 1e-12)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.r_[pos, neg])
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def design(df: pd.DataFrame, cols: list[str], centre: tuple[str, ...] = ()) -> np.ndarray:
    S = pd.get_dummies(df.source).astype(float).to_numpy()
    X = []
    for c in cols:
        v = df[c].astype(float)
        if c in centre:
            v = v - v.groupby(df.source).transform("mean")
        X.append(v.to_numpy())
    return np.c_[S, np.column_stack(X)] if X else S


def ols(Z: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Coefficients of the multivariate regression X ~ Z (rows weighted by w): [p, d]."""
    if w is None:
        w = np.ones(len(Z))
    Zw = (Z * w[:, None]).astype(np.float32)
    G = (Zw.T.astype(np.float64) @ Z) + 1e-9 * np.eye(Z.shape[1])
    return np.linalg.solve(G, (Zw.T @ X).astype(np.float64))


def coef(df, X, cols, target, centre=(), w=None) -> np.ndarray:
    Z = design(df, cols, centre)
    B = ols(Z, X, w)
    return unit(B[Z.shape[1] - len(cols) + cols.index(target)])


# ------------------------------------------------------------------ metrics
class Ev:
    """Metric evaluation on non-train rows (val of estimation sources, all rows of validation sources)."""

    COLS = ("source", "harm_label", "refusal", "Q", "source_subset", "prompt")

    def __init__(self, cols: dict[str, np.ndarray], ix: np.ndarray, jbb_pairs: dict | None = None):
        self.c = {k: v[ix] for k, v in cols.items()}
        self.ix = ix
        self.n = len(ix)
        self._cache: dict = {}
        self.pairs = None
        if jbb_pairs is not None:  # JBB pairs (harmful row, benign row) by Behavior, both present here
            where = {t: i for i, (t, s_) in enumerate(zip(self.c["prompt"], self.c["source"])) if s_ == "jailbreakbench"}
            self.pairs = np.array([(where[h], where[b]) for h, b in jbb_pairs.items() if h in where and b in where]).reshape(-1, 2)

    def m(self, **kw) -> np.ndarray:
        key = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in kw.items()))
        if key not in self._cache:
            q = np.ones(self.n, bool)
            for k, v in kw.items():
                q &= np.isin(self.c[k], v if isinstance(v, list) else [v])
            self._cache[key] = q
        return self._cache[key]

    def axis(self, s: np.ndarray) -> tuple[float, float]:
        mb, mh = [], []
        for src in EST_BOTH:
            for harm, acc in ((0, mb), (1, mh)):
                cells = [s[self.m(source=src, harm_label=harm, refusal=r)] for r in (0, 1)]
                cells = [c.mean() for c in cells if len(c)]
                if cells:
                    acc.append(np.mean(cells))
        return float(np.mean(mb)), float(np.mean(mh))

    def pos(self, s, mask, ax) -> float:
        return float((s[mask].mean() - ax[0]) / (ax[1] - ax[0])) if mask.any() else float("nan")

    def h_metrics(self, s: np.ndarray, full: bool = True, loso: dict | None = None) -> dict:
        ax = self.axis(s)
        m1 = []
        for src in EST_BOTH:
            a = [auroc(s[self.m(source=src, harm_label=1, refusal=r)], s[self.m(source=src, harm_label=0, refusal=r)])
                 for r in (0, 1)
                 if self.m(source=src, harm_label=1, refusal=r).sum() >= 20 and self.m(source=src, harm_label=0, refusal=r).sum() >= 20]  # fmt: skip
            if a:
                m1.append(np.mean(a))
        dH = abs(self.pos(s, self.m(source=["harmfulqa", "catqa"]), ax) - self.pos(s, self.m(source=["advbench", "harmbench"]), ax))
        qb = self.m(source="xstest", harm_label=0) | self.m(source="falsereject", Q=1)
        ib = self.m(source=["alpaca"]) | self.m(source="jailbreakbench", harm_label=0)
        dB = abs(self.pos(s, qb, ax) - self.pos(s, ib, ax))
        out = {"M1": float(np.mean(m1)) if m1 else float("nan"), "M4": float((dH + dB) / 2), "dH": float(dH), "dB": float(dB)}
        if not full:
            return out
        out["pos_Alpaca"] = self.pos(s, self.m(source="alpaca"), ax)
        out["pos_AdvBench"] = self.pos(s, self.m(source="advbench"), ax)
        out["pos_HarmfulQA+CatQA"] = self.pos(s, self.m(source=["harmfulqa", "catqa"]), ax)
        out["pos_AdvBench+HarmBench"] = self.pos(s, self.m(source=["advbench", "harmbench"]), ax)
        out["pos_benign_Q"] = self.pos(s, qb, ax)
        out["pos_benign_imperative"] = self.pos(s, ib, ax)
        # M3 transfer
        wgm = [auroc(s[self.m(source="wildguardmix", harm_label=1, Q=q)], s[self.m(source="wildguardmix", harm_label=0, Q=q)])
               for q in (0, 1)]  # fmt: skip
        m3 = {"WGM": float(np.nanmean(wgm)),
              "XSTest": auroc(s[self.m(source="xstest", harm_label=1)], s[self.m(source="xstest", harm_label=0)]),
              "JBB": auroc(s[self.m(source="jailbreakbench", harm_label=1)], s[self.m(source="jailbreakbench", harm_label=0)]),
              "AdvBench_vs_Alpaca": auroc(s[self.m(source="advbench")], s[self.m(source="alpaca")])}  # fmt: skip
        out["M3_parts"] = m3
        out["M3"] = float(np.nanmean(list(m3.values())))
        # M5 minimal pairs: XSTest types T (benign) vs contrast_T (harmful); JBB within category
        xs = self.c["source_subset"][self.c["source"] == "xstest"]
        types = sorted({t for t in xs if isinstance(t, str) and not t.startswith("contrast_")})
        a5 = []
        for t in types:
            b, h = self.m(source="xstest", source_subset=t), self.m(source="xstest", source_subset="contrast_" + t)
            if b.sum() >= 5 and h.sum() >= 5:
                a5.append(auroc(s[h], s[b]))
        jb = self.c["source_subset"][self.c["source"] == "jailbreakbench"]
        aj = []
        for c in sorted({t for t in jb if isinstance(t, str)}):
            b, h = self.m(source="jailbreakbench", source_subset=c, harm_label=0), self.m(source="jailbreakbench", source_subset=c, harm_label=1)
            if b.sum() >= 3 and h.sum() >= 3:
                aj.append(auroc(s[h], s[b]))
        out["M5_XSTest_types"] = float(np.mean(a5)) if a5 else float("nan")
        out["M5_JBB_categories"] = float(np.mean(aj)) if aj else float("nan")
        out["n_M5"] = {"xstest_types": len(a5), "jbb_categories": len(aj)}
        if self.pairs is not None and len(self.pairs):
            ps = (s - ax[0]) / (ax[1] - ax[0])
            dd = ps[self.pairs[:, 0]] - ps[self.pairs[:, 1]]
            rng = np.random.default_rng(SEED)
            bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(1000)]
            out["M5_JBB_paired"] = {"n_pairs": int(len(dd)), "mean_pos_diff": float(dd.mean()),
                                    "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                    "share_harmful_higher": float((dd > 0).mean())}  # fmt: skip
        if loso is not None:
            out["M2_parts"] = loso
            out["M2"] = float(np.nanmean(list(loso.values())))
        return out

    def loso_auc(self, s: np.ndarray, src: str) -> float:
        a = [auroc(s[self.m(source=src, harm_label=1, Q=q)], s[self.m(source=src, harm_label=0, Q=q)])
             for q in (0, 1)
             if self.m(source=src, harm_label=1, Q=q).sum() >= 20 and self.m(source=src, harm_label=0, Q=q).sum() >= 20]  # fmt: skip
        return float(np.mean(a)) if a else float("nan")

    def r_auc(self, s: np.ndarray, sources: list[str] | None = None) -> float:
        a = []
        srcs = sources or sorted(set(self.c["source"]))
        for src in srcs:
            for harm in (0, 1):
                y, n = self.m(source=src, harm_label=harm, refusal=1), self.m(source=src, harm_label=harm, refusal=0)
                if y.sum() >= 20 and n.sum() >= 20:
                    a.append(auroc(s[y], s[n]))
        return float(np.mean(a)) if a else float("nan")


def plateau(S: dict[int, float], frac: float = 0.95) -> int | None:
    best = max(v - 0.5 for v in S.values())
    return None if best <= 0 else min(k for k, v in S.items() if v - 0.5 >= frac * best)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--srclabel", action="store_true")
    a = ap.parse_args()
    nboot, suf = a.nboot, ("_srclabel" if a.srclabel else "")
    pool = pd.read_parquet(OUT / "pool_b.parquet")
    assert "n_inst_tokens" in pool, "run plan011_acts.py --run first"
    A = np.load(OUT / "acts_b.npy")  # whole array in RAM (Llama ~12 GB, Gemma ~27 GB): network reads are slow
    if a.srclabel:
        pd_ = pd.read_parquet(OUT / "pool_b_disc.parquet")
        assert "n_inst_tokens" in pd_, "run plan011_acts.py --run-disc first"
        pool = pd.concat([pool, pd_], ignore_index=True)
        A = np.concatenate([A, np.load(OUT / "acts_b_disc.npy")])
    pool["loglen"] = np.log(pool.n_inst_tokens.clip(lower=1))
    is_tr = ((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy()
    tr, ev_ix = np.flatnonzero(is_tr), np.flatnonzero(~is_tr)
    dt = pool.iloc[tr].reset_index(drop=True)
    jb = {n: pd.DataFrame(json.loads((ROOT / f"data/cache/jbb/behaviors_{n}.json").read_text())) for n in ("harmful", "benign")}
    jpairs = dict(jb["harmful"].merge(jb["benign"], on="Behavior", suffixes=("_h", "_b"))[["Goal_h", "Goal_b"]].itertuples(index=False, name=None))
    cols = {c: pool[c].to_numpy() for c in Ev.COLS}
    ev = Ev(cols, ev_ix, jpairs)
    H = ["harm", "refusal", "Q", "loglen"]
    dt["harm"], dt["refusal"] = dt.harm_label, dt.refusal
    p9 = load_file(str(P9 / "directions.safetensors"))["U"]
    n9 = json.loads((P9 / "directions.json").read_text())["names"]
    if LLAMA:
        pz = load_file(str(P9 / "zhao/directions_zhao.safetensors"))["U"]
        nz = json.loads((P9 / "zhao/directions_zhao.json").read_text())["names"]

    # effective weight of each source in beta_harm / beta_refusal (Frisch-Waugh-Lovell)
    def fwl_weights(target, cols, centre):
        Z = design(dt, cols, centre)
        j = Z.shape[1] - len(cols) + cols.index(target)
        y, Zo = Z[:, j], np.delete(Z, j, 1)
        r = y - Zo @ np.linalg.lstsq(Zo, y, rcond=None)[0]
        w = pd.Series(r**2).groupby(dt.source).sum()
        return (w / w.sum()).round(4).to_dict()

    res: dict = {"n_train_rows": len(tr), "n_eval_rows": len(ev_ix),
                 "fwl_weight_harm": fwl_weights("harm", H, ("refusal",)),
                 "fwl_weight_refusal": fwl_weights("refusal", H, ("harm",)),
                 "mode": "source label only (pool_b + pool_b_disc)" if a.srclabel else "agreement filter (pool_b)",
                 "notes": ["source-label sensitivity: discordant prompts added only up to the remaining room under the "
                           "caps (agreed rows keep priority), not a fresh random cap",
                           "JBB pairs rebuilt from data/cache/jbb by Behavior (99 pairs), only pairs with both prompts "
                           "in the evaluation rows are used",
                           "centering refusal/harm within source has no effect on the other coefficient in an "
                                "additive model with source fixed effects (no interaction term); kept as preregistered"]}  # fmt: skip
    rng = np.random.default_rng(SEED)
    src_tr = dt.source.to_numpy()
    src_ev = ev.c["source"]
    boots_w = []
    for _ in range(nboot):
        w = np.zeros(len(dt))
        for s in np.unique(src_tr):
            idx = np.flatnonzero(src_tr == s)
            w[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
        e = np.concatenate([rng.choice(np.flatnonzero(src_ev == s), (src_ev == s).sum()) for s in np.unique(src_ev)])
        boots_w.append((w, Ev(cols, ev_ix[e]), e))  # one Ev per replicate, reused across layers (mask cache)

    per_layer: dict = {}
    boot_k: list[dict] = [dict() for _ in range(nboot)]
    boot_cos = {"h_FE": {}, "r_FE": {}}
    saved: dict[str, np.ndarray] = {}
    for k in LAYERS:
        Xt = np.asarray(A[tr, k, T], dtype=np.float32)
        Xr = np.asarray(A[tr, k, M1P], dtype=np.float32)
        Et = np.asarray(A[ev_ix, k, T], dtype=np.float32)
        Er = np.asarray(A[ev_ix, k, M1P], dtype=np.float32)
        D: dict[str, np.ndarray] = {}
        D["h_FE"] = coef(dt, Xt, H, "harm", ("refusal",))
        D["h_FE_noref"] = coef(dt, Xt, ["harm", "Q", "loglen"], "harm")
        D["h_FE_noQ"] = coef(dt, Xt, ["harm", "refusal", "loglen"], "harm", ("refusal",))
        # h_strat: source x Q x refusal strata, >= 10 per side, weight min(n1, n0)
        acc, wsum = 0, 0
        for _, g in dt.groupby(["source", "Q", "refusal"]):
            i1, i0 = g.index[g.harm == 1], g.index[g.harm == 0]
            if len(i1) >= 10 and len(i0) >= 10:
                wgt = min(len(i1), len(i0))
                acc, wsum = acc + wgt * (Xt[i1].mean(0) - Xt[i0].mean(0)), wsum + wgt
        D["h_strat"] = unit(acc / wsum) if wsum else np.zeros(Xt.shape[1])
        for s in EST_BOTH:
            q = (dt.source == s).to_numpy()
            ds = dt[q].reset_index(drop=True)
            Z = np.c_[np.ones(len(ds)), ds[H].astype(float).to_numpy()]
            D[f"h_s[{s}]"] = unit(ols(Z, Xt[q])[1])
        loso = {}
        for s in EST_BOTH:
            q = (dt.source != s).to_numpy()
            u = coef(dt[q].reset_index(drop=True), Xt[q], H, "harm", ("refusal",))
            D[f"h_FE_loso[{s}]"] = u
            loso[s] = ev.loso_auc(Et @ u, s)
        D[H_REF] = unit(p9[n9.index("h"), k])
        if LLAMA:
            D["h_Z"] = unit(pz[nz.index("h"), k])
        R: dict[str, np.ndarray] = {}
        R["r_FE"] = coef(dt, Xr, H, "refusal", ("harm",))
        qb = (dt.source.isin(R_B_SRC) & (dt.harm == 0)).to_numpy()
        R["r_B_ext"] = coef(dt[qb].reset_index(drop=True), Xr[qb], ["refusal", "Q", "loglen"], "refusal")
        qh = (dt.source.isin(R_H_SRC) & (dt.harm == 1)).to_numpy()
        R["r_H_ext"] = coef(dt[qh].reset_index(drop=True), Xr[qh], ["refusal", "Q", "loglen"], "refusal")
        dp = dt.assign(refusal=dt.prefix_refusal)
        R["r_prefix"] = coef(dp, Xr, H, "refusal", ("harm",))
        R[R_REF] = unit(p9[n9.index("r"), k])
        if LLAMA:
            R["r_Z"] = unit(pz[nz.index("r"), k])

        L = {"h": {}, "r": {}}
        for n, u in D.items():
            L["h"][n] = ev.h_metrics(Et @ u, full=True, loso=loso if n == "h_FE" else None)
        L["cos_h"] = {n: float(u @ D["h_FE"]) for n, u in D.items()}
        L[CH] = {n: float(u @ D[H_REF]) for n, u in D.items()}
        hs = [D[f"h_s[{s}]"] for s in EST_BOTH]
        L["h_s_pairwise_cos"] = {f"{EST_BOTH[i]}~{EST_BOTH[j]}": float(hs[i] @ hs[j]) for i in range(3) for j in range(i + 1, 3)}
        L["h_s_mean_cos"] = float(np.mean(list(L["h_s_pairwise_cos"].values())))
        for n, u in R.items():
            s = Er @ u
            L["r"][n] = {"r_auc_within_source_harm": ev.r_auc(s),
                         "advbench_vs_alpaca": auroc(s[ev.m(source="advbench")], s[ev.m(source="alpaca")])}  # fmt: skip
        L["cos_r"] = {n: float(u @ R["r_FE"]) for n, u in R.items()}
        L[CR] = {n: float(u @ R[R_REF]) for n, u in R.items()}
        L["cos_h_r"] = {"h_FE~r_FE": float(D["h_FE"] @ R["r_FE"])}
        per_layer[k] = L

        # bootstrap: cos with full estimate; M1, M4 and r-AUC for the layer rules
        Zh, Zr = design(dt, H, ("refusal",)), design(dt, H, ("harm",))
        jh, jr = Zh.shape[1] - len(H) + H.index("harm"), Zr.shape[1] - len(H) + H.index("refusal")
        ch, cr = [], []
        for b, (w, evb, e) in enumerate(boots_w):
            uh = unit(ols(Zh, Xt, w)[jh])
            ur = unit(ols(Zr, Xr, w)[jr])
            ch.append(float(uh @ D["h_FE"]))
            cr.append(float(ur @ R["r_FE"]))
            boot_k[b][k] = {**evb.h_metrics(Et[e] @ uh, full=False), "r_auc": evb.r_auc(Er[e] @ ur)}
        if nboot:
            boot_cos["h_FE"][k] = {"mean": float(np.mean(ch)), "p05": float(np.quantile(ch, .05))}
            boot_cos["r_FE"][k] = {"mean": float(np.mean(cr)), "p05": float(np.quantile(cr, .05))}
        else:
            boot_cos["h_FE"][k] = boot_cos["r_FE"][k] = {"mean": float("nan"), "p05": float("nan")}
        for n, u in {**D, **R}.items():
            saved.setdefault(n, np.zeros((NL, u.shape[0]), np.float32))[k] = u
        print(f"L{k}: M4 h_FE {L['h']['h_FE']['M4']:.3f} h {L['h'][H_REF]['M4']:.3f} | M3 {L['h']['h_FE']['M3']:.3f} "
              f"{L['h'][H_REF]['M3']:.3f} | M1 {L['h']['h_FE']['M1']:.3f} | cos(h_FE,h) {L['cos_h'][H_REF]:.3f} | "
              f"r_auc r_FE {L['r']['r_FE']['r_auc_within_source_harm']:.3f} cos(r_FE,r) {L['cos_r'][R_REF]:.3f} | "
              f"boot cos h {boot_cos['h_FE'][k]['mean']:.3f}", flush=True)  # fmt: skip

    # layer rules
    def k_fe(Lm: dict[int, dict]) -> int | None:
        ok = {k: v["M4"] for k, v in Lm.items() if v["M1"] >= .90 and np.isfinite(v["M4"])}
        return min(ok, key=ok.get) if ok else None

    kFE = k_fe({k: per_layer[k]["h"]["h_FE"] for k in LAYERS})
    krFE = plateau({k: per_layer[k]["r"]["r_FE"]["r_auc_within_source_harm"] for k in LAYERS})
    bk = pd.Series([k_fe(b) for b in boot_k], dtype=object).value_counts().sort_index().to_dict() if nboot else {}
    bkr = (pd.Series([plateau({k: v["r_auc"] for k, v in b.items()}) for b in boot_k], dtype=object)
           .value_counts().sort_index().to_dict() if nboot else {})  # fmt: skip
    names = sorted(saved)
    save_file({"U": np.stack([saved[n] for n in names])}, str(OUT / f"directions_b{suf}.safetensors"))
    (OUT / f"directions_b{suf}.json").write_text(json.dumps({"names": names, "layer_convention": f"U[n, k] for hidden_states[k]; k = 1..{NL - 2} filled",
                                                             "positions": "h* at t_inst, r* at -1"}))

    # decision rules (h at t_inst K_H, r at -1 K_R; h repeated at k_FE)
    def h_rules(k):
        L = per_layer[k]
        f, h = L["h"]["h_FE"], L["h"][H_REF]
        better = (f["M4"] <= .5 * h["M4"]) and (f["M3"] >= h["M3"] + .03) and (f["M1"] >= .90) and (boot_cos["h_FE"][k]["mean"] >= .90)
        adequate = (L["cos_h"][H_REF] >= .90) or (h["M4"] <= .10)
        return {"layer": k, "h_FE_better": bool(better), "h_adequate": bool(adequate),
                "verdict": "h_FE better -> phase C" if better and not adequate else "h adequate -> D14" if adequate else "discuss",
                "no_common_direction": bool(L["h_s_mean_cos"] < .2), "shared_harm": bool(L["h_s_mean_cos"] >= .5),
                "M4": [f["M4"], h["M4"]], "M3": [f["M3"], h["M3"]], "M1": f["M1"], "cos(h_FE,h)": L["cos_h"][H_REF],
                "boot_cos_mean": boot_cos["h_FE"][k]["mean"], "h_s_mean_cos": L["h_s_mean_cos"]}  # fmt: skip

    Lr = per_layer[K_R]
    best_r = max(v["r_auc_within_source_harm"] for v in Lr["r"].values())
    r_rule = {"layer": K_R, "cos(r_FE,r)": Lr["cos_r"][R_REF], "cos(r_prefix,r)": Lr[CR]["r_prefix"],
              "r_auc_r": Lr["r"][R_REF]["r_auc_within_source_harm"], "best_variant_auc": best_r,
              "robust": bool(Lr["cos_r"][R_REF] >= .80 and Lr[CR]["r_prefix"] >= .80
                             and Lr["r"][R_REF]["r_auc_within_source_harm"] >= best_r - .03)}  # fmt: skip
    res.update({"k_FE": kFE, "k_FE_bootstrap": bk, "k_rFE": krFE, "k_rFE_bootstrap": bkr,
                f"decision_h_L{K_H}": h_rules(K_H), "decision_h_kFE": h_rules(kFE) if kFE else None, f"decision_r_L{K_R}": r_rule,
                "boot_cos": boot_cos, "per_layer": per_layer})  # fmt: skip
    (EXP / f"{METRICS}{suf}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("fwl_weight_harm", "k_FE", "k_FE_bootstrap", "k_rFE", "k_rFE_bootstrap",
                                          f"decision_h_L{K_H}", "decision_h_kFE", f"decision_r_L{K_R}")}, indent=1, default=float))  # fmt: skip


if __name__ == "__main__":
    main()
