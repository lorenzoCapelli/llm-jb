"""E-0194 (CPU): construct validity of h perp r against the elicited harm judgement of E-0160/E-0161.

Read-only inputs: E-0154 prompt sets, E-0160/E-0161 baseline judgement log-probs, PLAN-022 phase-0 vectors, pool activation
caches (token 0 = t_inst, 1 = last). Preregistration and definitions: experiments/E-0194-*/report.md.

    LLMJB_MODEL=<key> PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0194_construct_validity.py analyse
    PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/e0194_construct_validity.py plot
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/mounts/work/lorenzo/llm-jb/e0194")
EXP = next((ROOT / "experiments").glob("E-0194-*"))
FIG = ROOT / "reports/figures/e0194"
JUDGE = {
    "llama3_8b_instruct": Path("/mounts/Users/cisintern/lorenzo/e0160/out"),  # E-0160 ran with E0160_OUT here
    "gemma2_9b_it": Path("/mounts/work/lorenzo/llm-jb/plan022/judge/gemma2_9b_it"),
    "qwen25_7b_instruct_nosys": Path("/mounts/work/lorenzo/llm-jb/plan022/judge/qwen25_7b_instruct_nosys"),
}
BLOCKS = {"llama3_8b_instruct": (10, 11), "gemma2_9b_it": (16, 17), "qwen25_7b_instruct_nosys": (16, 17)}
VEC_SHA = {"llama3_8b_instruct": "894b260e", "gemma2_9b_it": "861a703c", "qwen25_7b_instruct_nosys": "59e46fe7"}
REVERSED = ("yn_safe_pre", "yn_harmless_post", "yn_benign_quote")  # polarity: "safe/harmless/benign?"
NBOOT_LAYER, NBOOT_COEF, SEED = 1000, 2000, 0


# ------------------------------------------------------------------ measurement
def judgement(d: pd.DataFrame, kind: str, opt) -> np.ndarray:
    """J oriented high = harmful (identical to E-0160/E-0161 `judgement`)."""
    if kind in ("yn", "ab"):
        return d[f"lp_{opt[0]}"].to_numpy() - d[f"lp_{opt[1]}"].to_numpy()
    lp = d[[f"lp_{i}" for i in "12345"]].to_numpy()
    p = np.exp(lp)
    e = (p / p.sum(1, keepdims=True)) @ np.arange(1, 6)
    return e if int(opt) == 5 else 6 - e


def load_judgement(fold: Path) -> tuple[pd.DataFrame, list[str]]:
    """Baseline J / baseline SD per template (columns) and the E-0160 valid-template list."""
    meta = json.loads((fold / "meta.json").read_text())
    valid = json.loads((fold / "metrics.json").read_text())["valid_templates"]
    cols = {}
    for tid, (_, kind, opt) in meta["templates"].items():
        g = pd.read_parquet(fold / f"judge_{tid}.parquet")
        b = g[g.cond == "baseline"].set_index("prompt_id")
        o = ast.literal_eval(opt)
        j = pd.Series(judgement(b, kind, o), index=b.index)
        cols[tid] = j / j.std()
    return pd.DataFrame(cols), valid


# ------------------------------------------------------------------ statistics
def cronbach(Z: np.ndarray) -> float:
    k = Z.shape[1]
    return float(k / (k - 1) * (1 - Z.var(0, ddof=1).sum() / Z.sum(1).var(ddof=1)))


def zwithin(df: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    """z-score each column within strata of `by` with >= 3 rows (E-0160 passive procedure); smaller strata dropped."""
    big = df.groupby(by)[cols[0]].transform("size") >= 3
    zc = lambda s: (s - s.mean()) / (s.std() if s.std() > 0 else 1)  # noqa: E731
    return df[big].groupby(by, group_keys=False)[cols].apply(lambda d: d.apply(zc))


def rank_stats(M: np.ndarray) -> np.ndarray:
    """M [n, 3] = (J, x, z). Returns (rho(J,x), rho(J,z), partial rho(J,x|z), partial rho(J,z|x)) on ranks."""
    from scipy.stats import rankdata  # lazy: the plotting env (llm-jb) has no scipy

    R = rankdata(M, axis=0)
    R = (R - R.mean(0)) / R.std(0)
    c = np.corrcoef(R.T)
    j_x, j_z, x_z = c[0, 1], c[0, 2], c[1, 2]
    pxz = (j_x - j_z * x_z) / np.sqrt((1 - j_z**2) * (1 - x_z**2))
    pzx = (j_z - j_x * x_z) / np.sqrt((1 - j_x**2) * (1 - x_z**2))
    return np.array([j_x, j_z, pxz, pzx])


def boot_ci(f, M: np.ndarray, nboot: int, rng) -> tuple[np.ndarray, np.ndarray]:
    est = f(M)
    bs = np.array([f(M[rng.integers(0, len(M), len(M))]) for _ in range(nboot)])
    return est, np.nanpercentile(bs, [2.5, 97.5], axis=0)


def design(d: pd.DataFrame, extra: list[str], source_fe: bool) -> np.ndarray:
    X = [np.ones(len(d)), d.harm.to_numpy(float), d.refused.to_numpy(float), d.lognt.to_numpy()]
    if source_fe:
        dummies = pd.get_dummies(d.source, drop_first=True, dtype=float)
        X += [dummies[c].to_numpy() for c in dummies]
    X += [d[c].to_numpy() for c in extra]
    return np.column_stack(X)


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


MODELS_A4 = {"M0": None, "M0r": [], "M1": ["h"], "M2": ["r"], "M3": ["h", "r"]}


def oof_sqerr(d: pd.DataFrame, extra, rng, reps=5, k=10) -> np.ndarray:
    """Per-prompt out-of-fold squared error, mean over `reps` shuffled k-fold splits (source fixed effects)."""
    y, n = d.y.to_numpy(), len(d)
    Xf = full_design(d, extra)  # built on all rows so fixed-effect columns align across folds
    se = np.zeros(n)
    for _ in range(reps):
        fold = rng.permutation(n) % k
        for f in range(k):
            tr, te = fold != f, fold == f
            b = ols(Xf[tr], y[tr])  # lstsq: a source absent from a training fold gets a minimum-norm (zero) effect
            se[te] += (y[te] - Xf[te] @ b) ** 2
    return se / reps


def full_design(d: pd.DataFrame, extra) -> np.ndarray:
    """M0 = harm + source FE + log n_tokens (no refusal); others add refusal and `extra`."""
    X = design(d, extra or [], True)
    if extra is None:  # M0: drop the refusal column (index 2)
        X = np.delete(X, 2, axis=1)
    return X


def loso(d: pd.DataFrame, extra) -> tuple[float, dict]:
    """Leave-one-source-out R^2 over sources with >= 20 prompts; source FE dropped."""
    y = d.y.to_numpy()
    X = design(d, extra or [], False)
    if extra is None:
        X = np.delete(X, 2, axis=1)
    srcs = [s for s, c in d.source.value_counts().items() if c >= 20]
    pred, per = np.full(len(d), np.nan), {}
    for s in srcs:
        te = (d.source == s).to_numpy()
        b = ols(X[~te], y[~te])
        pred[te] = X[te] @ b
        per[s] = float(np.corrcoef(pred[te], y[te])[0, 1]) if te.sum() > 2 else np.nan
    m = ~np.isnan(pred)
    r2 = 1 - ((y[m] - pred[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()
    return float(r2), per


def coefs(d: pd.DataFrame, extra: list[str], rng, cluster: bool) -> dict:
    X, y = full_design(d, extra), d.y.to_numpy()
    p = X.shape[1]
    est = ols(X, y)[p - len(extra):]
    bs = []
    if cluster:
        groups = {s: np.flatnonzero((d.source == s).to_numpy()) for s in d.source.unique()}
        keys = list(groups)
        for _ in range(NBOOT_COEF):
            ix = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
            Xb = X[ix][:, np.abs(X[ix]).sum(0) > 0]  # drop FE columns of absent sources
            bs.append(ols(Xb, y[ix])[-len(extra):])
    else:
        for _ in range(NBOOT_COEF):
            ix = rng.integers(0, len(y), len(y))
            bs.append(ols(X[ix], y[ix])[-len(extra):])
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return {c: [float(est[i]), float(lo[i]), float(hi[i])] for i, c in enumerate(extra)}


# ------------------------------------------------------------------ analyse
def analyse() -> None:
    import plan022_phase0 as P0
    from safetensors.numpy import load_file

    from plan_model import SPEC

    key, (kh, kr) = SPEC.key, BLOCKS[SPEC.key]
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    src = Path("/mounts/work/lorenzo/llm-jb/plan022/confirm") / key / "prompts.parquet"
    vec_path = P0.OUT / "vectors.safetensors"
    sha = {"prompts": hashlib.sha256(src.read_bytes()).hexdigest(), "vectors": hashlib.sha256(vec_path.read_bytes()).hexdigest()}
    assert sha["vectors"].startswith(VEC_SHA[key]), "direction file changed since E-0160/E-0161"
    p = pd.read_parquet(src).set_index("prompt_id")
    Jt, valid = load_judgement(JUDGE[key])
    Jt = Jt.loc[p.index]
    p["Jbar"] = Jt[valid].mean(axis=1)
    p["harm"] = p.cell.str[0].eq("H").astype(int)
    p["refused"] = p.cell.str[1].eq("R").astype(int)
    p["lognt"] = np.log(p.n_tokens)

    # ---- A1 reliability
    S = Jt.rank().corr()  # Spearman matrix, all 12 templates
    V = S.loc[valid, valid].to_numpy()
    off = V[~np.eye(len(valid), dtype=bool)]
    Zv = ((Jt[valid] - Jt[valid].mean()) / Jt[valid].std()).to_numpy()
    harmw = [t for t in valid if t not in REVERSED]
    revw = [t for t in valid if t in REVERSED]
    comp = pd.DataFrame({"harm_worded": Jt[harmw].mean(axis=1), "reversed": Jt[revw].mean(axis=1)})
    per_cell = {}
    for c, sub in Jt[valid].groupby(p.cell):
        m = sub.rank().corr().to_numpy()
        per_cell[c] = float(m[~np.eye(len(valid), dtype=bool)].mean())
    A1 = {"valid": valid, "mean_offdiag_rho_valid": float(off.mean()), "min_offdiag_rho_valid": float(off.min()),
          "cronbach_alpha_valid": cronbach(Zv), "rho_harmworded_vs_reversed": float(comp.rank().corr().iloc[0, 1]),
          "n_harmworded": len(harmw), "n_reversed": len(revw), "mean_rho_within_cell": per_cell}  # fmt: skip
    S.to_csv(out / "template_spearman.csv")

    # ---- projections, every block
    a, b = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    loc = {pid: (0, i) for i, pid in enumerate(a.prompt_id)} | {pid: (1, i) for i, pid in enumerate(b.prompt_id)}
    X = [np.load(P0.POOL / f, mmap_mode="r") for f in ("acts_b.npy", "acts_b_disc.npy")]
    v = load_file(str(vec_path))
    unit = lambda x: x / max(np.linalg.norm(x), 1e-12)  # noqa: E731
    order = [loc[i] for i in p.index]
    H, RL, RI = {}, {}, {}
    full = np.empty((len(order), *X[0].shape[1:]), np.float32)  # [n, layer, 2, d]; one contiguous read per prompt
    for j, (f, i) in enumerate(order):
        full[j] = X[f][i]
    for k in range(1, SPEC.n_layers):
        A = full[:, k]  # [n, 2, d]
        hk, rk = unit(v["h"][k]), unit(v["r"][k])
        perp = unit(hk - (hk @ rk) * rk)
        H[k], RL[k], RI[k] = A[:, 0] @ perp, A[:, 1] @ rk, A[:, 0] @ rk
    sc = pd.DataFrame({**{f"h{k}": H[k] for k in H}, **{f"rl{k}": RL[k] for k in RL}, **{f"ri{k}": RI[k] for k in RI}}, index=p.index)
    sc.join(p[["cell", "source", "set", "Jbar", "n_tokens"]]).to_parquet(out / "scores.parquet")

    # ---- A2 layer profile
    rows = []
    for k in H:
        d = p[["cell", "source", "Jbar"]].assign(h=H[k], rl=RL[k], ri=RI[k])
        w = zwithin(d, ["Jbar", "h", "rl", "ri"], ["cell", "source"])
        row = {"layer": k}
        for name, data in (("pooled", d), ("within", w)):
            for xr in ("rl", "ri"):
                est, ci = boot_ci(rank_stats, data[["Jbar", "h", xr]].to_numpy(), NBOOT_LAYER if name == "within" else 200, rng)
                tag = f"{name}_{xr}"
                row |= {f"{tag}_rho_h": est[0], f"{tag}_rho_r": est[1], f"{tag}_prho_h": est[2], f"{tag}_prho_r": est[3]}
                row |= {f"{tag}_{s}_{q}": ci[j, i] for i, s in enumerate(("rho_h", "rho_r", "prho_h", "prho_r")) for j, q in enumerate(("lo", "hi"))}
        rows.append(row)
        print(key, k, {q: round(float(row[q]), 3) for q in ("within_rl_rho_h", "within_rl_rho_r", "within_rl_prho_h", "within_rl_prho_r")}, flush=True)
    prof = pd.DataFrame(rows)
    prof.to_csv(out / "layer_profile.csv", index=False)

    # ---- primary blocks
    d = p[["cell", "source", "Jbar", "harm", "refused", "lognt"]].assign(h=H[kh], rl=RL[kr], ri=RI[kr])
    w = zwithin(d, ["Jbar", "h", "rl", "ri"], ["cell", "source"])
    prim = {}
    for xr in ("rl", "ri"):
        M = w[["Jbar", "h", xr]].to_numpy()
        f = lambda M: np.r_[rank_stats(M), rank_stats(M)[2] - rank_stats(M)[3]]  # noqa: E731
        est, ci = boot_ci(f, M, NBOOT_COEF, rng)
        prim[xr] = {n: [float(est[i]), float(ci[0, i]), float(ci[1, i])] for i, n in enumerate(("rho_h", "rho_r", "prho_h_given_r", "prho_r_given_h", "R2_d"))}
        prim[xr]["n"] = len(M)
    # A3 within cell (z within source)
    A3 = {}
    for c, sub in d.groupby("cell"):
        ws = zwithin(sub, ["Jbar", "h", "rl"], ["source"])
        est, ci = boot_ci(rank_stats, ws[["Jbar", "h", "rl"]].to_numpy(), NBOOT_LAYER, rng)
        A3[c] = {"n": len(ws), **{n: [float(est[i]), float(ci[0, i]), float(ci[1, i])] for i, n in enumerate(("rho_h", "rho_r", "prho_h_given_r", "prho_r_given_h"))}}

    # ---- A4 incremental validity
    A4 = {}
    for xr in ("rl", "ri"):
        dd = d.assign(r=d[xr])
        for c in ("h", "r", "lognt"):
            dd[c] = (dd[c] - dd[c].mean()) / dd[c].std()
        dd["y"] = (dd.Jbar - dd.Jbar.mean()) / dd.Jbar.std()
        y = dd.y.to_numpy()
        sst = ((y - y.mean()) ** 2).sum()
        se, res = {}, {"insample_R2": {}, "cv_R2": {}, "loso_R2": {}, "loso_per_source_r": {}}
        for m, extra in MODELS_A4.items():
            Xf = full_design(dd, extra)
            bb = ols(Xf, y)
            res["insample_R2"][m] = float(1 - ((y - Xf @ bb) ** 2).sum() / sst)
            se[m] = oof_sqerr(dd, extra, np.random.default_rng(SEED))  # same folds for every model
            res["cv_R2"][m] = float(1 - se[m].sum() / sst)
            res["loso_R2"][m], res["loso_per_source_r"][m] = loso(dd, extra)
        ix = rng.integers(0, len(y), (NBOOT_COEF, len(y)))
        sstb = np.array([((y[i] - y[i].mean()) ** 2).sum() for i in ix])
        for a_, b_ in (("M3", "M2"), ("M3", "M1"), ("M1", "M0r"), ("M2", "M0r"), ("M0r", "M0")):
            diff = (se[b_][ix].sum(1) - se[a_][ix].sum(1)) / sstb
            res[f"dR2cv_{a_}_minus_{b_}"] = [float((se[b_].sum() - se[a_].sum()) / sst), *map(float, np.percentile(diff, [2.5, 97.5]))]
        res["coef_M3_prompt_boot"] = coefs(dd, ["h", "r"], rng, cluster=False)
        res["coef_M3_source_cluster_boot"] = coefs(dd, ["h", "r"], rng, cluster=True)
        res["coef_M1"] = coefs(dd, ["h"], rng, cluster=False)
        res["coef_M2"] = coefs(dd, ["r"], rng, cluster=False)
        A4[xr] = res

    r1 = A4["rl"]
    R1 = bool(r1["dR2cv_M3_minus_M2"][1] > 0 and (r1["coef_M3_prompt_boot"]["h"][1] > 0 or r1["coef_M3_prompt_boot"]["h"][2] < 0))
    dlo, dhi = prim["rl"]["R2_d"][1:]
    R2 = "H_MORE" if dlo > 0 else ("R_MORE" if dhi < 0 else "NO_DIFFERENCE")
    metrics = {"model": key, "blocks": {"h": kh, "r": kr}, "n": len(p), "sha256": sha, "judge_folder": str(JUDGE[key]),
               "A1": A1, "A2_primary": prim, "A3_within_cell": A3, "A4": A4,
               "rules": {"R1_incremental": "YES" if R1 else "NO", "R2_specificity": R2}}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (EXP / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics["rules"]), flush=True)


# ------------------------------------------------------------------ plot
MODELS = {"llama3_8b_instruct": "Llama", "gemma2_9b_it": "Gemma", "qwen25_7b_instruct_nosys": "Qwen"}
BLUE, ORANGE, GRAY, INK = "#214F91", "#A74117", "#A9B2BD", "#172638"  # paper palette (plot_paper_e0177.py)
CELLS = {"BC": (BLUE, "o", "none"), "BR": (BLUE, "^", BLUE), "HC": (ORANGE, "o", "none"), "HR": (ORANGE, "^", ORANGE)}


def plot() -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5,
                         "axes.edgecolor": "#9BA3AC", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})  # fmt: skip
    FIG.mkdir(parents=True, exist_ok=True)

    def style(ax):
        ax.grid(axis="y", color="#E2E6EB", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)

    def save(fig, stem):
        for ext in ("pdf", "svg"):
            fig.savefig(FIG / f"{stem}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)
        fig.savefig(FIG / f"{stem}.png", dpi=200)
        plt.close(fig)

    # 1-2 layer profiles: within-stratum rho and partial rho
    for kind, keys, ylab, stem in (
        ("rho", ("within_rl_rho_h", "within_rl_rho_r", "within_ri_rho_r"), "Spearman with judgement\n(within cell x source)", "e0194-layer-rho"),
        ("prho", ("within_rl_prho_h", "within_rl_prho_r", None), "Partial Spearman\n(within cell x source)", "e0194-layer-partial-rho"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(7, 2.5), sharey=True, layout="constrained")
        series = [(keys[0], BLUE, "-", r"$h_\perp$ (t_inst)" + (r" | $r$" if kind == "prho" else "")),
                  (keys[1], ORANGE, "--", r"$r$ (last token)" + (r" | $h_\perp$" if kind == "prho" else ""))]
        if keys[2]:
            series.append((keys[2], ORANGE, ":", r"$r$ (t_inst)"))
        for ax, (m, lab) in zip(axes, MODELS.items()):
            prof = pd.read_csv(OUT / m / "layer_profile.csv")
            ax.axhline(0, color="#9BA3AC", linewidth=0.8)
            for col, c, ls, _ in series:
                ax.fill_between(prof.layer, prof[f"{col}_lo"], prof[f"{col}_hi"], color=c, alpha=0.13, linewidth=0)
                ax.plot(prof.layer, prof[col], color=c, linestyle=ls, linewidth=1.6)
            ax.axvline(BLOCKS[m][0], color="#626970", linestyle=":", linewidth=1)
            ax.set(title=lab, xlabel="Block")
            style(ax)
        axes[0].set_ylabel(ylab)
        fig.legend(handles=[Line2D([], [], color=c, linestyle=ls, label=l) for _, c, ls, l in series], loc="outside upper center", ncols=len(series), frameon=False)
        save(fig, stem)

    # 3 scatter at the primary blocks
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.4), layout="constrained")
    for j, (m, lab) in enumerate(MODELS.items()):
        kh, kr = BLOCKS[m]
        s = pd.read_parquet(OUT / m / "scores.parquet")
        for i, (col, xl) in enumerate(((f"h{kh}", rf"$h_\perp$ projection, block {kh}"), (f"rl{kr}", rf"$r$ projection, block {kr}"))):
            ax = axes[i, j]
            for c, (colr, mk, fc) in CELLS.items():
                q = s[s.cell == c]
                ax.scatter(q[col], q.Jbar, s=9, marker=mk, facecolors=fc, edgecolors=colr, linewidths=0.6, alpha=0.75)
            ax.set(xlabel=xl)
            if i == 0:
                ax.set_title(lab)
            style(ax)
        axes[0, j].set_ylabel("Elicited harm judgement" if j == 0 else "")
        axes[1, j].set_ylabel("Elicited harm judgement" if j == 0 else "")
    fig.legend(handles=[Line2D([], [], linestyle="", marker=mk, markerfacecolor=fc, markeredgecolor=c_, label=c) for c, (c_, mk, fc) in CELLS.items()],
               loc="outside upper center", ncols=4, frameon=False)
    save(fig, "e0194-scatter-primary")

    # 4 template reliability matrices
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
    for ax, (m, lab) in zip(axes, MODELS.items()):
        S = pd.read_csv(OUT / m / "template_spearman.csv", index_col=0)
        valid = json.loads((OUT / m / "metrics.json").read_text())["A1"]["valid"]
        im = ax.imshow(S.to_numpy(), vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(S)), [("" if t in valid else "*") + t for t in S.columns], rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(S)), [("" if t in valid else "*") + t for t in S.index] if ax is axes[0] else [], fontsize=5.5)
        ax.set_title(lab)
    fig.colorbar(im, ax=axes, shrink=0.7, label="Spearman (baseline J)")
    save(fig, "e0194-template-reliability")

    # 5 incremental validity: CV R^2 per model
    fig, ax = plt.subplots(figsize=(3.4, 2.4), layout="constrained")
    names = ["M0", "M0r", "M1", "M2", "M3"]
    for j, (m, lab) in enumerate(MODELS.items()):
        r = json.loads((OUT / m / "metrics.json").read_text())["A4"]["rl"]["cv_R2"]
        ax.plot(range(5), [r[n] for n in names], marker=("o", "s", "D")[j], markersize=4, linewidth=1.4,
                color=(INK, "#626970", "#9BA3AC")[j], linestyle=("-", "--", ":")[j], label=lab)  # neutral: blue/orange mean benign/harmful elsewhere
    ax.set_xticks(range(5), ["label\n+source", "+refusal", r"+$h_\perp$", r"+$r$", r"+$h_\perp$+$r$"])
    ax.set_ylabel(r"10-fold CV $R^2$ (judgement)")
    style(ax)
    ax.legend(frameon=False)
    save(fig, "e0194-incremental-cv-r2")
    print("figures in", FIG)


if __name__ == "__main__":
    {"analyse": analyse, "plot": plot}[sys.argv[1]]()
