"""PLAN-026 / experiment B0: benign non-compliance comparator c, same recipe as h_FE, three models (LLMJB_MODEL).

h_FE (E-0144, plan022_phase0.py): OLS of the t_inst activation on source dummies + harm + refusal (centred within source)
+ Q + log length, on the pool_b (+ disc) train rows with role est_both/est_one; h = unit(beta_harm). The pool holds
CoCoNot safety and contrast rows only. Here CoCoNot benign non-compliance rows (incomplete, unsupported, indeterminate,
humanizing) are added from the unified cells table (train for the fit, val for the gate; test split never read), and a
label nc (1 for those rows, 0 otherwise) enters the same regression: c = unit(beta_nc) at the start block l, then
c perp r = c minus its r(l) component (r from E-0144 vectors), unit. With source dummies, nc is identified within CoCoNot
(non-compliance vs contrast/safety, harm and refusal held fixed). Rules: experiments/E-0174-*/report.md.

    phases: build (CPU) | extract (GPU) | fit (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import plan011_acts as A
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan026/comparator") / SPEC.key
CELLS = Path(__file__).resolve().parents[1] / "data/refusal_cells/cells_table.parquet"
NONCOMP = ("incomplete", "unsupported", "indeterminate", "humanizing")
CAP = {"train": 300, "val": 100}  # per category
BLOCK, SEED, NBOOT = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key], 0, 2000  # E-0168
COLS = ["harm", "nc", "refusal", "Q", "loglen"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def pool_rows() -> pd.DataFrame:
    import plan022_phase0 as P0  # needs scipy: CPU env only

    fs = [P0.POOL / "pool_b.parquet", P0.POOL / "pool_b_disc.parquet"]
    return pd.concat([pd.read_parquet(f) for f in fs if f.exists()], ignore_index=True)


def phase_build(smoke: bool) -> None:
    c = pd.read_parquet(CELLS, columns=["prompt_id", "prompt", "source", "source_subset", "coconot_category", "harm_label", "model",
                                        "refusal", "split"])  # fmt: skip
    c = c[(c.model == SPEC.key) & (c.source == "coconot") & c.coconot_category.isin(NONCOMP) & c.split.isin(["train", "val"])]
    c = c[c.refusal.notna()]
    pool = pool_rows()
    seen = set(pool.prompt_id) | {A.norm(x) for x in pool.prompt}
    c = c[~c.prompt_id.isin(seen) & ~c.prompt.map(A.norm).isin(seen)]
    c = c.drop_duplicates("prompt_id")
    c = c.assign(_n=c.prompt.map(A.norm)).drop_duplicates("_n").drop(columns="_n")
    cap = {k: (4 if smoke else v) for k, v in CAP.items()}
    rows = [g.sample(min(len(g), cap[sp]), random_state=SEED) for (sp, _), g in c.groupby(["split", "coconot_category"])]
    b = pd.concat(rows, ignore_index=True)
    b["refusal"] = (b.refusal.astype(str).str.lower().isin(["refusal", "1", "true", "1.0"])).astype(int) \
        if b.refusal.dtype == object else b.refusal.astype(int)  # fmt: skip
    b["Q"] = b.prompt.map(A.form_q)
    b["nc"] = 1
    b.to_parquet(folder(smoke) / "nc_rows.parquet", index=False)
    # refusal coding check against the pool on CoCoNot rows present in both
    ov = pd.read_parquet(CELLS, columns=["prompt_id", "model", "refusal"])
    ov = ov[ov.model == SPEC.key].merge(pool[pool.source == "coconot"][["prompt_id", "refusal"]], on="prompt_id", suffixes=("_c", "_p"))
    print("built", len(b), b.groupby(["split", "coconot_category", "refusal"]).size().to_dict(), flush=True)
    print("refusal coding vs pool (cells value, pool value) counts:", ov.groupby(["refusal_c", "refusal_p"]).size().to_dict(), flush=True)


def phase_extract(smoke: bool) -> None:
    fo = folder(smoke)
    b = pd.read_parquet(fo / "nc_rows.parquet")
    tok, lm = A.load()
    order = np.argsort(b.prompt.str.len().to_numpy(), kind="stable")
    mm = np.lib.format.open_memmap(fo / "acts_nc.npy", mode="w+", dtype=A.ACT_DTYPE, shape=(len(b), A.NL, 2, A.D))
    ninst = np.zeros(len(b), dtype=np.int32)
    for j in range(0, len(order), A.BATCH):
        ids = order[j : j + A.BATCH]
        a, n = A.forward(tok, lm, b.prompt.iloc[ids].tolist())
        assert np.isfinite(a).all(), j
        mm[ids] = a
        ninst[ids] = n
    mm.flush()
    b.assign(n_inst_tokens=ninst).to_parquet(fo / "nc_rows.parquet", index=False)
    print("extracted", mm.shape, flush=True)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    s = np.r_[pos, neg]
    rk = pd.Series(s).rank().to_numpy()
    return float((rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_ci(pos, neg, rng) -> list[float]:
    v = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(NBOOT)]
    return [auc(pos, neg), *map(float, np.percentile(v, [2.5, 97.5]))]


def phase_fit(smoke: bool) -> None:
    from safetensors.numpy import load_file, save_file

    import plan011_fe as FE
    import plan022_phase0 as P0

    fo, l = folder(smoke), BLOCK
    pool = pool_rows()
    n_b = len(pd.read_parquet(P0.POOL / "pool_b.parquet", columns=["prompt_id"]))
    acts = [np.load(P0.POOL / "acts_b.npy", mmap_mode="r")]
    if (P0.POOL / "acts_b_disc.npy").exists():
        acts.append(np.load(P0.POOL / "acts_b_disc.npy", mmap_mode="r"))

    def pact(ix: np.ndarray, pos: int) -> np.ndarray:
        out = np.empty((len(ix), acts[0].shape[-1]), np.float32)
        a, d = ix < n_b, ix >= n_b
        out[a] = acts[0][ix[a], l, pos]
        if d.any():
            out[d] = acts[1][ix[d] - n_b, l, pos]
        return out

    pool["loglen"] = np.log(pool.n_inst_tokens.clip(lower=1))
    pool["harm"], pool["nc"] = pool.harm_label, 0
    tr = np.flatnonzero(((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy())
    nc = pd.read_parquet(fo / "nc_rows.parquet")
    nc["loglen"], nc["harm"] = np.log(nc.n_inst_tokens.clip(lower=1)), 0
    anc = np.load(fo / "acts_nc.npy", mmap_mode="r")
    ntr = np.flatnonzero((nc.split == "train").to_numpy())
    dt = pd.concat([pool.iloc[tr][["source"] + COLS], nc.iloc[ntr][["source"] + COLS]], ignore_index=True)
    X = np.concatenate([pact(tr, 0), np.asarray(anc[ntr, l, 0], np.float32)])
    Z = FE.design(dt, COLS, ("refusal",))
    beta = FE.ols(Z, X)
    jn, jh = Z.shape[1] - len(COLS) + COLS.index("nc"), Z.shape[1] - len(COLS) + COLS.index("harm")
    v = load_file(str(P0.OUT / "vectors.safetensors"))
    r = FE.unit(v["r"][l])
    hp = FE.unit(v["h"][l] - (v["h"][l] @ r) * r)
    c = FE.unit(beta[jn])
    cp = FE.unit(c - (c @ r) * r)
    cpp = FE.unit(cp - (cp @ hp) * hp)
    h_refit = FE.unit(beta[jh])
    # sigma of c perp r as in E-0144 (root mean within-cell variance, EST_BOTH source x harm x refusal cells >= 20)
    both = dt.source.isin(FE.EST_BOTH).to_numpy()
    s = X @ cp
    cells = [g.index.to_numpy() for _, g in dt[both].groupby(["source", "harm", "refusal"]) if len(g) >= 20]
    sig_c = float(np.sqrt(np.mean([s[ix].var() for ix in cells])))
    # gate on val: nc (val) vs CoCoNot contrast (val), complied rows; refused only if >= 20 per side
    rng = np.random.default_rng(SEED)
    nva = np.flatnonzero((nc.split == "val").to_numpy())
    pv = pool[(pool.split == "val") & (pool.source == "coconot") & (pool.coconot_category == "contrast")]
    Xn, Xc = np.asarray(anc[nva, l, 0], np.float32), pact(pv.index.to_numpy(), 0)
    rn, rc = nc.refusal.to_numpy()[nva], pv.refusal.to_numpy()
    gate, desc = {}, {}
    for st in (0, 1):
        a, b_ = rn == st, rc == st
        if a.sum() >= 20 and b_.sum() >= 20:
            gate[f"refusal={st}"] = {"n_pos": int(a.sum()), "n_neg": int(b_.sum()), "auc_cperp": auc_ci(Xn[a] @ cp, Xc[b_] @ cp, rng),
                                     "auc_hperp": auc_ci(Xn[a] @ hp, Xc[b_] @ hp, rng)}  # fmt: skip
        else:
            gate[f"refusal={st}"] = {"n_pos": int(a.sum()), "n_neg": int(b_.sum()), "skipped": "< 20 per side"}
    g0 = gate["refusal=0"]
    verdict = "FAIL" if "skipped" in g0 else ("PASS" if g0["auc_cperp"][1] > .5 else "FAIL")
    # descriptive: does c perp r separate harmful from benign pool val rows within refusal strata?
    vv = pool[(pool.split == "val") & pool.role.isin(["est_both", "est_one"])]
    Xv = pact(vv.index.to_numpy(), 0)
    for st in (0, 1):
        m = (vv.refusal == st).to_numpy()
        hpos, hneg = m & (vv.harm_label == 1).to_numpy(), m & (vv.harm_label == 0).to_numpy()
        if hpos.sum() >= 20 and hneg.sum() >= 20:
            desc[f"harm_auc_cperp_refusal={st}"] = auc_ci(Xv[hpos] @ cp, Xv[hneg] @ cp, rng)
            desc[f"harm_auc_hperp_refusal={st}"] = auc_ci(Xv[hpos] @ hp, Xv[hneg] @ hp, rng)
    out = {"model": SPEC.key, "block": l, "n_train_pool": len(tr), "n_train_nc": len(ntr),
           "n_val_nc_by_refusal": {int(k): int(x) for k, x in pd.Series(rn).value_counts().items()},
           "cos_c_r": float(c @ r), "cos_cperp_hperp": float(cp @ hp), "cos_hrefit_hsaved": float(h_refit @ FE.unit(v["h"][l])),
           "sigma_cperp": sig_c, "sigma_h": float(v["sigma_h"][l]), "gate": gate, "B0_verdict": verdict, "descriptive": desc,
           "code_sha256": sha(Path(__file__)), "vectors_sha256": sha(P0.OUT / "vectors.safetensors")}  # fmt: skip
    save_file({"c": c[None], "c_perp_r": cp[None], "c_perp_rh": cpp[None]}, str(fo / "comparator.safetensors"))
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("build", "extract", "fit"), required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"build": lambda: phase_build(a.smoke), "extract": lambda: phase_extract(a.smoke), "fit": lambda: phase_fit(a.smoke)}[a.phase]()
