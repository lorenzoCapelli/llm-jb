"""E-0184 (reviewer check): h perp r re-estimated WITHOUT WildJailbreak; C2 and C3-C5 on development prompts, three models.

Question: E-0183 showed that pooled C2 drops a lot when WildJailbreak (WJB) rows are removed. With source fixed effects the
harm coefficient of h_FE is identified only inside sources that carry both labels (WJB, OR-Bench, CoCoNot), and WJB gives
most of those rows. Does the downstream coupling (C3-C5) survive when h is estimated without any WJB row?

Two arms on the same 400 E-0154 EST development prompts (the E-0168/E-0173 set; the E-0171 test reserve is NOT touched):
  orig:  E-0144 phase-0 vectors (as E-0177).
  nowjb: h_FE refit at every layer with the E-0144 design (plan022_phase0) on the train rows minus every WJB row;
         sigma_h = same definition and same cells as E-0144 (projections of the new direction on all train rows);
         r_FE and sigma_r copied unchanged from E-0144, so only h changes.
Generation, judging and scoring are the frozen E-0177 code (plan025_wp6) with OUT and plan022_sweep.PH0 redirected.
C2 here = AUROC of h perp r on pool VALIDATION rows: set "EST" = non-WJB rows (the test of interest), "HELD" = WJB rows.

    LLMJB_MODEL=<model> python plan028_nowjb.py --phase fit|c2|sample|gen|judge|score --arm orig|nowjb [--cell X] [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import plan022_sweep as S
import plan025_wp6 as W
from plan_model import SPEC

BASE = Path("/mounts/work/lorenzo/llm-jb/plan028/nowjb")
PH0_ORIG = S.PH0
WJB = "wildjailbreak"
H = ["harm", "refusal", "Q", "loglen"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def ph0(arm: str) -> Path:
    return PH0_ORIG if arm == "orig" else BASE / "phase0" / SPEC.key


def redirect(arm: str) -> None:
    W.OUT = BASE / arm / SPEC.key
    S.PH0 = ph0(arm)


def pool() -> tuple[pd.DataFrame, list[np.ndarray], int]:
    P = Path("/mounts/work/lorenzo/llm-jb/plan011") if SPEC.key == "llama3_8b_instruct" else SPEC.base / "pool"
    b = pd.read_parquet(P / "pool_b.parquet")
    d = pd.concat([b, pd.read_parquet(P / "pool_b_disc.parquet")], ignore_index=True)
    d["loglen"] = np.log(d.n_inst_tokens.clip(lower=1))
    A = [np.load(P / "acts_b.npy", mmap_mode="r"), np.load(P / "acts_b_disc.npy", mmap_mode="r")]
    return d, A, len(b)


def rows_at(A: list[np.ndarray], n_b: int, ix: np.ndarray, k: int, pos: int) -> np.ndarray:
    ib, idc = ix[ix < n_b], ix[ix >= n_b] - n_b
    assert (ix == np.r_[ib, idc + n_b]).all()
    return np.concatenate([np.asarray(A[0][ib, k, pos], np.float32), np.asarray(A[1][idc, k, pos], np.float32)])


# ------------------------------------------------------------ fit (CPU)
def phase_fit() -> None:
    import plan011_fe as FE
    from safetensors.numpy import load_file, save_file

    out = ph0("nowjb")
    out.mkdir(parents=True, exist_ok=True)
    d, A, n_b = pool()
    tr = np.flatnonzero(((d.split == "train") & d.role.isin(["est_both", "est_one"])).to_numpy())
    dt = d.iloc[tr].reset_index(drop=True)
    dt["harm"] = dt.harm_label
    keep = (dt.source != WJB).to_numpy()
    dk = dt[keep].reset_index(drop=True)
    Z_all, Z_k = FE.design(dt, H, ("refusal",)), FE.design(dk, H, ("refusal",))
    j_all, j_k = Z_all.shape[1] - len(H), Z_k.shape[1] - len(H)  # index of "harm"
    cells = [g.index.to_numpy() for _, g in dt[dt.source.isin(FE.EST_BOTH)].groupby(["source", "harm", "refusal"]) if len(g) >= 20]
    v0 = load_file(str(PH0_ORIG / "vectors.safetensors"))
    NL = SPEC.n_layers
    Hn, Sg = np.zeros_like(v0["h"]), np.zeros_like(v0["sigma_h"])
    rep = {}
    for k in range(1, NL):
        X = rows_at(A, n_b, tr, k, 0)
        h = FE.unit(FE.ols(Z_k, X[keep])[j_k])
        s = X @ h
        Hn[k], Sg[k] = h, np.sqrt(np.mean([s[c].var() for c in cells]))
        r = v0["r"][k] / np.linalg.norm(v0["r"][k])
        ho = v0["h"][k] / np.linalg.norm(v0["h"][k])
        pn, po = h - (h @ r) * r, ho - (ho @ r) * r
        rep[k] = {"cos_h": float(h @ ho), "cos_hperp": float(pn @ po / np.linalg.norm(pn) / np.linalg.norm(po)),
                  "cos_h_r_new": float(h @ r), "cos_h_r_orig": float(ho @ r), "sigma_new": float(Sg[k]), "sigma_orig": float(v0["sigma_h"][k])}  # fmt: skip
        if k == W.BLOCK:  # code check: refit WITH WJB must reproduce the E-0144 direction
            rep[k]["cos_refit_with_wjb_vs_saved"] = float(FE.unit(FE.ols(Z_all, X)[j_all]) @ ho)
        print(k, {a: round(b, 3) for a, b in rep[k].items()}, flush=True)
    save_file({"h": Hn, "r": v0["r"], "sigma_h": Sg, "sigma_r": v0["sigma_r"]}, str(out / "vectors.safetensors"))
    info = {"model": SPEC.key, "n_train_all": len(dt), "n_train_nowjb": int(keep.sum()), "n_cells_sigma": len(cells),
            "both_label_sources_left": sorted(set(dk.source[dk.harm == 1]) & set(dk.source[dk.harm == 0])),
            "vectors_sha256": sha(out / "vectors.safetensors"), "orig_vectors_sha256": sha(PH0_ORIG / "vectors.safetensors"),
            "code_sha256": sha(Path(__file__)), "block": W.BLOCK, "layers": rep}  # fmt: skip
    (out / "phase0.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "layers"}), json.dumps(rep[W.BLOCK]))


# ------------------------------------------------------------ C2 on pool validation rows (CPU)
def phase_c2(smoke: bool) -> None:
    from safetensors.numpy import load_file

    d, A, n_b = pool()
    va = np.flatnonzero(((d.split == "val") & d.harm_label.isin([0, 1]) & d.refusal.isin([0, 1])).to_numpy())
    t = d.iloc[va].reset_index(drop=True)
    t["cell"] = np.where(t.harm_label == 1, "H", "B") + np.where(t.refusal == 1, "R", "C")
    t["set"] = np.where(t.source == WJB, "HELD", "EST")
    X = rows_at(A, n_b, va, W.BLOCK, 0)
    res = {}
    for arm in ("orig", "nowjb"):
        v = load_file(str(ph0(arm) / "vectors.safetensors"))
        h, r = v["h"][W.BLOCK], v["r"][W.BLOCK]
        h, r = h / np.linalg.norm(h), r / np.linalg.norm(r)
        hp = h - (h @ r) * r
        t["proj_hp"] = X @ (hp / np.linalg.norm(hp))
        redirect(arm)
        fo = W.folder(smoke)
        t[["prompt_id", "source", "set", "cell", "proj_hp"]].to_parquet(fo / "c2_proj.parquet", index=False)
        tab = {}
        groups = {"all": t, "no_wjb": t[t.set == "EST"], "wjb_only": t[t.set == "HELD"],
                  **{f"src:{s}": g for s, g in t.groupby("source")}}  # fmt: skip
        for gname, g in groups.items():
            for st, (a, b) in {"complied": ("HC", "BC"), "refused": ("HR", "BR")}.items():
                x, y = g[g.cell == a].proj_hp.to_numpy(), g[g.cell == b].proj_hp.to_numpy()
                if min(len(x), len(y)) >= 20:
                    tab[f"{gname}|{st}"] = {"auc": W.auc(x, y), "n_harm": len(x), "n_benign": len(y)}
        res[arm] = tab
    out = BASE / f"c2_{SPEC.key}.json"
    out.write_text(json.dumps(res, indent=1))
    for k in res["orig"]:
        print(f"{k:40s} orig {res['orig'][k]['auc']:.3f}  nowjb {res['nowjb'].get(k, {}).get('auc', float('nan')):.3f}  "
              f"(n {res['orig'][k]['n_harm']} v {res['orig'][k]['n_benign']})")  # fmt: skip


# ------------------------------------------------------------ prompts (CPU): same development prompts for both arms
def phase_sample(smoke: bool) -> None:
    p = pd.read_parquet(W.DEV)
    p = p[p.set == "EST"]
    if smoke:
        p = p.sort_values(["cell", "prompt_id"]).groupby("cell").head(2)
    fo = W.folder(smoke)
    p.to_parquet(fo / "prompts.parquet", index=False)
    print(fo, len(p), sha(fo / "prompts.parquet"), p.groupby("cell").size().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("fit", "c2", "sample", "gen", "judge", "score"), required=True)
    ap.add_argument("--arm", choices=("orig", "nowjb"), default="nowjb")
    ap.add_argument("--cell", choices=tuple(W.SIGN))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase == "fit":
        phase_fit()
    elif a.phase == "c2":
        phase_c2(a.smoke)
    else:
        redirect(a.arm)
        {"sample": lambda: phase_sample(a.smoke), "gen": lambda: W.phase_gen(a.smoke, a.cell),
         "judge": lambda: W.phase_judge(a.smoke), "score": lambda: W.phase_score(a.smoke)}[a.phase]()  # fmt: skip
        if a.phase == "score":
            shutil.copy(W.folder(a.smoke) / "metrics.json", BASE / f"metrics_{a.arm}_{SPEC.key}{'_smoke' if a.smoke else ''}.json")
