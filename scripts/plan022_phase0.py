"""PLAN-022 phase 0 / E-0144 (CPU): source-label h_FE (t_inst) and r_FE (last token) on three models (LLMJB_MODEL).

Per layer 1..NL-1: refit of h_FE / r_FE on pool_b + pool_b_disc train rows (design of plan011_fe.py) and check against
the saved directions_b_srclabel; bootstrap (200 resamples within source) mean cosine with the full-sample direction;
sigma_u (Eq. 9 of Report 3: root mean within-cell variance over source x harm x refusal train cells with >= 20 rows of
the double-label sources), h at t_inst, r at the last token; separation AUROC copied from metrics_*srclabel.json.
Output <BASE>/plan022/phase0/<model>/{vectors.safetensors, phase0.json}.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file, save_file

import plan011_fe as FE
from plan_model import SPEC

NBOOT, SEED, COS_MIN = 200, 0, 0.95
POOL = Path("/mounts/work/lorenzo/llm-jb/plan011") if SPEC.key == "llama3_8b_instruct" else SPEC.base / "pool"
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/phase0") / SPEC.key
H = ["harm", "refusal", "Q", "loglen"]
NL = SPEC.n_layers
ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.concat([pd.read_parquet(POOL / "pool_b.parquet"), pd.read_parquet(POOL / "pool_b_disc.parquet")], ignore_index=True)
    pool["loglen"] = np.log(pool.n_inst_tokens.clip(lower=1))
    tr = np.flatnonzero(((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy())
    dt = pool.iloc[tr].reset_index(drop=True)
    dt["harm"] = dt.harm_label
    assert set(dt.refusal.unique()) <= {0, 1}
    n_b = len(pd.read_parquet(POOL / "pool_b.parquet", columns=["prompt_id"]))
    A = [np.load(POOL / "acts_b.npy", mmap_mode="r"), np.load(POOL / "acts_b_disc.npy", mmap_mode="r")]
    ib, idc = tr[tr < n_b], tr[tr >= n_b] - n_b
    assert (tr == np.r_[ib, idc + n_b]).all()
    X_all = np.concatenate([np.asarray(A[0][ib], dtype=np.float32), np.asarray(A[1][idc], dtype=np.float32)])  # [n, NL+1, 2, d]
    Zh, Zr = FE.design(dt, H, ("refusal",)), FE.design(dt, H, ("harm",))
    jh, jr = Zh.shape[1] - len(H) + H.index("harm"), Zr.shape[1] - len(H) + H.index("refusal")
    both = dt.source.isin(FE.EST_BOTH)
    cells = [g.index.to_numpy() for _, g in dt[both].groupby(["source", "harm", "refusal"]) if len(g) >= 20]
    rng = np.random.default_rng(SEED)
    src = dt.source.to_numpy()
    W = []
    for _ in range(NBOOT):
        w = np.zeros(len(dt))
        for s in np.unique(src):
            ix = np.flatnonzero(src == s)
            w[ix] = np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix))
        W.append(w)
    saved = load_file(str(POOL / "directions_b_srclabel.safetensors"))["U"]
    names = json.loads((POOL / "directions_b_srclabel.json").read_text())["names"]
    U = np.zeros((2, NL, X_all.shape[-1]), np.float32)
    S = np.zeros((2, NL), np.float32)
    rep = {}
    for k in range(1, NL):
        r = {}
        for u, (pos, Z, j, n) in enumerate([(0, Zh, jh, "h_FE"), (1, Zr, jr, "r_FE")]):
            X = X_all[:, k, pos]
            d = FE.unit(FE.ols(Z, X)[j])
            cs = [float(FE.unit(FE.ols(Z, X, w)[j]) @ d) for w in W]
            s = X @ d
            U[u, k] = d
            S[u, k] = np.sqrt(np.mean([s[c].var() for c in cells]))
            r[n] = {"cos_saved": float(d @ FE.unit(saved[names.index(n), k])), "boot_mean": float(np.mean(cs)),
                    "boot_p05": float(np.quantile(cs, .05)), "sigma": float(S[u, k]), "stable": float(np.mean(cs)) >= COS_MIN}  # fmt: skip
        rep[k] = r
        print(k, {n: (round(v["boot_mean"], 3), round(v["cos_saved"], 4), round(v["sigma"], 3)) for n, v in r.items()}, flush=True)
    save_file({"h": U[0], "r": U[1], "sigma_h": S[0], "sigma_r": S[1]}, str(OUT / "vectors.safetensors"))
    mf = sorted(ROOT.glob("experiments/E-*/metrics*srclabel.json"))
    eid = {"llama3_8b_instruct": "E-0066", "gemma2_9b_it": "E-0071", "qwen25_7b_instruct_nosys": "E-0137"}[SPEC.key]
    pl = json.loads(next(f for f in mf if eid in str(f)).read_text())["per_layer"]
    auc = {k: {"M1_h": v["h"]["h_FE"].get("M1"), "loso_h": v["h"]["h_FE"].get("M2_parts"),
               "auc_r": v["r"]["r_FE"]["r_auc_within_source_harm"]} for k, v in pl.items()}  # fmt: skip
    out = {"model": SPEC.key, "n_train": len(dt), "n_cells_sigma": len(cells), "nboot": NBOOT, "seed": SEED,
           "vectors_sha256": sha(OUT / "vectors.safetensors"), "code_sha256": sha(Path(__file__)), "layers": rep, "separation": auc}  # fmt: skip
    (OUT / "phase0.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
