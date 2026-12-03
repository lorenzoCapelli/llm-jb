"""PLAN-022 / E-0159 (CPU, LLMJB_MODEL): choose the h block for READING harm, not for steering refusal; test whether one h exists across sources.
Per block k: h(k) = FE harm coefficient (design of plan022_phase0: source dummies + harm + refusal(centred) + Q + loglen, train rows est_both/est_one,
t_inst), h perp r(k) with r_FE(k) of phase0. Leave-one-source-out (LOSO) over the three sources that identify harm (EST_BOTH: wildjailbreak, coconot,
or_bench): refit without source s, cosine with the full h perp r, and out-of-source AUROC on val rows of s at fixed refusal (BC-HC, BR-HR, Q x length strata,
>= 10 per side). HELD reading: Q x length stratified AUROC on HELD val rows (as plan022_separation_qlen), both contrasts.
Rule (fixed before running): R(k) = mean of HELD BC-HC, HELD BR-HR and available LOSO out-of-source AUROCs; S(k) = mean LOSO cosine.
k_read = argmax R(k) among blocks with S(k) >= .80 (if none, argmax R and flag). 'One h across sources' if at k_read S >= .80 and min LOSO cosine >= .60.
No CIs (descriptive profile). Output plan022/readlayer/<model>.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan011_fe as FE
import plan022_phase0 as P0
import plan022_separation_qlen as QL
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/readlayer")
KSTEER = {"llama3_8b_instruct": 10, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]


def pos0(f, rows):
    a = np.load(P0.POOL / f, mmap_mode="r")
    out = np.empty((len(rows), a.shape[1], a.shape[-1]), np.float16)
    for i in range(0, len(rows), 512):
        out[i : i + 512] = a[rows[i : i + 512], :, 0]
    return out


def strata(t):
    L = t.n_inst_tokens.clip(lower=1).to_numpy()
    return np.where(L < 60, L // 3, 20 + (L - 60) // 10) * 2 + t.Q.astype(int).to_numpy()


def sauc(x, y, b):
    return QL.strat(x, y, b)[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a, c = (pd.read_parquet(P0.POOL / f) for f in ("pool_b.parquet", "pool_b_disc.parquet"))
    pool = pd.concat([a, c], ignore_index=True)
    pool["loglen"] = np.log(pool.n_inst_tokens.clip(lower=1))
    pool["harm"] = pool.harm_label
    tr = np.flatnonzero(((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy())
    trtxt = set(pool.iloc[tr].prompt.map(S.norm))
    va = np.flatnonzero(((pool.split == "val") & pool.refusal.isin([0, 1]) & pool.harm_label.isin([0, 1]) & ~pool.prompt.map(S.norm).isin(trtxt)).to_numpy())
    rows = np.r_[tr, va]
    nb = len(a)
    X = np.concatenate([pos0("acts_b.npy", rows[rows < nb]), pos0("acts_b_disc.npy", rows[rows >= nb] - nb)])
    order = np.r_[rows[rows < nb], rows[rows >= nb]]
    pos = {r: i for i, r in enumerate(order)}
    itr, iva = np.array([pos[r] for r in tr]), np.array([pos[r] for r in va])
    dt, tv = pool.iloc[tr].reset_index(drop=True), pool.iloc[va].reset_index(drop=True)
    held = ~tv.source.isin(S.EST).to_numpy()
    b, y, ref = strata(tv), tv.harm_label.to_numpy(), tv.refusal.to_numpy()
    vec = load_file(str(P0.OUT / "vectors.safetensors"))
    H = P0.H
    Z = FE.design(dt, H, ("refusal",))
    j = Z.shape[1] - len(H) + H.index("harm")
    loso = {}
    for s in FE.EST_BOTH:
        keep = (dt.source != s).to_numpy()
        d2 = dt[keep].reset_index(drop=True)
        Z2 = FE.design(d2, H, ("refusal",))
        loso[s] = (keep, Z2, Z2.shape[1] - len(H) + H.index("harm"))
    res, NL = [], X.shape[1]
    for k in range(1, NL - 1):
        Xt, Xv = X[itr, k].astype(np.float32), X[iva, k].astype(np.float32)
        r = FE.unit(vec["r"][k])
        perp = lambda h: FE.unit(h - (h @ r) * r)  # noqa: E731
        h = perp(FE.unit(FE.ols(Z, Xt)[j]))
        p = Xv @ h
        row = {"block": k}
        for ref_, nm in ((0, "BC_HC"), (1, "BR_HR")):
            q = held & (ref == ref_)
            row[f"held_{nm}"] = round(float(sauc(p[q], y[q], b[q])), 3)
        cs, oos = [], []
        for s, (keep, Z2, j2) in loso.items():
            h2 = perp(FE.unit(FE.ols(Z2, Xt[keep])[j2]))
            cs.append(float(h2 @ h))
            row[f"cos_wo_{s}"] = round(cs[-1], 3)
            p2 = Xv @ h2
            for ref_, nm in ((0, "BC_HC"), (1, "BR_HR")):
                q = (tv.source == s).to_numpy() & (ref == ref_)
                if min((y[q] == 1).sum(), (y[q] == 0).sum()) >= 10:
                    v = float(sauc(p2[q], y[q], b[q]))
                    row[f"oos_{s}_{nm}"] = round(v, 3)
                    oos.append(v)
        row["S"] = round(float(np.mean(cs)), 3)
        row["min_cos"] = round(float(np.min(cs)), 3)
        row["R"] = round(float(np.nanmean([row["held_BC_HC"], row["held_BR_HR"], *oos])), 3)
        res.append(row)
        print({kk: v for kk, v in row.items() if kk in ("block", "held_BC_HC", "held_BR_HR", "S", "min_cos", "R")}, flush=True)
    t = pd.DataFrame(res)
    ok = t[t.S >= 0.80]
    kr = int((ok if len(ok) else t).sort_values("R").block.iloc[-1])
    out = {"model": SPEC.key, "k_read": kr, "flag_no_stable_block": bool(len(ok) == 0), "k_steer": KSTEER,
           "one_h_across_sources": bool(t.set_index("block").loc[kr, "S"] >= .80 and t.set_index("block").loc[kr, "min_cos"] >= .60), "layers": res}  # fmt: skip
    (OUT / f"{SPEC.key}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({kk: v for kk, v in out.items() if kk != "layers"}))
    print(t.set_index("block").loc[sorted({kr, KSTEER})].T.to_string())


if __name__ == "__main__":
    main()
