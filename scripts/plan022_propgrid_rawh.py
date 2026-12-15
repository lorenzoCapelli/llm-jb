"""PLAN-022 / E-0170: reread the E-0162 r push on the raw h_FE direction instead of h perp r (CPU, post hoc).

raw_h(m) = <x, unit h_FE(m)> = c_m <x, r(m)> + s_m <x, hp(m)>, exact because hp(m) = unit(h(m) - c_m r(m)).
Same alignment, SD standardisation, direct-component subtraction, randoms and bootstrap as plan022_propgrid.phase_score.
Rules: experiments/E-0170-*/report.md (written before computing).

    LLMJB_MODEL=... PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plan022_propgrid_rawh.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import plan022_propgrid as G
import plan022_sweep as S

ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / "experiments").glob("E-0170-*"))


def boot_net(e: np.ndarray, idx: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    """e [4, P, M] -> point [M], boot [B, M] of mean(dir) - max/min(mean(randoms))."""
    f = np.max if how == "max" else np.min
    mu, mb = e.mean(1), e[:, idx].mean(2)  # [4, M], [4, B, M]
    return mu[0] - f(mu[1:], 0), mb[0] - f(mb[1:], 0)


def main() -> None:
    folder = G.OUT / "full"
    res = np.load(folder / "proj.npy")  # [cond, P, NL, pos, read(r, hp)]
    p = pd.read_parquet(folder / "prompts.parquet")
    meta = json.loads((folder / "meta.json").read_text())
    conds = [tuple(c) for c in meta["conds"]]
    adm = meta["admitted"]
    U, sig, rnd, hraw = G.directions()
    U, sig, rnd = U.numpy(), sig.numpy(), rnd.numpy()
    h = hraw.float().numpy()
    nh = np.linalg.norm(h, axis=1, keepdims=True)
    h = np.divide(h, nh, out=np.zeros_like(h), where=nh > 0)  # [NL, d]; block 0 has no direction and is never read
    c = np.einsum("md,md->m", h, U[:, 0])
    s = np.sqrt(1 - c**2)
    ok = nh[:, 0] > 0
    assert ok[1:].all() and np.allclose(np.einsum("md,md->m", h, U[:, 1])[ok], s[ok], atol=1e-4), "h not in span(r, hp)"
    raw = c[None, None, :, None] * res[..., 0] + s[None, None, :, None] * res[..., 1]  # [cond, P, NL, pos]
    R = np.concatenate([res, raw[..., None]], -1)  # read: r, hp, raw_h
    Ur = np.concatenate([U, h[:, None]], 1)  # [NL, 3, d]
    base = R[0]
    sd = base.std(0, ddof=1)  # [NL, pos, 3]
    sgn = p.cell.map(S.SIGN).to_numpy()[:, None, None, None]
    rng = np.random.default_rng(22)
    cells = p.cell.to_numpy()
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == k), (cells == k).sum()) for k in sorted(set(cells))])
                    for _ in range(G.NBOOT)])  # fmt: skip  (same draws as E-0162)
    ci = {k: i for i, k in enumerate(conds)}
    ls = sorted({k[1] for k in conds if k[0] == "r"})
    rows = []
    for l in ls:
        for a in G.ALPHAS:
            e, dec = [], None
            for x in G.VECS:
                u = U[l, 0] if x == "dir" else rnd[G.VECS.index(x) - 1]
                geo = a * sig[l, 1] * np.einsum("d,mkd->mk", u, Ur)  # [NL, 3]
                delta = sgn * (R[ci[("r", l, a, x)]] - base) - geo[None, :, None, :]  # aligned, raw units
                if x == "dir":
                    dec = delta.mean(0)  # [NL, pos, 3]
                e.append(delta / sd[None])
            e = np.stack(e)  # [4, P, NL, pos, 3]
            for pi, pos in enumerate(G.POS):
                for ri, rd in enumerate(("r", "hp", "raw_h")):
                    ee = e[..., pi, ri]
                    pmx, bmx = boot_net(ee, idx, "max")
                    pmn, bmn = boot_net(ee, idx, "min")
                    lomx = np.nanpercentile(bmx, 2.5, 0)
                    himn = np.nanpercentile(bmn, 97.5, 0)
                    for m in range(l + 1, G.NL):
                        rows.append({"l": l, "m": m, "alpha": a, "pos": pos, "read": rd, "admitted_m": m in adm,
                                     "N_max": pmx[m], "lo_max": lomx[m], "N_min": pmn[m], "hi_min": himn[m],
                                     "dir_raw": dec[m, pi, ri], "c_m": c[m], "s_m": s[m]})  # fmt: skip
    g = pd.DataFrame(rows)
    out_dir = EXP / "runs" / G.SPEC.key
    out_dir.mkdir(parents=True, exist_ok=True)
    g.to_csv(out_dir / "grid_rawh.csv", index=False)

    # sanity: hp / N_max reproduces E-0162 grid.csv
    old = pd.read_csv(folder / "grid.csv")
    old = old[(old.src == "r") & (old.read == "hp")].set_index(["l", "m", "alpha", "pos"]).N
    new = g[g.read == "hp"].set_index(["l", "m", "alpha", "pos"]).N_max
    diff = float((old - new.reindex(old.index)).abs().max())

    out = {"model": G.SPEC.key, "sanity_max_abs_diff_vs_E0162": diff, "c_m_admitted": {int(m): float(c[m]) for m in adm},
           "verdicts": {}}  # fmt: skip
    for a in G.ALPHAS:
        for pos in G.POS:
            q = g[(g.alpha == a) & (g.pos == pos) & g.admitted_m]
            hp, rh, rr = (q[q.read == k].set_index(["l", "m"]) for k in ("hp", "raw_h", "r"))
            k = len(rh)
            neg_h, pos_h = int((rh.hi_min < 0).sum()), int((rh.lo_max > 0).sum())
            neg_hp = int((hp.hi_min < 0).sum())
            if neg_h > k / 2:
                v = "REAL_NEGATIVE"
            elif neg_h < 0.2 * k and neg_h < neg_hp / 2:
                v = "ARTEFACT"
            else:
                v = "MIXED"
            out["verdicts"][f"a{a:g}_{pos}"] = {
                "pairs": k, "NEG_raw_h": neg_h, "POS_raw_h": pos_h, "NEG_hp_same_convention": neg_hp, "verdict": v,
                "median_Nmin_raw_h": float(rh.N_min.median()), "median_Nmax_raw_h": float(rh.N_max.median()),
                "median_Nmax_hp": float(hp.N_max.median()),
                "decomp_mean_raw_units": {"d_raw_h": float(rh.dir_raw.mean()), "c_x_d_r": float((rr.c_m * rr.dir_raw).mean()),
                                          "s_x_d_hp": float((hp.s_m * hp.dir_raw).mean())},
            }  # fmt: skip
    out["primary"] = out["verdicts"]["a8_last"]
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["verdicts"], indent=1), "\nsanity diff", diff, flush=True)


if __name__ == "__main__":
    main()
