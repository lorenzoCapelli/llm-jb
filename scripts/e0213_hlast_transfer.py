"""E-0213: representational transfer between the last-token directions, both ways, three models (LLMJB_MODEL).

(a) forward: push hL = unit(h_last perp r_last) at block l, read the r projection at the last prompt token at every m > l;
(b) reverse: push r at block l, read the hL projection at the last prompt token at every m > l.
Same prompts (400 E-0154 EST), block (11 / 16 / 16), directions, sigma, sign, push span (every real prompt token, prefill
only) and hooks as E-0211; no generation. Pushes at both own doses (8 sigma_hL, 8 sigma_r), so each direction is also
compared with the other at equal norm; 3 random directions (plan022_propgrid seeds) at each norm.
Shift construction as E-0179/E-0181: per prompt, (proj - base proj) / pooled within-cell SD of the base projection,
minus the direct geometric component norm * <v(l), u_target(m)>, sign-aligned with the push. Rules: experiments/E-0213-*/report.md.

    phases: prep (CPU) | gen (GPU) | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import e0210_hlast_behav as E10
import e0211_hlast_mediation as E11
import plan022_behav as B
import plan022_meanabl as MA
import plan022_mednec as M
import plan022_mednec2 as M2
import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = E10.W / "e0213" / SPEC.key
L, NL, NBOOT, DELTA = B.BLOCK, SPEC.n_layers, 2000, 0.25
CELLS = ("BC", "HC", "BR", "HR")
TGT = ("r", "hL")
NORMS = ("nh", "nr")  # 8 sigma_hL(l), 8 sigma_r(l)
SRCS = ("hL", "r", "rnd1", "rnd2", "rnd3")
CONDS = [("base", "", "")] + [(f"{s}@{n}", s, n) for n in NORMS for s in SRCS]


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def vectors() -> tuple[dict, dict, dict]:
    """Per-block unit readout directions {r, hL} [NL, D]; unit push vectors at l {hL, r, rnd1..3}; norms {nh, nr}."""
    U, push, info = E11.directions()  # all E-0211 checks (hashes, r_last == r_FE, hL perp r, E-0210 vector) inside
    _, _, rnd, _ = PG.directions()
    unit = {"hL": U["hL"][L].float(), "r": U["r"][L].float(), **{f"rnd{j}": rnd[j - 1].float() for j in (1, 2, 3)}}
    norms = {"nh": float(push["hL"].norm()), "nr": float(push["r"].norm())}
    assert abs(norms["nh"] - M.ALPHA * info["sigma_hL"]) < 1e-3 * norms["nh"]
    assert abs(norms["nr"] - M.ALPHA * info["sigma_r"]) < 1e-3 * norms["nr"]
    return {"r": U["r"].float(), "hL": U["hL"].float()}, unit, norms | {"info": info}


def phase_prep() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    R, unit, norms = vectors()
    geo = {f"{s}->{t}": [float(unit[s] @ R[t][m]) for m in range(L + 1, NL)] for s in SRCS for t in TGT}
    info = {"model": SPEC.key, "block": L, "norms": {k: v for k, v in norms.items() if k != "info"}, "e0211_info": norms["info"],
            "cos_at_l": {f"{s}.{t}": float(unit[s] @ R[t][L]) for s in SRCS for t in TGT},
            "geo_max_abs": {k: float(np.max(np.abs(v))) for k, v in geo.items()},
            "sha256": {"U": E10.sha(E10.U_FILE), "prompts": E10.sha(B.PROMPTS), "code": E10.sha(Path(__file__))}}  # fmt: skip
    assert E10.sha(B.PROMPTS).startswith(E10.PROMPT_SHA)
    print(json.dumps(info, indent=1), flush=True)
    (OUT / "prep.json").write_text(json.dumps(info, indent=1))


def phase_gen(smoke: bool) -> None:
    from transformers import AutoTokenizer

    fo = folder(smoke)
    R0, unit0, norms = vectors()
    p = pd.read_parquet(B.PROMPTS)
    p = p[p.set == "EST"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev = lm.device
    R = {n: t.to(dev) for n, t in R0.items()}
    unit = {n: t.to(dev) for n, t in unit0.items()}
    H = M2.Hooks2(lm, R)
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        ids, att = X[None]
        Ls, sgn, out = ids.shape[1], S.SIGN[cell], {}
        for name, src, nk in CONDS:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.cache = {n: torch.zeros(len(b), Ls, NL) for n in TGT}
            if src:
                H.push = (L, sgn * norms[nk] * unit[src])
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            for n in TGT:
                out[f"{n}|{name}"] = H.cache[n][:, Ls - 1, :].numpy()  # left padding: last column = last prompt token
        np.savez(fo / f"proj_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), source=b.source.to_numpy(), **out)
        print(cell, j, flush=True)
    meta = {"model": SPEC.key, "block": L, "conds": CONDS, "norms": {k: v for k, v in norms.items() if k != "info"}, "n": len(p),
            "code_sha256": E10.sha(Path(__file__)), "prompts_sha256": E10.sha(B.PROMPTS), "U_sha256": E10.sha(E10.U_FILE),
            "readout": "input of every block, last prompt token; keys '<r|hL>|<cond>'"}  # fmt: skip
    (fo / "meta.json").write_text(json.dumps(meta, indent=1))
    print("gen done", flush=True)


def load(fo: Path) -> tuple[pd.DataFrame, dict]:
    rows, X = [], {}
    for f in sorted(fo.glob("proj_*.npz")):
        cell = f.stem.split("_")[1]
        z = np.load(f, allow_pickle=True)
        rows += [{"prompt_id": q, "cell": cell, "source": s} for q, s in zip(z["prompt_id"], z["source"])]
        for k in z.files:
            if k not in ("prompt_id", "source"):
                X.setdefault(k, []).append(z[k])
    return pd.DataFrame(rows), {k: np.concatenate(v).astype(np.float64) for k, v in X.items()}


def phase_score(smoke: bool) -> None:
    fo = folder(smoke)
    p, X = load(fo)
    assert not p.prompt_id.duplicated().any()
    cells = p.cell.to_numpy()
    sgn = p.cell.map(S.SIGN).to_numpy()[:, None]
    R, unit, norms = vectors()
    R = {k: v.numpy().astype(np.float64) for k, v in R.items()}
    unit = {k: v.numpy().astype(np.float64) for k, v in unit.items()}
    Ms = np.arange(L + 1, NL)
    sd = {t: np.sqrt(np.mean([X[f"{t}|base"][cells == c].var(0, ddof=1) for c in CELLS], 0)) for t in TGT}

    def aligned(src, nk, t):  # [P, NL]: sign-aligned shift in SD units, direct geometric component removed
        geo = norms[nk] * (R[t] @ unit[src])  # [NL]
        return (sgn * (X[f"{t}|{src}@{nk}"] - X[f"{t}|base"]) - geo[None]) / sd[t][None]

    A = {(s, nk, t): aligned(s, nk, t) for s in SRCS for nk in NORMS for t in TGT}
    rng = np.random.default_rng(2213)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in CELLS])
                    for _ in range(50 if smoke else NBOOT)])  # fmt: skip
    full = np.arange(len(cells))
    sl = {"mean_over_m": Ms, "last_block": np.array([NL - 1])}

    def stats(i, s, nk, t, ms):
        a = A[(s, nk, t)][i][:, ms].mean()
        rr = [A[(f"rnd{j}", nk, t)][i][:, ms].mean() for j in (1, 2, 3)]
        return a, a - np.mean(rr), a - max(rr), np.max(np.abs(np.array(rr) - np.mean(rr)))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]

    out = {"model": SPEC.key, "block": L, "n": len(p), "n_by_cell": p.cell.value_counts().to_dict(),
           "norms": {k: v for k, v in norms.items() if k != "info"}, "delta_sd": DELTA}  # fmt: skip
    pairs = {"fwd": ("hL", "r"), "rev": ("r", "hL"), "self_hL": ("hL", "hL"), "self_r": ("r", "r")}
    for nm, (s, t) in pairs.items():
        for nk in NORMS:
            for sn, ms in sl.items():
                k = f"{nm}@{nk}|{sn}"
                out[k] = {"aligned": bs(lambda i: stats(i, s, nk, t, ms)[0]), "excess": bs(lambda i: stats(i, s, nk, t, ms)[1]),
                          "net_vs_max_rnd": bs(lambda i: stats(i, s, nk, t, ms)[2]), "rnd_band": float(stats(full, s, nk, t, ms)[3])}  # fmt: skip
    # preregistered verdicts (own dose; mean over m > l)
    f, r = out["fwd@nh|mean_over_m"], out["rev@nr|mean_over_m"]
    out["T1_forward"] = "PRESENT" if f["excess"][1] > 0 and f["excess"][0] > f["rnd_band"] else "NOT_DETECTED"
    e, band = r["excess"], r["rnd_band"]
    out["T2_reverse"] = ("POSITIVE" if e[1] > 0 and e[0] > band else "NEGATIVE" if e[2] < 0 and -e[0] > band
                         else "NEGLIGIBLE" if -DELTA <= e[1] and e[2] <= DELTA else "UNRESOLVED")  # fmt: skip
    t3 = {}
    for nk in NORMS:
        def diff(i, nk=nk):
            return stats(i, "hL", nk, "r", Ms)[1] - abs(stats(i, "r", nk, "hL", Ms)[1])

        t3[nk] = bs(diff)
    out["T3_diff_equal_norm"] = t3
    out["T3_asymmetry"] = ("ASYMMETRIC" if all(v[1] > 0 for v in t3.values()) else "REVERSED" if all(v[2] < 0 for v in t3.values())
                           else "MIXED")  # fmt: skip
    # descriptive: per cell and per source (WJB / WGM where present) curves
    rows = []
    for nm, (s, t) in pairs.items():
        for nk in NORMS:
            band = np.max([np.abs(A[(f"rnd{j}", nk, t)][cells == c].mean(0)) for j in (1, 2, 3) for c in CELLS], 0)
            for c in CELLS:
                mu = A[(s, nk, t)][cells == c].mean(0)
                rows += [{"model": SPEC.key, "pair": nm, "norm": nk, "cell": c, "m": int(m), "aligned_sd": float(mu[m]),
                          "rnd_band": float(band[m])} for m in Ms]  # fmt: skip
    pd.DataFrame(rows).to_csv(fo / "transfer.csv", index=False)
    out["by_source_mean_over_m"] = {f"{nm}@{nk}|{src}": float(A[(s, nk, t)][p.source.to_numpy() == src][:, Ms].mean())
                                    for nm, (s, t) in pairs.items() for nk in NORMS for src in p.source.unique()}  # fmt: skip
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "by_source_mean_over_m"}, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep", "gen", "score"), required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"prep": phase_prep, "gen": lambda: phase_gen(a.smoke), "score": lambda: phase_score(a.smoke)}[a.phase]()
