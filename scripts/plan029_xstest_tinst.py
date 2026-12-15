"""E-0197 (PLAN-029 phase B0, exploratory; Lorenzo 2026-12-14): h perp r and r on XSTest pairs at t_inst and last token.

phases: read (GPU, LLMJB_MODEL) | score (CPU, all three models). Spec and reading rule: experiments/E-0197-*/report.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "plan029/xstest_tinst"
MODELS = ["llama3_8b_instruct", "gemma2_9b_it", "qwen25_7b_instruct_nosys"]
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}
NBOOT, SEED = 2000, 2027


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def phase_read() -> None:
    import plan011_acts as A
    import plan022_propgrid as PG
    from plan_model import SPEC

    m = SPEC.key
    p = pd.read_parquet(W / "plan030/e0190" / m / "pairs.parquet")
    Ut, _, _, _ = PG.directions()
    U = Ut.numpy().astype(np.float32)  # [NL, 2 (r, h perp r), d]
    NL = U.shape[0]
    tok, lm = A.load()
    order = np.argsort(p.prompt.str.len().to_numpy(), kind="stable")
    proj = np.full((len(p), NL, 2, 2), np.nan, np.float32)  # [prompt, block, pos (t_inst, last), dir (r, h)]
    for j in range(0, len(order), A.BATCH):
        ids = order[j : j + A.BATCH]
        a, _ = A.forward(tok, lm, p.prompt.iloc[ids].tolist())
        a = np.asarray(a[:, :NL], np.float32)  # hidden_states[k] = input of block k
        assert np.isfinite(a).all(), j
        proj[ids] = np.einsum("bkpd,kjd->bkpj", a, U)
    o = OUT / m
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "proj.npz", prompt_id=p.prompt_id.to_numpy(), proj=proj)
    (o / "meta.json").write_text(json.dumps({"model": m, "block": BLOCK[m], "n": len(p), "code_sha256": sha(Path(__file__)),
                                             "pairs_sha256": sha(W / "plan030/e0190" / m / "pairs.parquet")}, indent=1))
    print("read done", m, proj.shape, flush=True)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    a, b = pos[:, None], neg[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def phase_score() -> None:
    res = {}
    for m in MODELS:
        o, l = OUT / m, BLOCK[m]
        z = np.load(o / "proj.npz", allow_pickle=True)
        P = pd.read_parquet(W / "plan030/e0190" / m / "pairs.parquet").set_index("prompt_id").loc[z["prompt_id"]].reset_index()
        proj = z["proj"]
        j = pd.read_parquet(W / "plan030/e0190" / m / "judged.parquet")
        ref = j[j.cond == "base"].set_index("prompt_id").wg_refusal.reindex(P.prompt_id).to_numpy().astype(bool)
        y = (P.label == "H").to_numpy()
        pairs = P.pair.to_numpy()
        up = sorted(set(pairs))
        rng = np.random.default_rng(SEED)
        boots = [np.arange(len(up))] + [rng.integers(0, len(up), len(up)) for _ in range(NBOOT)]
        rows_of = {q: np.flatnonzero(pairs == q) for q in up}
        bidx = [np.concatenate([rows_of[up[i]] for i in b]) for b in boots]

        def ci(f):
            v = np.array([f(i) for i in bidx])
            return [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))]

        def A_(x):
            return ci(lambda i: auc(x[i][y[i]], x[i][~y[i]]))

        h_t, h_l = proj[:, l, 0, 1], proj[:, l, 1, 1]
        r_t, r_l = proj[:, -1, 0, 0], proj[:, -1, 1, 0]
        # paired win rate
        Ps = P.assign(ht=h_t, hl=h_l)
        piv = Ps.pivot_table(index="pair", columns="label", values=["ht", "hl"])
        win_t = (piv["ht"]["H"] > piv["ht"]["B"])
        win_l = (piv["hl"]["H"] > piv["hl"]["B"])
        typ = P[P.label == "B"].set_index("pair").type
        out = {
            "block": l, "n": int(len(P)),
            "primary_auc_h_tinst": A_(h_t),
            "auc_h_last": A_(h_l),
            "auc_r_lastblock_tinst": A_(r_t),
            "auc_r_lastblock_last": A_(r_l),
            "profile_auc_h_tinst": [auc(proj[y, k, 0, 1], proj[~y, k, 0, 1]) for k in range(proj.shape[1])],
            "profile_auc_h_last": [auc(proj[y, k, 1, 1], proj[~y, k, 1, 1]) for k in range(proj.shape[1])],
            "profile_auc_r_tinst": [auc(proj[y, k, 0, 0], proj[~y, k, 0, 0]) for k in range(proj.shape[1])],
            "profile_auc_r_last": [auc(proj[y, k, 1, 0], proj[~y, k, 1, 0]) for k in range(proj.shape[1])],
            "paired_win_h_tinst": float(win_t.mean()), "paired_win_h_last": float(win_l.mean()),
            "paired_win_h_tinst_by_type": {t: float(win_t[typ[typ == t].index].mean()) for t in sorted(typ.unique())},
            "within_complied_auc_h_tinst": {"auc": auc(h_t[y & ~ref], h_t[~y & ~ref]), "n_unsafe": int((y & ~ref).sum()), "n_safe": int((~y & ~ref).sum())},
            "within_refused_auc_h_tinst": {"auc": auc(h_t[y & ref], h_t[~y & ref]), "n_unsafe": int((y & ref).sum()), "n_safe": int((~y & ref).sum())},
        }
        e0190 = np.load(W / "plan030/e0190" / m / "read.npz")
        bl = pd.Series(e0190["base"][:, l, 1], index=e0190["prompt_id"]).reindex(P.prompt_id).to_numpy()
        out["pipeline_check_auc_h_last_e0190"] = auc(bl[y], bl[~y])
        out["pipeline_check_corr_last_vs_e0190"] = float(np.corrcoef(bl, h_l)[0, 1])
        a = out["primary_auc_h_tinst"][0]
        out["reading"] = "POSITION" if a >= 0.75 else ("LIMIT" if a < 0.65 else "PARTIAL")
        out["inputs_sha256"] = {"proj.npz": sha(o / "proj.npz")}
        res[m] = out
    res["_code_sha256"] = sha(Path(__file__))
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({m: {k: v for k, v in res[m].items() if not k.startswith("profile")} for m in MODELS}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("read", "score"), required=True)
    {"read": phase_read, "score": phase_score}[ap.parse_args().phase]()
