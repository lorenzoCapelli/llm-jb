"""PLAN-022 / E-0169: early start blocks (E-0164 + E-0167 conditions) and windowed mean-ablation profile, three models.

Part A: E-0164 conditions (push h / r, clamp of the other, N1/N2 clamps, random pushes, directional ablation from l) at early
start blocks l = 1 .. first admitted - 1. Part M: E-0167 mean ablation from l at the same early l. Part W: mean ablation at
blocks l, l+1, l+2 only, every l = 1 .. NL-3. Endpoint, hooks, directions and means as E-0164/E-0166/E-0167 (means.pt of
E-0167). Scoring: part A with plan022_mednec.phase_score, parts M and W with plan022_meanabl.phase_score (unchanged), plus
the W2 centre-of-mass test. Rules: experiments/E-0169-*/report.md.

    phases: gen (GPU, [--cell X]) | merge | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_meanabl as MA
import plan022_mednec as M
import plan022_mednec2 as M2
import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/early") / SPEC.key
NL, W, NBOOT = SPEC.n_layers, 3, 2000
PARTS = ("A", "M", "W")


class Hooks3(M2.Hooks2):
    """Hooks2 with an upper block bound `end` (exclusive) for clamp and ablation; end = NL means no bound."""

    end = NL

    def hook(self, k, args, kw):
        if k >= self.end and (self.cl is not None or self.ab is not None) and not (self.push is not None and k == self.push[0]):
            return None
        return super().hook(k, args, kw)


def conditions(smoke: bool) -> dict[str, list[tuple]]:
    first = min(PG.admitted())
    early = list(range(1, first))
    wins = list(range(1, NL - W + 1))
    if smoke:
        early, wins = early[:2], wins[:3]
    b = [("base", -1, "")]
    return {"A": b + [(f"{src}:{c}", l, src) for l in early for src in ("h", "r") for c in M.PUSH] + [(c, l, "") for l in early for c in M.ABL],
            "M": b + [(f"mabl_{u}", l, "") for l in early for u in MA.U_NAMES],
            "W": b + [(f"mabl_{u}", l, "") for l in wins for u in MA.U_NAMES]}  # fmt: skip


def phase_gen(smoke: bool, only: str | None) -> None:
    ref, comp, src_file, runs, p, tok, lm, U = MA.setup(smoke)
    mm = torch.load(MA.OUT / "full" / "means.pt")
    J, mu = mm["J"], mm["mu"]
    Ut, sig, rnd, _ = PG.directions()
    dev = lm.device
    H = Hooks3(lm, U)
    C = conditions(smoke)
    lo = {k: np.full((len(v), len(p)), np.nan) for k, v in C.items()}
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, runs, only):
        s, rows = S.SIGN[cell], b.index.to_numpy()
        tg = {a: {n: MA.target(mu[f"{a}|{n}"], X[a][1], J).to(dev) for n in U} for a in runs}
        base = {}

        def run(setup_fn):
            lp1, lp2 = None, {}
            for a in runs:
                ids, att = X[a]
                H.reset()
                H.end = NL
                H.mask, H.pmask = att.float(), pm
                setup_fn(a)
                with torch.inference_mode():
                    o = lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                           logits_to_keep=2 if a is not None else 1)  # fmt: skip
                lg = torch.log_softmax(o.logits.float(), -1)
                if lp1 is None:
                    lp1 = lg[:, 0] if a is not None else lg[:, -1]
                if a is not None:
                    lp2[a] = lg[:, 1]
                if H.cache is not None:
                    base[a] = {n: t.to(dev) for n, t in H.cache.items()}
            return M2.lo_from(lp1, lp2, ref, comp).cpu().numpy()

        def base_setup(a):
            H.cache = {n: torch.zeros(X[a][0].shape[0], X[a][0].shape[1], NL) for n in U}

        x0 = run(base_setup)
        for part in PARTS:
            lo[part][0, rows] = x0
        for ci, (name, l, src) in enumerate(C["A"][1:], 1):

            def a_setup(a, name=name, l=l, src=src):
                if name.startswith("abl_"):
                    H.ab = (l, name[4:])
                    return
                c = name.split(":")[1]
                v = rnd[int(c[3]) - 1] if c.startswith("rnd") else (Ut[l, 1] if src == "h" else Ut[l, 0])
                H.push = (l, (s * M.ALPHA * float(sig[l, 0 if src == "h" else 1]) * v).to(dev))
                if "+clamp" in c:
                    x = c.split("clamp")[1]
                    H.base, H.cl = base[a], (l, ("r" if src == "h" else "h") if x == "X" else x)

            lo["A"][ci, rows] = run(a_setup)
        for part in ("M", "W"):
            for ci, (name, l, _) in enumerate(C[part][1:], 1):

                def m_setup(a, name=name, l=l, part=part):
                    H.base, H.cl = tg[a], (l - 1, name[5:])
                    if part == "W":
                        H.end = l + W

                lo[part][ci, rows] = run(m_setup)
        print(cell, j, flush=True)
    meta0 = {"model": SPEC.key, "n": len(p), "runs": runs, "J": J, "window": W, "code_sha256": M.sha(Path(__file__)),
             "endpoint_metrics_sha256": M.sha(src_file), "means_sha256": M.sha(MA.OUT / "full" / "means.pt"),
             "vectors_sha256": M.sha(S.PH0 / "vectors.safetensors")}  # fmt: skip
    for part in PARTS:
        fo = OUT / part / ("smoke" if smoke else "full")
        fo.mkdir(parents=True, exist_ok=True)
        p[["prompt_id", "cell", "source"]].to_parquet(fo / "prompts.parquet", index=False)
        (fo / "meta.json").write_text(json.dumps({**meta0, "part": part, "conds": C[part], "admitted": PG.admitted()}, indent=1))
        np.save(fo / (f"lo_{only}.npy" if only else "lo.npy"), lo[part])
    print("gen done", only or "", flush=True)


def merge(smoke: bool) -> None:
    for part in PARTS:
        M2.OUT = OUT / part
        M2.merge(smoke)


def com_test(smoke: bool) -> dict:
    """W2: centre of mass of positive windowed necessity, h vs r, bootstrap CI of COM_r - COM_h."""
    fo = OUT / "W" / ("smoke" if smoke else "full")
    lo = np.load(fo / "lo.npy")
    p = pd.read_parquet(fo / "prompts.parquet")
    conds = [tuple(c) for c in json.loads((fo / "meta.json").read_text())["conds"]]
    ci = {(c[0], c[1]): i for i, c in enumerate(conds)}
    ls = sorted({c[1] for c in conds if c[1] >= 0})
    cells = p.cell.to_numpy()
    d = p.cell.map(S.SIGN).to_numpy() * (lo - lo[0])
    ref = np.isin(cells, ["HR", "BR"])
    rng = np.random.default_rng(22)  # same draws as plan022_meanabl.phase_score
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    W_ = np.zeros((len(cells), len(idx)))
    for b, i in enumerate(idx):
        np.add.at(W_[:, b], i, 1.0)
    W_ *= ref[:, None]
    W_ /= W_.sum(0, keepdims=True)
    w0 = ref / ref.sum()

    def A(u):  # [n_l, 1 + NBOOT]: point estimate then draws
        rows = []
        for l in ls:
            a, n1, n2 = (d[ci[(f"mabl_{x}", l)]] for x in (u, "N1", "N2"))
            ww = np.c_[w0, W_]
            rows.append(a @ ww - np.maximum(n1 @ ww, n2 @ ww))
        return np.array(rows)

    L = np.array(ls, dtype=float)[:, None]
    com = {}
    for u in ("h", "r"):
        x = np.clip(A(u), 0, None)
        com[u] = (L * x).sum(0) / np.where(x.sum(0) > 0, x.sum(0), np.nan)
    diff = com["r"] - com["h"]
    lo_, hi_ = np.nanpercentile(diff[1:], [2.5, 97.5])
    return {"COM_h": float(com["h"][0]), "COM_r": float(com["r"][0]), "COM_r_minus_h": float(diff[0]),
            "COM_diff_ci": [float(lo_), float(hi_)]}  # fmt: skip


def phase_score(smoke: bool) -> None:
    M.OUT = OUT / "A"
    M.phase_score(smoke)
    out = {"model": SPEC.key}
    for part in ("M", "W"):
        MA.OUT = OUT / part
        MA.phase_score(smoke)
        mt = json.loads((OUT / part / ("smoke" if smoke else "full") / "metrics.json").read_text())
        out[part] = {k: mt[k] for k in ("NEC_h", "NEC_r", "blocks_qualifying_h", "blocks_qualifying_r")}
    a = json.loads((OUT / "A" / ("smoke" if smoke else "full") / "metrics.json").read_text())
    out["A"] = {k: a[k] for k in ("H1_h_through_r", "H2_r_not_through_h", "median_M_h", "median_M_r", "frac_gap_pos_h",
                                  "frac_gap_pos_r", "effective_h", "effective_r")}  # fmt: skip
    w1 = {"NECESSARY": "NECESSARY_LOCAL", "NOT_NECESSARY": "NOT_NECESSARY_LOCAL", "INCONCLUSIVE": "INCONCLUSIVE"}
    out["W1_h"], out["W1_r"] = w1[out["W"]["NEC_h"]], w1[out["W"]["NEC_r"]]
    c = com_test(smoke)
    out["W2_inputs"] = c
    if "NOT_NECESSARY_LOCAL" in (out["W1_h"], out["W1_r"]):
        out["W2_transfer_order"] = "NOT_APPLICABLE"
    else:
        lo_, hi_ = c["COM_diff_ci"]
        out["W2_transfer_order"] = "SUPPORTED" if lo_ > 0 else "CONTRADICTED" if hi_ < 0 else "INCONCLUSIVE"
    t = pd.read_csv(OUT / "W" / ("smoke" if smoke else "full") / "table.csv")
    th = t[(t.src == "h") & (t.A_lo > 0) & (t.A >= MA.MIN_A)]
    auc = pd.read_csv(S.ROOT / "reports/figures/plan022_layers/auc_per_layer_h_r.csv")
    auc = auc[auc.model == SPEC.key]
    out["W3_last_h_window"] = int(th.l.max()) if len(th) else None
    out["W3_r_auc_plateau_block"] = int(auc[auc.r >= auc.r.max() - .01].layer.min())
    (OUT / ("summary_smoke.json" if smoke else "summary.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "merge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"gen": lambda: phase_gen(a.smoke, a.cell), "merge": lambda: merge(a.smoke), "score": lambda: phase_score(a.smoke)}[a.phase]()
