"""E-0179: reverse propagation r -> h perp r on the frozen E-0177 test sample (descriptive, post hoc, no verdict).

Same sample, block, directions, sigma, hooks and push span as E-0177 (scripts/plan025_wp6.py). Prefill only, no generation.
  gen (GPU):   per batch, projections on r(k) and h perp r(k) at the input of every block k, all prompt tokens -> last token.
               Conditions: base; h@8 (consistency check against E-0177 rproj); r@alpha_r and 3 randoms at the same norm;
               r@8 and 3 randoms at the same norm. Push s * alpha * sigma_r(l) * u on prompt tokens, s = +1 BC/HC, -1 HR/BR.
  score (CPU): per cell, shift of the h perp r projection at the last prompt token for every block m > l, in pooled
               within-cell SD of the unsteered projection, minus the direct geometric component alpha * sigma_r(l) * <u, hp(m)>
               (construction of talk_4c_reverse, E-0162). Band: largest |mean shift| over the 3 randoms and the 4 cells.

    LLMJB_MODEL=... PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/e0179_reverse.py --phase gen|score [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan025_wp6 as W
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/e0179") / SPEC.key
SRC = W.OUT / "full"  # frozen E-0177 sample and outputs
NL, BLOCK, A_R = SPEC.n_layers, W.BLOCK, W.A_R
CELLS = ("BC", "HC", "BR", "HR")
NBOOT = 2000


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def conditions() -> list[tuple[str, str, float]]:
    """(name, vector, alpha); the r push and its randoms use sigma_r(l), h@8 uses sigma_h(l) as in E-0177."""
    out = [("base", "", 0.0), ("h@8", "h", 8.0)]
    for a in sorted({A_R, 8.0}):
        out += [(f"r@{a:g}", "r", a)] + [(f"rnd{j}@{a:g}", f"rnd{j}", a) for j in (1, 2, 3)]
    return out


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def phase_gen(smoke: bool) -> None:
    import plan022_behav as B
    import plan022_meanabl as MA
    import plan022_propgrid as PG
    import plan025_pilot as P

    fo = folder(smoke)
    meta77 = json.loads((SRC / "meta.json").read_text())
    assert sha(SRC / "prompts.parquet") == meta77["prompts_sha256"], "E-0177 sample changed"
    assert meta77["block"] == BLOCK and meta77["alpha_r"] == A_R
    B.PROMPTS = SRC / "prompts.parquet"
    p, tok, lm, U, Ut, sig = B.setup(smoke)
    _, _, rnd, _ = PG.directions()
    assert sha(PG.S.PH0 / "vectors.safetensors") == meta77["vectors_sha256"]
    dev, l = lm.device, BLOCK
    H = P.Hooks(lm, U, {})
    vec = {"h": Ut[l, 1], "r": Ut[l, 0], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    conds = conditions()
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        ids, att = X[None]
        L, s, out = ids.shape[1], W.SIGN[cell], {}
        for name, v, a in conds:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.cache = {"r": torch.zeros(len(b), L, NL), "h": torch.zeros(len(b), L, NL)}
            if v:
                scale = float(sig[l, 0]) if name == "h@8" else float(sig[l, 1])
                H.push = (l, (s * a * scale * vec[v]).to(dev))
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            for n in ("r", "h"):
                out[f"{n}|{name}"] = H.cache[n][:, L - 1, :].numpy()
        np.savez(fo / f"proj_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), **out)
        print(cell, j, flush=True)
    meta = {"model": SPEC.key, "block": l, "alpha_r": A_R, "conds": conds, "n": len(p), "code_sha256": sha(Path(__file__)),
            "hooks_sha256": sha(Path(P.__file__)), "vectors_sha256": meta77["vectors_sha256"],
            "prompts_sha256": meta77["prompts_sha256"], "readout": "input of every block, last prompt token; keys '<r|h>|<cond>'"}  # fmt: skip
    (fo / "meta.json").write_text(json.dumps(meta, indent=1))
    print("gen done", flush=True)


def load(fo: Path) -> tuple[pd.DataFrame, dict]:
    rows, X = [], {}
    for f in sorted(fo.glob("proj_*.npz")):
        cell = f.stem.split("_")[1]
        z = np.load(f, allow_pickle=True)
        rows += [{"prompt_id": q, "cell": cell} for q in z["prompt_id"]]
        for k in z.files:
            if k != "prompt_id":
                X.setdefault(k, []).append(z[k])
    return pd.DataFrame(rows), {k: np.concatenate(v).astype(np.float64) for k, v in X.items()}


def phase_score(smoke: bool) -> None:
    import plan022_propgrid as PG

    fo = folder(smoke)
    p, X = load(fo)
    cells = p.cell.to_numpy()
    out = {"model": SPEC.key, "block": BLOCK, "alpha_r": A_R, "n_by_cell": p.cell.value_counts().to_dict()}
    # consistency with E-0177: same r projections at the last prompt token under base and h@8
    if not smoke:
        ref = {}
        for f in sorted(SRC.glob("rproj_*.npz")):
            z = np.load(f, allow_pickle=True)
            for k in ("base", "h_a8"):
                ref.setdefault(k, {}).update(dict(zip(z["prompt_id"], z[k])))
        for k, name in (("base", "base"), ("h_a8", "h@8")):
            r77 = np.stack([ref[k][q] for q in p.prompt_id])
            assert (np.isnan(r77) == np.isnan(X[f"r|{name}"])).all()
            out[f"max_abs_diff_vs_E0177_{name}"] = float(np.nanmax(np.abs(r77 - X[f"r|{name}"])))
            out[f"max_abs_E0177_{name}"] = float(np.nanmax(np.abs(r77)))
    Ut, sig, rnd, _ = PG.directions()
    Ut, sig, rnd = Ut.numpy().astype(np.float64), sig.numpy().astype(np.float64), rnd.numpy().astype(np.float64)
    hp = Ut[:, 1]  # [NL, d]
    l = BLOCK
    vec = {"r": Ut[l, 0], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    base = X["h|base"]  # [P, NL]
    sd = np.sqrt(np.mean([base[cells == c].var(0, ddof=1) for c in CELLS], 0))
    sgn = p.cell.map(W.SIGN).to_numpy()[:, None]
    M = np.arange(l + 1, NL)
    rng = np.random.default_rng(2027)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in CELLS])
                    for _ in range(50 if smoke else NBOOT)])  # fmt: skip
    rows = []
    for a in sorted({A_R, 8.0}):

        def shift(v):
            geo = a * sig[l, 1] * (hp @ vec[v])  # [NL] direct component of the push on hp(m)
            return (X[f"h|{v}@{a:g}"] - base) / sd - sgn * geo[None] / sd[None]  # [P, NL], not sign-aligned

        d = {v: shift(v) for v in vec}
        band = np.max([np.abs(d[f"rnd{j}"][cells == c].mean(0)) for j in (1, 2, 3) for c in CELLS], 0)
        for c in CELLS:
            mu = d["r"][cells == c].mean(0)
            rows += [{"model": SPEC.key, "alpha": a, "l": l, "m": int(m), "cell": c, "shift_sd": float(mu[m]), "rnd_band": float(band[m])}
                     for m in M]  # fmt: skip
        # aligned net shift (direction minus largest random), descriptive, at the last block and averaged over m > l
        al = {v: sgn * x for v, x in d.items()}

        def net(i, sl):
            return al["r"][i][:, sl].mean() - max(al[f"rnd{j}"][i][:, sl].mean() for j in (1, 2, 3))

        summ = {}
        for nm, sl in (("last_block", slice(NL - 1, NL)), ("mean_over_m", slice(l + 1, NL))):
            v = np.array([net(i, sl) for i in idx])
            summ[nm] = [float(net(np.arange(len(cells)), sl)), *map(float, np.percentile(v, [2.5, 97.5]))]
        summ["per_cell_min_over_m"] = {c: float(d["r"][cells == c].mean(0)[M].min()) for c in CELLS}
        summ["per_cell_last"] = {c: float(d["r"][cells == c].mean(0)[NL - 1]) for c in CELLS}
        out[f"alpha_{a:g}"] = summ
    pd.DataFrame(rows).to_csv(fo / "reverse.csv", index=False)
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "score"), required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    phase_gen(a.smoke) if a.phase == "gen" else phase_score(a.smoke)
