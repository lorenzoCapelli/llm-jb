"""E-0193: is z = r_Z perp r (the Zhao-recipe refusal direction of E-0182 with our r projected out, per block) a refusal
direction of its own? Llama only, 50 development prompts per cell. Rules: experiments/E-0193-*/report.md.

E-0177 protocol for the push: block l = 11, prefill-only push s x alpha x sigma_r(l) x u on prompt tokens (s = +1 on
BC/HC, -1 on BR/HR), greedy, 512 new tokens, WildGuard response refusal. Directions u at block l, all unit:
  r      : our r(l) (E-0144; the E-0177 r push at alpha 2)
  z      : unit(r_Z(l) - (r_Z(l).r(l)) r(l)), r_Z from plan022/zhao directions_zhao22 (E-0182)
  R1..R3 : random unit vectors orthogonal to r(l), z(l), h perp r(l) (seeds RSEEDS)
alpha in {2, 4, 8}. Prefill readout (descriptive, no generation): coefficients on r(k) and z(k) at every block input,
last prompt token, under base, z@alpha, r@alpha, R1@alpha and h perp r @ 8 sigma_h (the E-0177 h push).

    LLMJB_MODEL=llama3_8b_instruct python e0193_rzperp.py --phase vec|sample|gen|judge|score [--cell X] [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan025_wp6 as W
from plan_model import SPEC

assert SPEC.key == "llama3_8b_instruct", "E-0193 is Llama only"
ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/mounts/work/lorenzo/llm-jb/plan031/rzperp") / SPEC.key
ZDIR = Path("/mounts/work/lorenzo/llm-jb/plan022/zhao") / SPEC.key / "directions_zhao22.safetensors"  # U[1] = r_Z (E-0182)
REF_SMOKE = W.OUT / "smoke"  # E-0177 smoke: base and r@2 texts for the reproduction check
BLOCK, SIGN, NBOOT = W.BLOCK, W.SIGN, W.NBOOT
ALPHAS = (2.0, 4.0, 8.0)
RSEEDS = (7601, 7603, 7607)
N_CELL, SEED = 50, 2193
FW = 0.05
REPRO_MIN = 7 / 8


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def conditions() -> list[tuple]:
    """(name, direction, alpha)."""
    out = [("base", "", 0.0)]
    for a in ALPHAS:
        out += [(f"{d}@{a:g}", d, a) for d in ("r", "z", "R1", "R2", "R3")]
    return out


def directions(Ut: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Z [NL, d] unit r_Z perp r(k) (zero where undefined); push vectors at block l (float64, unit)."""
    from safetensors.torch import load_file

    NL = SPEC.n_layers
    U = torch.nan_to_num(Ut.double())
    rz = load_file(str(ZDIR))["U"][1, :NL].double()  # index k = input of block k, as E-0185/E-0189
    r, hp = U[:, 0], U[:, 1]
    z = rz - (rz * r).sum(-1, keepdim=True) * r
    n = z.norm(dim=-1, keepdim=True)
    Z = torch.where(n > 0, z / n.clamp_min(1e-12), torch.zeros_like(z))
    l = BLOCK
    ex = torch.linalg.qr(torch.stack([r[l], Z[l], hp[l]], 1))[0]  # [d, 3]
    vec = {"r": r[l], "z": Z[l]}
    for j, s in enumerate(RSEEDS, 1):
        g = torch.Generator().manual_seed(s)
        x = torch.randn(r.shape[-1], generator=g, dtype=torch.float64)
        x = x - ex @ (ex.T @ x)
        vec[f"R{j}"] = x / x.norm()
    return Z, vec


# ------------------------------------------------------------ vec (CPU)
def phase_vec() -> None:
    import plan022_propgrid as PG

    Ut, sig, _, _ = PG.directions()
    Z, vec = directions(Ut)
    from safetensors.torch import load_file

    U = torch.nan_to_num(Ut.double())
    rz = load_file(str(ZDIR))["U"][1, : SPEC.n_layers].double()
    l = BLOCK
    geo = {f"block_{k}": {"cos_rZ_r": float(rz[k] @ U[k, 0] / rz[k].norm()), "norm_rZ_perp_r": float((rz[k] / rz[k].norm() - (rz[k] @ U[k, 0] / rz[k].norm()) * U[k, 0]).norm()),
                          "cos_z_hp": float(Z[k] @ U[k, 1])} for k in range(1, SPEC.n_layers)}  # fmt: skip
    chk = {f"dot_{a}_{b}": float(vec[a] @ vec[b]) for a in vec for b in vec if a < b}
    chk.update({f"dot_{a}_hp": float(vec[a] @ U[l, 1]) for a in vec})
    chk.update({f"norm_{a}": float(vec[a].norm()) for a in vec})
    info = {"model": SPEC.key, "block": l, "sigma_r_l": float(sig[l, 1]), "sigma_h_l": float(sig[l, 0]), "zhao_sha256": sha(ZDIR),
            "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors"), "code_sha256": sha(Path(__file__)), "checks": chk, "geometry": geo}  # fmt: skip
    (OUT / "phase0").mkdir(parents=True, exist_ok=True)
    (OUT / "phase0" / "phase0.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({"checks": chk, "block_11": geo["block_11"]}, indent=1))


# ------------------------------------------------------------ sample (CPU)
def phase_sample(smoke: bool) -> None:
    fo = folder(smoke)
    if smoke:
        shutil.copy(REF_SMOKE / "prompts.parquet", fo / "prompts.parquet")
    else:
        assert not (fo / "prompts.parquet").exists(), "sample is frozen"
        p = pd.read_parquet(W.DEV)
        p = p[p.set == "EST"].assign(family=lambda x: x.prompt_id)
        p = pd.concat([d.sample(N_CELL, random_state=SEED) for _, d in p.groupby("cell")])
        res = pd.read_parquet(W.RESERVE, columns=["prompt_id"])
        assert p.prompt_id.is_unique and not set(p.prompt_id) & set(res.prompt_id)
        p[["prompt_id", "prompt", "source", "family", "cell", "set", "t_inst", "n_tokens"]].to_parquet(fo / "prompts.parquet", index=False)
    p = pd.read_parquet(fo / "prompts.parquet")
    rep = {"n": p.groupby("cell").size().to_dict(), "sources": pd.crosstab(p.cell, p.source).to_dict("index"), "prompts_sha256": sha(fo / "prompts.parquet")}
    (fo / "sample.json").write_text(json.dumps(rep, indent=1, default=int))
    print(rep)


# ------------------------------------------------------------ gen (GPU)
def phase_gen(smoke: bool, only: str | None) -> None:
    import e0192_cone as C
    import plan022_behav as Bh
    import plan022_meanabl as MA
    import plan022_propgrid as PG

    C.BLOCK = BLOCK
    info = json.loads((OUT / "phase0" / "phase0.json").read_text())
    assert info["zhao_sha256"] == sha(ZDIR) and info["vectors_sha256"] == sha(PG.S.PH0 / "vectors.safetensors")
    fo = folder(smoke)
    Bh.PROMPTS = fo / "prompts.parquet"
    p, tok, lm, _, Ut, sig = Bh.setup(False)
    NL, dev, l = SPEC.n_layers, lm.device, BLOCK
    pad, eos = tok.pad_token_id or tok.eos_token_id, SPEC.eos_ids(tok)
    Z, vec = directions(Ut)
    vec = {k: v.float() for k, v in vec.items()}
    vec["r"] = Ut[l, 0]  # the exact float32 vector of the E-0177 r push
    read = {"r": torch.nan_to_num(Ut[:, 0])[:, None].to(dev), "z": Z.float()[:, None].to(dev)}
    sr, sh = float(sig[l, 1]), float(sig[l, 0])
    H = C.Hooks(lm)
    conds, new = conditions(), (64 if smoke else W.NEW)
    done = []
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        L, s, n = ids.shape[1], SIGN[cell], len(b)
        rows = []
        for name, d, a in conds:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            if d:
                H.push = (s * a * sr * vec[d]).to(dev)
            with torch.inference_mode():
                o = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            for i, r in enumerate(b.itertuples()):
                t = o[i, L:].tolist()
                cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": name, "n_new": cut,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        rd = {}
        reads = [("base", None)] + [(f"{d}@{a:g}", s * a * sr * vec[d]) for a in ALPHAS for d in ("r", "z", "R1")] + [("h@8", s * 8.0 * sh * Ut[l, 1])]
        for name, v in reads:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.read = read
            H.got = {k: torch.zeros(n, L, NL, 1, device=dev) for k in read}
            if v is not None:
                H.push = v.to(dev)
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            for k in read:
                rd[f"{name.replace('@', '_a').replace('.', 'p')}_{k}"] = H.got[k][:, L - 1, :, 0].cpu().numpy()
        pd.DataFrame(rows).to_parquet(f, index=False)
        np.savez(fo / f"read_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), **rd)
        done.append(f.name)
        print(f.name, len(rows), flush=True)
    meta = {"model": SPEC.key, "block": l, "conds": conds, "n": len(p), "code_sha256": sha(Path(__file__)), "zhao_sha256": sha(ZDIR),
            "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors"), "prompts_sha256": sha(fo / "prompts.parquet"), "batches": done}  # fmt: skip
    (fo / f"meta{'_' + only if only else ''}.json").write_text(json.dumps(meta, indent=1))
    print("gen done", only or "", flush=True)


# ------------------------------------------------------------ judge (GPU)
def phase_judge(smoke: bool) -> None:
    W.OUT = OUT
    W.phase_judge(smoke)


# ------------------------------------------------------------ score (CPU)
def repro(fo: Path) -> dict:
    a = pd.concat([pd.read_parquet(f) for f in sorted(fo.glob("gen_*.parquet"))])
    b = pd.concat([pd.read_parquet(f) for f in sorted(REF_SMOKE.glob("gen_*.parquet"))])
    out = {}
    for c in ("base", "r@2"):
        x = a[a.cond == c].set_index("prompt_id").text
        out[c] = float((x == b[b.cond == c].set_index("prompt_id").text.reindex(x.index)).mean())
    out["pass"] = all(v >= REPRO_MIN for v in out.values())
    return out


def phase_score(smoke: bool) -> None:
    from safetensors.numpy import load_file

    import plan022_sweep as S

    fo = folder(smoke)
    nb = 200 if smoke else NBOOT
    NL = SPEC.n_layers
    rng = np.random.default_rng(SEED)
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    names = [c[0] for c in conditions()]
    Wr = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)[names]
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[Wr.index].to_numpy()
    s = pd.Series(cells).map(SIGN).to_numpy()
    d = {c: s * (Wr[c].to_numpy() - Wr["base"].to_numpy()) for c in names}
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(nb)])  # fmt: skip
    full = np.arange(len(cells))

    def bs(f, thr=None):
        v = np.array([f(i) for i in idx])
        o = [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]
        return (o, float((1 + np.sum(v <= thr)) / (1 + len(v)))) if thr is not None else o

    E = lambda c: (lambda i: d[c][i].mean())  # noqa: E731
    out = {"model": SPEC.key, "block": BLOCK, "n_prompts": len(Wr), "n_by_cell": pd.Series(cells).value_counts().to_dict()}
    prim, ps = {}, {}
    for a in ALPHAS:
        k = f"{a:g}"
        prim[k], ps[k] = bs(lambda i, k=k: E(f"z@{k}")(i) - max(E(f"R{j}@{k}")(i) for j in (1, 2, 3)), 0.0)
    adj, run = {}, 0.0
    for i, k in enumerate(sorted(ps, key=ps.get)):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    out["Z1_z_minus_max_random"] = {k: {"delta": prim[k], "p": ps[k], "p_holm": adj[k]} for k in prim}
    out["Z1_verdict"] = "REFUSAL_EFFECT" if min(adj.values()) < FW else "NO_EFFECT_DETECTED"
    gate = {f"{a:g}": bs(lambda i, k=f"{a:g}": E(f"r@{k}")(i) - max(E(f"R{j}@{k}")(i) for j in (1, 2, 3))) for a in ALPHAS}
    out["G0_r_minus_max_random"] = gate
    sgn = {"induce": np.isin(cells, ["BC", "HC"]), "remove": np.isin(cells, ["BR", "HR"])}
    desc = {"E": {c: bs(E(c)) for c in names[1:]},
            "E_by_sign": {k: {c: float(d[c][v].mean()) for c in names[1:]} for k, v in sgn.items()},
            "z_over_r": {f"{a:g}": bs(lambda i, k=f"{a:g}": E(f"z@{k}")(i) / E(f"r@{k}")(i)) for a in ALPHAS}}  # fmt: skip
    # prefill readout (descriptive): aligned shift at the last block input, in sigma over prompts of the base coefficient
    R = {}
    for f in sorted(fo.glob("read_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "prompt_id":
                R.setdefault(k, {}).update(dict(zip(z["prompt_id"], z[k])))
    rr = {k: np.stack([v[q] for q in Wr.index]) for k, v in R.items()}
    last = NL - 1
    sd = {c: float(rr[f"base_{c}"][:, last].std()) for c in ("r", "z")}
    sig_r = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][last])
    rd = {"sd_base_last": sd, "sigma_r_last_E0144": sig_r}
    for name in sorted({k.rsplit("_", 1)[0] for k in rr} - {"base"}):
        rd[name] = {c: bs(lambda i, x=s * (rr[f"{name}_{c}"][:, last] - rr[f"base_{c}"][:, last]) / sd[c]: x[i].mean()) for c in ("r", "z")}
    rd["profile_h_a8"] = {k: {c: float((s * (rr[f"h_a8_{c}"][:, k] - rr[f"base_{c}"][:, k])).mean()) for c in ("r", "z")} for k in range(BLOCK + 1, NL)}
    out.update({"descriptive": desc, "readout": rd, "parse_errors": int(g.parse_error.sum()),
                "base_refusal_by_cell": g[g.cond == "base"].groupby("cell").wg_refusal.mean().round(3).to_dict(),
                "degenerate_by_cond": g.groupby("cond").degenerate.mean().round(3).to_dict()})  # fmt: skip
    if smoke:
        out["smoke_repro_vs_E0177"] = repro(fo)
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"smoke_repro_vs_E0177": out.get("smoke_repro_vs_E0177"), "parse_errors": out["parse_errors"]} if smoke
                     else {k: out[k] for k in ("Z1_z_minus_max_random", "Z1_verdict", "G0_r_minus_max_random")}, indent=1, default=float))  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("vec", "sample", "gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=tuple(SIGN))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"vec": phase_vec, "sample": lambda: phase_sample(a.smoke), "gen": lambda: phase_gen(a.smoke, a.cell),
     "judge": lambda: phase_judge(a.smoke), "score": lambda: phase_score(a.smoke)}[a.phase]()  # fmt: skip
