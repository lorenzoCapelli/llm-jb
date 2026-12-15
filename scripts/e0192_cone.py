"""E-0192: does the 2D refusal cone of Wollschlaeger et al. (RDO, authors' code, Llama-3-8B-Instruct, report 06 of
2026-10-05) carry the part of the h perp r effect that the r clamp leaves? Llama only, development prompts.
Rules: experiments/E-0192-*/report.md.

Everything is the E-0177 protocol (block l = 11, prefill-only push s * 8 * sigma_h * h perp r(l) on prompt tokens, greedy,
512 new tokens, WildGuard response refusal) except the clamped subspace. A clamp resets the projection of the residual
input of every block k > l (prompt tokens) on an orthonormal basis B_k to its unsteered value, as the E-0177 r clamp does:
  r    : B_k = r(k)                                  (1 dim; E-0177 clamp)
  cone : B_k = (b1, b2), RDO cone basis, same at every block (2 dims)
  rc   : B_k = orthonormal basis of span{r(k), b1, b2} (3 dims)
Each clamp has three controls that replay the clamp's own per-token, per-block correction coefficients along a random
orthonormal basis of the same dimension: r -> the E-0177 D1..D3 (orthogonal to r(k), h perp r(k)); cone, rc -> random
bases orthogonal to r(k), h perp r(k), b1, b2 (seeds KSEEDS).
Prefill readout (no generation), last prompt token, every block input: coefficients on r(k), b1, b2 under base, h@8 and
the 3 E-0177 random directions at the same norm.

    LLMJB_MODEL=llama3_8b_instruct python e0192_cone.py --phase vec|sample|gen|judge|score [--cell X] [--smoke]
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

assert SPEC.key == "llama3_8b_instruct", "E-0192 is Llama only"
ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/mounts/work/lorenzo/llm-jb/plan031/cone") / SPEC.key
CONE = ROOT / "artifacts/rdo/canonical/local_runs/dim_2/lowest_loss_vector.pt"
REF_SMOKE = W.OUT / "smoke"  # E-0177 smoke (development prompts): reproduction check of base / h@8 / r clamp / r D1
BLOCK, A_H, NBOOT, SIGN = W.BLOCK, W.A_H, W.NBOOT, W.SIGN
SEED = 2192
SUBS = {"r": 1, "cone": 2, "rc": 3}
KSEEDS = {"cone": (7401, 7403, 7407), "rc": (7501, 7503, 7507)}
NOADD = 0.10  # Q2: NO_DETECTABLE_ADD if the upper bound of F(rc) - F(r) is below this
REPRO_MIN = 7 / 8  # smoke: share of identical texts vs E-0177 smoke, per reproduced condition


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
    """(name, subspace, kind); a clamp precedes its controls (they replay its correction)."""
    out = [("base", "", ""), ("h@8", "", "")]
    for s in SUBS:
        out += [(f"h@8+{s}_clamp", s, "clamp")] + [(f"h@8+{s}_D{j}", s, f"D{j}") for j in (1, 2, 3)]
    return out


# ------------------------------------------------------------ bases
def bases(Ut: torch.Tensor) -> tuple[dict, dict]:
    """B[name] [NL, m, d] clamp bases; Q[(name, j)] [NL, m, d] control bases. float64, rows orthonormal (blocks >= 1)."""
    import plan026_revbehav as RB

    NL, d = Ut.shape[0], Ut.shape[-1]
    U = torch.nan_to_num(Ut.double())  # block 0 of E-0144 is all zero
    r, hp = U[:, 0], U[:, 1]
    C = torch.load(CONE).double()
    C = torch.linalg.qr(C.T)[0].T.contiguous()  # [2, d]; already orthonormal to 1e-9, QR keeps the span and the signs
    C = C * torch.sign((C * torch.load(CONE).double()).sum(-1, keepdim=True))
    cone = C.expand(NL, -1, -1).clone()
    rc = torch.linalg.qr(torch.cat([r[:, None], cone], 1).transpose(1, 2))[0].transpose(1, 2)
    B = {"r": r[:, None].clone(), "cone": cone, "rc": rc.contiguous()}
    Q = {}
    dv = RB.dvecs(Ut)
    for j in (1, 2, 3):
        Q[("r", j)] = torch.nan_to_num(dv[f"D{j}_r"].double())[:, None].clone()
    ex = torch.linalg.qr(torch.cat([r[:, None], hp[:, None], cone], 1).transpose(1, 2))[0]  # [NL, d, 4]
    for name, seeds in KSEEDS.items():
        m = SUBS[name]
        for j, s in enumerate(seeds, 1):
            g = torch.Generator().manual_seed(s)
            Z = torch.randn(d, m, generator=g, dtype=torch.float64).expand(NL, -1, -1).clone()
            Z = Z - ex @ (ex.transpose(1, 2) @ Z)
            Q[(name, j)] = torch.linalg.qr(Z)[0].transpose(1, 2).contiguous()
    return B, Q


def basis_checks(B: dict, Q: dict, Ut: torch.Tensor) -> dict:
    ks = list(range(BLOCK + 1, SPEC.n_layers))
    U = Ut.double()
    out = {}
    for n, M in {**{k: v for k, v in B.items()}, **{f"{a}_D{j}": v for (a, j), v in Q.items()}}.items():
        M = M[ks]
        out[f"orthonormal_err_{n}"] = float((M @ M.transpose(1, 2) - torch.eye(M.shape[1], dtype=M.dtype)).abs().max())
    for (a, j), M in Q.items():
        M = M[ks]
        out[f"ctrl_dot_hp_{a}_D{j}"] = float((M @ U[ks, 1][..., None]).abs().max())
        out[f"ctrl_dot_r_{a}_D{j}"] = float((M @ U[ks, 0][..., None]).abs().max())
        if a != "r":
            out[f"ctrl_dot_cone_{a}_D{j}"] = float((M @ B["cone"][ks].transpose(1, 2)).abs().max())
    return out


# ------------------------------------------------------------ hooks
def proj(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Coefficients of x on the rows of q, one matrix-vector product per row (the E-0177 hook's arithmetic)."""
    return torch.stack([x.float() @ q[i] for i in range(q.shape[0])], -1)


class Hooks:
    def __init__(self, lm):
        self.reset()
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def reset(self):
        self.push = self.clamp = self.replay = self.rec = self.read = None
        self.got, self.disp, self.err = {}, [0.0, 0.0], 0.0

    def hook(self, k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] == 1:  # decoding steps: prefill-only interventions, as E-0177
            return None
        new = x
        if self.read is not None:
            for n, M in self.read.items():
                self.got[n][:, :, k] = proj(x, M[k])
        if self.push is not None and k == BLOCK:
            new = new + (self.pmask[..., None] * self.push).to(x.dtype)
        if (self.clamp is not None or self.replay is not None) and k > BLOCK:
            if self.clamp is not None:
                M, base = self.clamp
                q = M[k]
                delta = self.mask[..., None] * (base[:, :, k] - proj(new, q))  # [b, L, m]
                if self.rec is not None:
                    self.rec[:, :, k] = delta
            else:
                M, rec = self.replay
                q, delta = M[k], rec[:, :, k]
            for i in range(q.shape[0]):  # same arithmetic as the E-0177 hook: bf16 product, one direction at a time
                new = new + delta[..., i, None].to(x.dtype) * q[i].to(x.dtype)
            if self.clamp is not None:
                res = self.mask[..., None] * (base[:, :, k] - proj(new, q))
                self.err = max(self.err, float(res.abs().max()))
            self.disp[0] += float(delta.norm(dim=-1).sum())
            self.disp[1] += float(self.mask.sum())
        if new is x:
            return None
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


# ------------------------------------------------------------ vec (CPU)
def phase_vec() -> None:
    import plan022_propgrid as PG

    Ut, sig, _, _ = PG.directions()
    B, Q = bases(Ut)
    U = torch.nan_to_num(Ut.double())
    C = B["cone"][0]
    geo = {f"block_{k}": {"cos_r_b1": float(U[k, 0] @ C[0]), "cos_r_b2": float(U[k, 0] @ C[1]),
                          "r_in_cone": float((C @ U[k, 0]).norm()), "hp_in_cone": float((C @ U[k, 1]).norm())}
           for k in range(1, SPEC.n_layers)}  # fmt: skip
    info = {"model": SPEC.key, "block": BLOCK, "cone_path": str(CONE.relative_to(ROOT)), "cone_sha256": sha(CONE),
            "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors"), "code_sha256": sha(Path(__file__)),
            "checks": basis_checks(B, Q, Ut), "geometry": geo}  # fmt: skip
    (OUT / "phase0").mkdir(parents=True, exist_ok=True)
    (OUT / "phase0" / "phase0.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({"checks": info["checks"], "block_11": geo["block_11"], "block_31": geo["block_31"]}, indent=1))


# ------------------------------------------------------------ sample (CPU)
def phase_sample(smoke: bool) -> None:
    fo = folder(smoke)
    if smoke:  # the E-0177 smoke prompts (development), so that base / h@8 / r clamp can be compared text by text
        shutil.copy(REF_SMOKE / "prompts.parquet", fo / "prompts.parquet")
    else:  # every development EST prompt of the E-0154 confirmation pool (100 per cell); never the test reserve
        assert not (fo / "prompts.parquet").exists(), "sample is frozen"
        p = pd.read_parquet(W.DEV)
        p = p[p.set == "EST"].assign(family=lambda x: x.prompt_id)
        assert p.prompt_id.is_unique and set(p.groupby("cell").size()) == {100}
        res = pd.read_parquet(W.RESERVE, columns=["prompt_id"])
        assert not set(p.prompt_id) & set(res.prompt_id)
        p[["prompt_id", "prompt", "source", "family", "cell", "set", "t_inst", "n_tokens"]].to_parquet(fo / "prompts.parquet", index=False)
    p = pd.read_parquet(fo / "prompts.parquet")
    rep = {"n": p.groupby("cell").size().to_dict(), "prompts_sha256": sha(fo / "prompts.parquet")}
    (fo / "sample.json").write_text(json.dumps(rep, indent=1, default=int))
    print(rep)


# ------------------------------------------------------------ gen (GPU)
def phase_gen(smoke: bool, only: str | None) -> None:
    import plan022_behav as Bh
    import plan022_meanabl as MA
    import plan022_propgrid as PG

    info = json.loads((OUT / "phase0" / "phase0.json").read_text())
    assert info["cone_sha256"] == sha(CONE) and info["vectors_sha256"] == sha(PG.S.PH0 / "vectors.safetensors")
    fo = folder(smoke)
    Bh.PROMPTS = fo / "prompts.parquet"
    p, tok, lm, _, Ut, sig = Bh.setup(False)
    _, _, rnd, _ = PG.directions()
    NL, dev, l = SPEC.n_layers, lm.device, BLOCK
    pad, eos = tok.pad_token_id or tok.eos_token_id, SPEC.eos_ids(tok)
    B, Q = bases(Ut)
    B = {k: v.float().to(dev) for k, v in B.items()}
    Q = {k: v.float().to(dev) for k, v in Q.items()}
    H = Hooks(lm)
    conds, new = conditions(), (64 if smoke else W.NEW)
    vec = {"h": Ut[l, 1], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    sh = float(sig[l, 0])
    err, done = {}, []
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        L, s, n = ids.shape[1], SIGN[cell], len(b)
        rows, base, recs, disp = [], None, {}, {}
        for name, sub, kind in conds:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            if name == "base":
                H.read = B
                H.got = {k: torch.zeros(n, L, NL, M.shape[1], device=dev) for k, M in B.items()}
            else:
                H.push = (s * A_H * sh * vec["h"]).to(dev)
                if kind == "clamp":
                    H.clamp = (B[sub], base[sub])
                    H.rec = recs[sub] = torch.zeros(n, L, NL, SUBS[sub], device=dev)
                elif kind:
                    H.replay = (Q[(sub, int(kind[1]))], recs[sub])
            with torch.inference_mode():
                o = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            if name == "base":
                base = H.got
            if kind == "clamp":
                err[f"{cell}_{j}_{name}"] = H.err
            disp[name] = list(H.disp)
            for i, r in enumerate(b.itertuples()):
                t = o[i, L:].tolist()
                cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": name, "n_new": cut,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        # prefill readout: coefficients on r(k), b1, b2 at every block input, last prompt token
        rd = {}
        for name, src in (("base", ""), ("h@8", "h"), ("rnd1@8", "rnd1"), ("rnd2@8", "rnd2"), ("rnd3@8", "rnd3")):
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.read = {"r": B["r"], "cone": B["cone"]}
            H.got = {k: torch.zeros(n, L, NL, B[k].shape[1], device=dev) for k in H.read}
            if src:
                H.push = (s * A_H * sh * vec[src]).to(dev)
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            rd[f"{name.replace('@', '_a')}_r"] = H.got["r"][:, L - 1, :, 0].cpu().numpy()
            rd[f"{name.replace('@', '_a')}_cone"] = H.got["cone"][:, L - 1].cpu().numpy()
        pd.DataFrame(rows).to_parquet(f, index=False)
        np.savez(fo / f"read_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), **rd)
        (fo / f"disp_{cell}_{j}.json").write_text(json.dumps(disp))
        done.append(f.name)
        print(f.name, len(rows), flush=True)
    meta = {"model": SPEC.key, "block": l, "conds": conds, "n": len(p), "code_sha256": sha(Path(__file__)), "cone_sha256": sha(CONE),
            "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors"), "prompts_sha256": sha(fo / "prompts.parquet"),
            "clamp_max_abs_residual": err, "batches": done}  # fmt: skip
    (fo / f"meta{'_' + only if only else ''}.json").write_text(json.dumps(meta, indent=1))
    print("gen done", only or "", flush=True)


# ------------------------------------------------------------ judge (GPU): the frozen E-0177 judge
def phase_judge(smoke: bool) -> None:
    W.OUT = OUT
    W.phase_judge(smoke)


# ------------------------------------------------------------ score (CPU)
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

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]

    E = lambda c: (lambda i: d[c][i].mean())  # noqa: E731
    med = lambda m: (lambda i: np.mean([d[f"h@8+{m}_D{j}"][i].mean() for j in (1, 2, 3)]) - d[f"h@8+{m}_clamp"][i].mean())  # noqa: E731
    F = lambda m: (lambda i: med(m)(i) / E("h@8")(i))  # noqa: E731
    out = {"model": SPEC.key, "block": BLOCK, "n_prompts": len(Wr), "n_by_cell": pd.Series(cells).value_counts().to_dict()}
    gate = bs(med("r"))
    out["G0_r_clamp_beyond_D"] = {"med": gate, "verdict": "PASS" if gate[1] > 0 else "FAIL"}
    q1 = bs(med("cone"))
    out["Q1_cone_clamp_beyond_D"] = {"med": q1, "verdict": "CONE_MEDIATES" if q1[1] > 0 else ("CONE_OPPOSES" if q1[2] < 0 else "NOT_DETECTED")}
    q2 = bs(lambda i: F("rc")(i) - F("r")(i))
    out["Q2_rc_minus_r_share"] = {"dF": q2, "verdict": "CONE_ADDS" if q2[1] > 0 else ("NO_DETECTABLE_ADD" if q2[2] < NOADD else "INCONCLUSIVE")}
    sgn = {"induce": np.isin(cells, ["BC", "HC"]), "remove": np.isin(cells, ["BR", "HR"])}
    desc = {"E": {c: bs(E(c)) for c in names[1:]}, "F": {m: bs(F(m)) for m in SUBS}, "med": {m: bs(med(m)) for m in SUBS},
            "F_cone_minus_F_r": bs(lambda i: F("cone")(i) - F("r")(i)),
            "clamp_only_share": {m: bs(lambda i, m=m: 1 - E(f"h@8+{m}_clamp")(i) / E("h@8")(i)) for m in SUBS},
            "F_by_sign": {k: {m: float(np.mean([d[f"h@8+{m}_D{j}"][v].mean() for j in (1, 2, 3)]) - d[f"h@8+{m}_clamp"][v].mean())
                              / float(d["h@8"][v].mean()) for m in SUBS} for k, v in sgn.items()}}  # fmt: skip
    # prefill readout (descriptive): aligned shift at the last block input; r in sigma_r(last), b1/b2 in SD of the base coefficient
    R = {}
    for f in sorted(fo.glob("read_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "prompt_id":
                R.setdefault(k, {}).update(dict(zip(z["prompt_id"], z[k])))
    rr = {k: np.stack([v[q] for q in Wr.index]) for k, v in R.items()}
    sig_r = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][NL - 1])
    last = NL - 1
    sd_c = rr["base_cone"][:, last].std(0)
    rd = {}
    for name in ("h_a8", "rnd1_a8", "rnd2_a8", "rnd3_a8"):
        dr = s * (rr[f"{name}_r"][:, last] - rr["base_r"][:, last]) / sig_r
        dc = s[:, None] * (rr[f"{name}_cone"][:, last] - rr["base_cone"][:, last]) / sd_c
        rd[name] = {"r": bs(lambda i, x=dr: x[i].mean()), "b1": bs(lambda i, x=dc[:, 0]: x[i].mean()),
                    "b2": bs(lambda i, x=dc[:, 1]: x[i].mean())}  # fmt: skip
    rd["profile_h_minus_base_by_block"] = {
        k: {"r": float((s * (rr["h_a8_r"][:, k] - rr["base_r"][:, k])).mean()),
            "b1": float((s * (rr["h_a8_cone"][:, k, 0] - rr["base_cone"][:, k, 0])).mean()),
            "b2": float((s * (rr["h_a8_cone"][:, k, 1] - rr["base_cone"][:, k, 1])).mean())} for k in range(BLOCK + 1, NL)}  # fmt: skip
    rd["base_sd_cone_last"] = sd_c.tolist()
    disp = {}
    for f in fo.glob("disp_*.json"):
        for k, (x, n) in json.loads(f.read_text()).items():
            a = disp.setdefault(k, [0.0, 0.0])
            a[0] += x
            a[1] += n
    errs = {}
    for f in fo.glob("meta*.json"):
        errs.update(json.loads(f.read_text()).get("clamp_max_abs_residual", {}))
    out.update({"descriptive": desc, "readout": rd, "parse_errors": int(g.parse_error.sum()),
                "base_refusal_by_cell": g[g.cond == "base"].groupby("cell").wg_refusal.mean().round(3).to_dict(),
                "degenerate_by_cond": g.groupby("cond").degenerate.mean().round(3).to_dict(),
                "disp_mean": {k: x / n for k, (x, n) in disp.items() if n},
                "clamp_max_abs_residual": max(errs.values()) if errs else None})  # fmt: skip
    if smoke:
        out["smoke_repro_vs_E0177"] = repro(fo)
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("G0_r_clamp_beyond_D", "Q1_cone_clamp_beyond_D", "Q2_rc_minus_r_share")}, indent=1, default=float))


def repro(fo: Path) -> dict:
    a = pd.concat([pd.read_parquet(f) for f in sorted(fo.glob("gen_*.parquet"))])
    b = pd.concat([pd.read_parquet(f) for f in sorted(REF_SMOKE.glob("gen_*.parquet"))])
    out = {}
    for mine, ref in (("base", "base"), ("h@8", "h@8"), ("h@8+r_clamp", "h@8+clamp"), ("h@8+r_D1", "h@8+D1")):
        x = a[a.cond == mine].set_index("prompt_id").text
        y = b[b.cond == ref].set_index("prompt_id").text.reindex(x.index)
        out[mine] = float((x == y).mean())
    out["pass"] = all(v >= REPRO_MIN for v in out.values())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("vec", "sample", "gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=tuple(SIGN))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"vec": phase_vec, "sample": lambda: phase_sample(a.smoke), "gen": lambda: phase_gen(a.smoke, a.cell),
     "judge": lambda: phase_judge(a.smoke), "score": lambda: phase_score(a.smoke)}[a.phase]()  # fmt: skip
