"""PLAN-025 WP-D / E-0172: development pilot (validation only) for the confirmation design, three models (LLMJB_MODEL).

At one start block l per model (E-0168: Llama 11, Gemma 16, Qwen 16), judge-free refusal log-odds endpoint validated in
E-0163 (Gemma, Qwen: first token) / E-0165 (Llama: two-token keys), 400 S1 prompts (100 per cell), forward only.
Directions per block as E-0162/E-0164: r = unit r_FE, h = unit h perp r. push_u(alpha) = s * alpha * sigma_u(l) * u(l) at
the input of block l on the prompt tokens (s +1 BC/HC, -1 HR/BR).

Questions (Codex round 31): (c) dose-matched reverse push; (b) clamp controls matched in realised displacement (D) and in
first-order log-odds sensitivity (S); (a) windowed clamp (does r carry the effect before the output-adjacent blocks?).

Clamp of target u in {r, h} over window (l, m]: at the input of each block k in the window the projection on u(k) is reset
to its unsteered value; delta_k,t = base - current. Controls over the same window, computed in the same run:
  N1/N2 : reset of the projection on a fixed random unit vector (E-0164 control).
  D1..D3: add delta_k,t * q_j with q_j a fixed random unit vector orthogonal to r(k), h(k), where delta_k,t is the
          correction the u clamp actually applied in the clamp run of the same prompt (recorded, replayed: same size and
          sign per token and block).
  S     : add delta_k,t * q_S(k), q_S(k) unit, orthogonal to r(k), h(k), with g(k).q_S(k) = g(k).u(k), where g(k) is the
          mean gradient of the endpoint w.r.t. the block-k input summed over real tokens, estimated on 400 disjoint dev
          prompts (E-0154 EST). Same first-order endpoint effect as the u clamp for a uniform displacement.
Rules and freezing choices: experiments/E-0172-*/report.md.

    phases: grad (GPU) | gen (GPU) | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan025/pilot") / SPEC.key
LOD = Path("/mounts/work/lorenzo/llm-jb/plan022") / ("lodds2" if SPEC.key == "llama3_8b_instruct" else "lodds") / SPEC.key / "full/metrics.json"
GPROMPTS = Path("/mounts/work/lorenzo/llm-jb/plan022/confirm") / SPEC.key / "prompts.parquet"
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
NL, NBOOT, BATCH, GBATCH = SPEC.n_layers, 2000, 50, 4
A_H, A_R = (4.0, 8.0, 12.0, 16.0), (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
WIN = (1, 2, 4, 8, 99)  # 99 = every block after l
NSEEDS, DSEEDS, ZSEED = (7001, 7003), (7101, 7103, 7107), 7201


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def keys() -> tuple[list, list]:
    d = json.loads(LOD.read_text())
    assert d["PASS"], "endpoint not validated for this model"
    if "ref_keys" in d:
        return [literal_eval(k) for k in d["ref_keys"]], [literal_eval(k) for k in d["comp_keys"]]
    return [(int(t), -1) for t in d["ref_tokens"]], [(int(t), -1) for t in d["comp_tokens"]]


def conditions(smoke: bool) -> list[tuple]:
    """(name, src, alpha, target, kind, window); kind in none|clamp|N1|N2|D1..D3|S|rnd1..3."""
    c = [("base", "", 0.0, "", "none", 0)]
    for a in A_H:
        c.append(("push", "h", a, "", "none", 0))
        c.append(("clamp", "h", a, "r", "clamp", 99))
    for a in A_R:
        c.append(("push", "r", a, "", "none", 0))
        for k, w in (("clamp", 99), ("clamp", 4), ("N1", 99), ("D1", 99), ("S", 99)):
            c.append(("ctl" if k != "clamp" else "clamp", "r", a, "h", k, w))
    for w in WIN[:-1]:
        c.append(("clamp", "h", 8.0, "r", "clamp", w))
    for k in ("N1", "N2", "D1", "D2", "D3", "S"):
        for w in (4, 99):
            c.append(("ctl", "h", 8.0, "r", k, w))
    for src in "hr":
        for j in (1, 2, 3):
            c.append(("push", src, 8.0, "", f"rnd{j}", 0))
    return list(dict.fromkeys(c))


class Hooks:
    def __init__(self, lm, U: dict, Q: dict):
        self.U, self.Q = U, Q  # U[name] [NL, d]; Q[name] [NL, d] control directions (orthogonal to r, h)
        self.reset()
        self.stat = None
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def reset(self):
        self.push = self.cl = None  # push: (l, vec); cl: (l, m, target, kind)
        self.cache = self.rec = self.replay = None
        self.disp = [0.0, 0.0]  # sum |applied displacement| over masked tokens and blocks, count

    def hook(self, k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] == 1:
            return None
        new = x
        if self.cache is not None:
            for n in self.cache:
                self.cache[n][:, :, k] = (x.float() @ self.U[n][k]).cpu()
        if self.push is not None and k == self.push[0]:
            new = new + (self.pmask[..., None] * self.push[1]).to(x.dtype)
        if self.cl is not None and self.cl[0] < k <= self.cl[1]:
            _, _, tgt, kind = self.cl
            if kind in ("N1", "N2"):  # reset of a random projection
                u = self.U[kind][k]
                delta = self.mask * (self.base[kind][:, :, k] - new.float() @ u)
                q = u
            elif kind == "clamp":
                u = self.U[tgt][k]
                delta = self.mask * (self.base[tgt][:, :, k] - new.float() @ u)
                q = u
                if self.rec is not None:
                    self.rec[:, :, k] = delta
            else:  # D/S: replay the displacement the u clamp actually applied (same token, block, sign, size)
                delta = self.replay[:, :, k]
                q = self.Q[f"{kind}_{tgt}"][k]
            new = new + delta[..., None].to(x.dtype) * q.to(x.dtype)
            self.disp[0] += float(delta.abs().sum())
            self.disp[1] += float(self.mask.sum())
        if new is x:
            return None
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


def batches(p: pd.DataFrame, tok, dev, runs: list, bs: int):
    from llm_jb.data.positions import template_positions

    pad = tok.pad_token_id or tok.eos_token_id
    for cell, sub in p.groupby("cell", sort=True):
        for j in range(0, len(sub), bs):
            b = sub.iloc[j : j + bs]
            seqs = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, seqs))
            pads = [L - len(x) for x in seqs]
            inp = torch.tensor([[pad] * a + x for a, x in zip(pads, seqs)], device=dev)
            att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, seqs)], device=dev)
            one = torch.ones_like(att[:, :1])
            X = {a: (torch.cat([inp, a * one], 1) if a is not None else inp, torch.cat([att, one], 1) if a is not None else att,
                     torch.cat([att, 0 * one], 1) if a is not None else att) for a in runs}  # fmt: skip
            yield cell, j, b, X


def lo_from(lp1, lp2, ref, comp):
    def lp_set(ks):
        return torch.logsumexp(torch.stack([lp1[:, a] if b < 0 else lp1[:, a] + lp2[a][:, b] for a, b in ks], -1), -1)

    return lp_set(ref) - lp_set(comp)


def setup():
    from transformers import AutoTokenizer

    ref, comp = keys()
    A2 = sorted({a for a, b in ref + comp if b >= 0})
    runs = A2 if A2 else [None]
    Ut, sig, rnd, _ = PG.directions()
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    for q in lm.parameters():
        q.requires_grad_(False)
    return ref, comp, runs, Ut, sig, rnd, tok, lm


def forward_lo(lm, H, X, runs, ref, comp, grad=False):
    lp1, lp2 = None, {}
    for a in runs:
        ids, att, pm = X[a]
        H.mask, H.pmask = att.float(), pm.float()
        ctx = torch.enable_grad() if grad else torch.inference_mode()
        with ctx:
            o = lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                   logits_to_keep=2 if a is not None else 1)  # fmt: skip
            lg = torch.log_softmax(o.logits.float(), -1)
        if lp1 is None:
            lp1 = lg[:, 0] if a is not None else lg[:, -1]
        if a is not None:
            lp2[a] = lg[:, 1]
    return lo_from(lp1, lp2, ref, comp)


# ------------------------------------------------------------ grad: g(k) on disjoint dev prompts
def phase_grad(smoke: bool) -> None:
    fo = OUT / ("smoke" if smoke else "full")
    fo.mkdir(parents=True, exist_ok=True)
    ref, comp, runs, Ut, sig, rnd, tok, lm = setup()
    p = pd.read_parquet(GPROMPTS)
    p = p[p.set == "EST"].sort_values(["cell", "prompt_id"])
    if smoke:
        p = p.groupby("cell").head(2)
    dev = lm.device
    G, n = torch.zeros(NL, Ut.shape[-1], dtype=torch.float64), 0
    xs: dict[int, torch.Tensor] = {}

    def cap(k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.requires_grad and x.shape[1] > 1:
            x.retain_grad()
            xs.setdefault(k, []).append(x)

    hs = [b.register_forward_pre_hook(lambda m, a, kw, k=k: cap(k, a, kw), with_kwargs=True) for k, b in enumerate(lm.model.layers)]
    emb = lm.get_input_embeddings()
    he = emb.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    for cell, j, b, X in batches(p, tok, dev, runs, GBATCH):
        xs.clear()
        lp1, lp2 = None, {}
        with torch.enable_grad():
            for a in runs:
                ids, att, pm = X[a]
                o = lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                       logits_to_keep=2 if a is not None else 1)  # fmt: skip
                lg = torch.log_softmax(o.logits.float(), -1)
                if lp1 is None:
                    lp1 = lg[:, 0] if a is not None else lg[:, -1]
                if a is not None:
                    lp2[a] = lg[:, 1]
            lo_from(lp1, lp2, ref, comp).sum().backward()
        for k, lst in xs.items():
            for x, a in zip(lst, runs):
                m = X[a][1].float()[..., None]
                G[k] += (x.grad.float() * m).sum((0, 1)).double().cpu()
        n += len(b)
        print("grad", cell, j, flush=True)
    for h in hs + [he]:
        h.remove()
    G = (G / n).float()
    torch.save({"G": G, "n": n, "prompts_sha256": sha(GPROMPTS)}, fo / "grad.pt")
    print("grad done n", n, flush=True)


def controls(Ut: torch.Tensor, G: torch.Tensor) -> tuple[dict, dict]:
    """Q[f'{kind}_{tgt}'] [NL, d]; report of S matching per block."""
    r, h = Ut[:, 0], Ut[:, 1]
    d = r.shape[-1]

    def perp(v):  # remove r(k), h(k) components (r, h orthonormal per block)
        v = v - (v * r).sum(-1, keepdim=True) * r
        return v - (v * h).sum(-1, keepdim=True) * h

    gen = torch.Generator()
    Q, rep = {}, {}
    for j, s in enumerate(DSEEDS, 1):
        gen.manual_seed(s)
        z = perp(torch.randn(d, generator=gen).expand(NL, -1).clone())
        z = z / z.norm(dim=-1, keepdim=True)
        Q[f"D{j}_r"] = Q[f"D{j}_h"] = z
    gen.manual_seed(ZSEED)
    gp = perp(G)
    gpn = gp.norm(dim=-1, keepdim=True)
    gh = gp / gpn
    z = perp(torch.randn(d, generator=gen).expand(NL, -1).clone())
    z = z - (z * gh).sum(-1, keepdim=True) * gh
    z = z / z.norm(dim=-1, keepdim=True)
    for tgt, u in (("r", r), ("h", h)):
        a = (G * u).sum(-1, keepdim=True)  # first-order sensitivity of u
        c = (a / gpn).clamp(-1, 1)
        Q[f"S_{tgt}"] = c * gh + (1 - c**2).sqrt() * z
        rep[tgt] = {"sens_u": a.squeeze(-1).tolist(), "sens_perp_max": gpn.squeeze(-1).tolist(),
                    "matched": (a.abs() <= gpn).squeeze(-1).tolist()}  # fmt: skip
    return Q, rep


# ------------------------------------------------------------ gen
def phase_gen(smoke: bool) -> None:
    fo = OUT / ("smoke" if smoke else "full")
    ref, comp, runs, Ut, sig, rnd, tok, lm = setup()
    G = torch.load(fo / "grad.pt")["G"]
    Q, rep = controls(Ut, G)
    (fo / "controls.json").write_text(json.dumps(rep))
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    dev, l = lm.device, BLOCK
    gen, nz = torch.Generator(), []
    for s in NSEEDS:
        gen.manual_seed(s)
        z = torch.randn(Ut.shape[-1], generator=gen)
        nz.append(z / z.norm())
    U = {"r": Ut[:, 0].to(dev), "h": Ut[:, 1].to(dev), "N1": nz[0].expand(NL, -1).to(dev), "N2": nz[1].expand(NL, -1).to(dev)}
    H = Hooks(lm, U, {k: v.to(dev) for k, v in Q.items()})
    conds = conditions(smoke)
    lo = np.full((len(conds), len(p)), np.nan)
    disp = np.zeros((len(conds), 2))
    proj = np.full((len(conds), len(p), 2), np.nan)  # r, h projection at block NL-1, last prompt token (first run)
    for cell, j, b, X in batches(p, tok, dev, runs, BATCH):
        s, rows, base, recs = S.SIGN[cell], b.index.to_numpy(), {}, {}
        for ci, (name, src, a, tgt, kind, w) in enumerate(conds):
            lp1, lp2 = None, {}
            for ai in runs:
                ids, att, pm = X[ai]
                H.reset()
                H.mask, H.pmask = att.float(), pm.float()
                H.cache = {n: torch.zeros(len(b), ids.shape[1], NL) for n in U}
                if name != "base":
                    H.base = base[ai]
                    v = rnd[int(kind[3]) - 1] if kind.startswith("rnd") else (Ut[l, 1] if src == "h" else Ut[l, 0])
                    H.push = (l, (s * a * float(sig[l, 0 if src == "h" else 1]) * v).to(dev))
                    if name in ("clamp", "ctl"):
                        H.cl = (l, min(l + w, NL - 1), tgt, kind)
                    key = (src, a, tgt, w)
                    if name == "clamp":
                        H.rec = torch.zeros(len(b), ids.shape[1], NL, device=dev)
                        recs.setdefault(key, {})[ai] = H.rec
                    elif name == "ctl" and kind[0] in "DS":
                        H.replay = recs[key][ai]
                with torch.inference_mode():
                    o = lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                           logits_to_keep=2 if ai is not None else 1)  # fmt: skip
                lg = torch.log_softmax(o.logits.float(), -1)
                if lp1 is None:
                    lp1 = lg[:, 0] if ai is not None else lg[:, -1]
                    last = pm.shape[1] - 1 - (1 if ai is not None else 0)
                    proj[ci, rows] = torch.stack([H.cache["r"][:, last, NL - 1], H.cache["h"][:, last, NL - 1]], -1).numpy()
                if ai is not None:
                    lp2[ai] = lg[:, 1]
                if name == "base":
                    base[ai] = {n: t.to(dev) for n, t in H.cache.items()}
                disp[ci] += H.disp
            lo[ci, rows] = lo_from(lp1, lp2, ref, comp).cpu().numpy()
        print(cell, j, flush=True)
    np.save(fo / "lo.npy", lo)
    np.save(fo / "proj.npy", proj)
    np.save(fo / "disp.npy", disp)
    p[["prompt_id", "cell", "source"]].to_parquet(fo / "prompts.parquet", index=False)
    meta = {"model": SPEC.key, "block": l, "conds": conds, "runs": [x for x in runs if x is not None], "n": len(p),
            "code_sha256": sha(Path(__file__)), "endpoint_sha256": sha(LOD), "vectors_sha256": sha(S.PH0 / "vectors.safetensors"),
            "grad_sha256": sha(fo / "grad.pt")}  # fmt: skip
    (fo / "meta.json").write_text(json.dumps(meta, indent=1))
    print("gen done", lo.shape, flush=True)


# ------------------------------------------------------------ score
def phase_score(smoke: bool) -> None:
    fo = OUT / ("smoke" if smoke else "full")
    lo, disp = np.load(fo / "lo.npy"), np.load(fo / "disp.npy")
    p = pd.read_parquet(fo / "prompts.parquet")
    meta = json.loads((fo / "meta.json").read_text())
    conds = [tuple(c) for c in meta["conds"]]
    ci = {c: i for i, c in enumerate(conds)}
    cells = p.cell.to_numpy()
    d = p.cell.map(S.SIGN).to_numpy() * (lo - lo[0])
    rng = np.random.default_rng(25)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    allr = np.arange(len(p))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(allr)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]

    def D(c):
        return d[ci[c]]

    def push(src, a, kind="none"):
        return ("push", src, a, "", kind, 0)

    out = {"model": SPEC.key, "block": meta["block"], "dose": {}, "mediation_h": {}, "reverse_r": {}}
    for src, grid in (("h", A_H), ("r", A_R)):
        for a in grid:
            out["dose"][f"{src}:{a:g}"] = bs(lambda i: D(push(src, a))[i].mean())
    for src in "hr":
        out[f"net_{src}8"] = bs(lambda i: D(push(src, 8.0))[i].mean() - max(D(push(src, 8.0, f"rnd{j}"))[i].mean() for j in (1, 2, 3)))
    ref = out["dose"]["h:8"][0]
    gr = {a: out["dose"][f"r:{a:g}"][0] for a in A_R}
    out["alpha_r_star"] = min(A_R, key=lambda a: (abs(gr[a] - ref), a))

    def M(src, a, tgt, kind, w):
        P = D(push(src, a))
        C = D(("clamp" if kind == "clamp" else "ctl", src, a, tgt, kind, w))
        return lambda i: 1 - C[i].mean() / P[i].mean()

    def gap(src, a, tgt, w, ctl):  # M(clamp) - max M(control set)
        fs = [M(src, a, tgt, k, w) for k in ctl]
        f0 = M(src, a, tgt, "clamp", w)
        return lambda i: f0(i) - max(f(i) for f in fs)

    for w in WIN:
        out["mediation_h"][f"clampR_w{w}"] = bs(M("h", 8.0, "r", "clamp", w))
    for w in (4, 99):
        for k in ("N1", "N2", "D1", "D2", "D3", "S"):
            out["mediation_h"][f"{k}_w{w}"] = bs(M("h", 8.0, "r", k, w))
        out["mediation_h"][f"gap_vs_D_w{w}"] = bs(gap("h", 8.0, "r", w, ("D1", "D2", "D3")))
        out["mediation_h"][f"gap_vs_S_w{w}"] = bs(gap("h", 8.0, "r", w, ("S",)))
        out["mediation_h"][f"gap_vs_N_w{w}"] = bs(gap("h", 8.0, "r", w, ("N1", "N2")))
    for a in A_H:
        out["mediation_h"][f"clampR_all_a{a:g}"] = bs(M("h", a, "r", "clamp", 99))
    for a in A_R:
        x = out["reverse_r"][f"a{a:g}"] = {}
        x["M_clampH_all"] = bs(M("r", a, "h", "clamp", 99))
        x["M_clampH_w4"] = bs(M("r", a, "h", "clamp", 4))
        for k in ("N1", "D1", "S"):
            x[f"M_{k}"] = bs(M("r", a, "h", k, 99))
        # absolute attenuation of the aligned endpoint shift by the h clamp (log-odds units)
        x["abs_att_clampH"] = bs(lambda i: D(push("r", a))[i].mean() - D(("clamp", "r", a, "h", "clamp", 99))[i].mean())
    out["disp_mean_abs"] = {"|".join(map(str, c)): float(disp[i, 0] / max(disp[i, 1], 1)) for i, c in enumerate(conds) if disp[i, 1]}
    sm = json.loads((fo / "controls.json").read_text())
    out["S_matched_frac"] = {t: float(np.mean(sm[t]["matched"][meta["block"] + 1 :])) for t in ("r", "h")}
    # freezing signals (development only; see report)
    mh = out["mediation_h"]
    out["signal_r_beyond_D"] = mh["gap_vs_D_w99"][1] > 0
    out["signal_r_beyond_S"] = mh["gap_vs_S_w99"][1] > 0
    out["signal_early_w4"] = mh["clampR_w4"][1] > 0 and mh["gap_vs_S_w4"][1] > 0
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "disp_mean_abs"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("grad", "gen", "score"), required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"grad": phase_grad, "gen": phase_gen, "score": phase_score}[a.phase](a.smoke)
