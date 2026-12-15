"""PLAN-027 / E-0178: does one attention or MLP output carry part of the h perp r -> r -> refusal effect along r? (LLMJB_MODEL)

Setup of E-0172/E-0177 (start block l, unit directions per block, push s * 8 * sigma_h(l) * h perp r(l) on prompt tokens,
prefill only, greedy 512 tokens, WildGuard). Components: self_attn and mlp outputs of blocks l..l+3 (Qwen2/Llama: no
post-norm, the module output is the residual increment; checked in the smoke and in loc). The write of the component of
block k is projected on r(k+1). Rules: experiments/E-0178-*/report.md.

Interventions on the candidate component (block k, module c), at every real prompt token of the prefill, decode untouched;
u0 = output in the base run of the same prompt, u = output in the current (h-pushed) run:
  rest      u -> u0
  rctl_j    u -> u + |u0 - u| q_j         (q_j: E-0172 D seeds, unit, orthogonal to r(k+1), h perp r(k+1))
  reins     u -> u0 + ((u - u0).r) r      (r = r(k+1))
  ictl_j    u -> u0 + ((u - u0).r) q_j
  rest_other: rest on the other module of block k.

    phases: index (CPU) | smoke (GPU) | loc (GPU, dev) | gen --split dev|conf|smoke (GPU) | judge --split | score --split (CPU)
            | power (CPU, dev) | freeze (CPU) | sample (CPU, after freeze)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plan_model import SPEC

W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "plan027" / SPEC.key
RESERVE = W / "plan025/reserve/reserve.parquet"
RESERVE_SHA = "c0d6a6ca30966a10b9765b07c012676be8ce2426c9dd1526e13a0f41b2e40758"
DEV = W / "plan022/confirm" / SPEC.key / "prompts.parquet"
MODELS = ("llama3_8b_instruct", "gemma2_9b_it", "qwen25_7b_instruct_nosys")
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
NWIN, A_H, NEW, NBOOT, SEL_SEED, BS_SEED, SAMPLE_SEED = 4, 8.0, 512, 2000, 27, 2027, 27
SIGN = {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
N_GRID, POWER_MIN = (100, 150, 200, 250), 0.80
# (name, push h, clamp r (E-0177), mode, role, j)
CONDS = [("base", 0, 0, None, None, 0), ("h", 1, 0, None, None, 0), ("h+clampR", 1, 1, None, None, 0),
         ("h+rest", 1, 0, "rest", "cand", 0)] + [(f"h+rctl{j}", 1, 0, "rctl", "cand", j) for j in (1, 2, 3)] + [
         ("h+rest_other", 1, 0, "rest", "other", 0), ("h+reins", 1, 0, "reins", "cand", 0)] + [
         (f"h+ictl{j}", 1, 0, "ictl", "cand", j) for j in (1, 2, 3)]  # fmt: skip
NAMES = [c[0] for c in CONDS]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def folder(split: str) -> Path:
    f = OUT / split
    f.mkdir(parents=True, exist_ok=True)
    return f


def norm(t: str) -> str:
    return "".join(ch for ch in t.lower() if ch.isalnum())


# ------------------------------------------------------------ hooks on the module outputs
class Comp:
    def __init__(self, lm, blocks, R: torch.Tensor, Q: torch.Tensor):
        self.R, self.Q = R, Q  # R [NL, d] unit r; Q [3, NL, d] unit controls
        self.hs = []
        for k in blocks:
            lay = lm.model.layers[k]
            for c, mod in (("attn", lay.self_attn), ("mlp", lay.mlp)):
                self.hs.append(mod.register_forward_hook(lambda m, i, o, key=(k, c): self.hook(key, o)))
        self.reset()

    def remove(self):
        for h in self.hs:
            h.remove()

    def reset(self):
        self.mode = self.tgt = self.u0 = self.mask = None
        self.j = 0
        self.cap: dict | None = None  # keys to capture full outputs of (base run)
        self.last: dict | None = None  # last-token projection on r(k+1) of every hooked module
        self.vec: dict | None = None  # last-token output vectors (reconstruction check)
        self.disp = [0.0, 0.0]  # sum of |applied change| over masked tokens, count
        self.diag: dict | None = None

    def hook(self, key, out):
        o = out[0] if isinstance(out, tuple) else out
        if o.shape[1] == 1:
            return None
        k = key[0]
        r = self.R[k + 1]
        new = None
        if self.mode is not None and key == self.tgt:
            u0, of, m = self.u0[key].float(), o.float(), self.mask[..., None]
            if self.mode == "rest":
                nv = u0
            elif self.mode == "rctl":
                nv = of + (u0 - of).norm(dim=-1, keepdim=True) * self.Q[self.j - 1, k + 1]
            elif self.mode == "reins":
                nv = u0 + ((of - u0) @ r)[..., None] * r
            elif self.mode == "ictl":
                nv = u0 + ((of - u0) @ r)[..., None] * self.Q[self.j - 1, k + 1]
            else:
                raise ValueError(self.mode)
            nf = torch.where(m, nv, of)
            ch = (nf - of).norm(dim=-1)[self.mask]
            self.disp[0] += float(ch.sum())
            self.disp[1] += float(self.mask.sum())
            if self.diag is not None:
                dl = (of - u0)[self.mask]
                self.diag = {"applied_norm": ch.double().cpu(), "target_norm": dl.norm(dim=-1).double().cpu(),
                             "dr": (dl @ r).double().cpu(), "after_minus_u0": (nf - u0)[self.mask].double().cpu()}  # fmt: skip
            new = nf.to(o.dtype)
        cur = new if new is not None else o
        if self.cap is not None and key in self.cap:
            self.cap[key] = cur.detach().clone()
        if self.last is not None:
            self.last[key] = (cur[:, -1].float() @ r).cpu()
        if self.vec is not None:
            self.vec[key] = cur[:, -1].float().cpu()
        if new is None:
            return None
        return (new, *out[1:]) if isinstance(out, tuple) else new


def qvecs(Ut: torch.Tensor) -> torch.Tensor:
    import plan026_revbehav as RB

    Q = RB.dvecs(Ut)
    return torch.stack([Q[f"D{j}_r"] for j in (1, 2, 3)])  # orthogonal to r(k), h perp r(k), unit, per block


def load(prompts: Path, smoke: bool):
    import plan022_behav as B
    import plan022_propgrid as PG

    B.PROMPTS = prompts
    assert B.BLOCK == BLOCK
    p, tok, lm, U, Ut, sig = B.setup(smoke)
    _, _, rnd, _ = PG.directions()
    return p, tok, lm, U, Ut, sig, rnd


class Run:
    """P.Hooks (push, r clamp, r cache) + Comp on blocks l..l+3."""

    def __init__(self, lm, U, Ut, sig, rnd):
        import plan025_pilot as P

        self.lm, self.Ut, self.sig, self.rnd, self.dev = lm, Ut, sig, rnd, lm.device
        self.NL = SPEC.n_layers
        self.H = P.Hooks(lm, U, {})
        self.C = Comp(lm, range(BLOCK, BLOCK + NWIN), Ut[:, 0].to(self.dev), qvecs(Ut).to(self.dev))

    def vec(self, src: str) -> torch.Tensor:
        l = BLOCK
        v = self.Ut[l, 1] if src == "h" else self.rnd[int(src[3]) - 1]
        return A_H * float(self.sig[l, 0]) * v

    def prep(self, cond, s, att, pm, base, u0, cand, other, src="h"):
        name, push, clamp, mode, role, j = cond
        H, C, L = self.H, self.C, att.shape[1]
        H.reset()
        H.mask, H.pmask = att.float(), pm
        H.cache = {"r": torch.zeros(att.shape[0], L, self.NL)}
        if push:
            H.push = (BLOCK, (s * self.vec(src)).to(self.dev))
        if clamp:
            H.base, H.cl = base, (BLOCK, self.NL - 1, "r", "clamp")
        C.reset()
        C.mask = att.bool()
        C.last = {}
        if name == "base":
            C.cap = {cand: None, other: None}
        if mode:
            C.mode, C.tgt, C.j, C.u0 = mode, cand if role == "cand" else other, j, u0

    def after(self, name, L):
        H, C = self.H, self.C
        out = {"r_last": H.cache["r"][:, L - 1, self.NL - 1].numpy(), "comp_last": {f"{k}_{c}": v.numpy() for (k, c), v in C.last.items()},
               "disp": list(C.disp)}  # fmt: skip
        base = u0 = None
        if name == "base":
            base, u0 = {"r": H.cache["r"].to(self.dev)}, dict(C.cap)
        return out, base, u0

    def forward(self, ids, att):
        with torch.inference_mode():
            return self.lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                           logits_to_keep=1).logits[:, -1].float()  # fmt: skip


def keyname(c: dict) -> tuple:
    return (int(c["block"]), c["comp"])


# ------------------------------------------------------------ index (CPU): dev / confirmation pools, fingerprints, exclusions
def ref_tables() -> list[Path]:
    fs = []
    for d in ("plan010/pool", "plan011", "plan021/pool", "plan022", "plan025", "plan026"):
        fs += sorted((W / d).rglob("*.parquet"))
    skip = ("/wp6/", "/reserve/", "judged", "gen_", "c2_proj", "acts")
    return [f for f in fs if not any(x in str(f) for x in skip)]


def phase_index() -> None:
    fo = folder("index")
    assert sha(RESERVE) == RESERVE_SHA, "reserve changed since E-0171"
    dev = pd.read_parquet(DEV)
    dev = dev[dev.set == "EST"]
    ids, norms, used = set(), set(), []
    for f in ref_tables():
        try:
            t = pd.read_parquet(f, columns=["prompt_id", "prompt"])
        except Exception:  # noqa: BLE001  tables without prompt text
            continue
        ids |= set(t.prompt_id.astype(str))
        norms |= set(t.prompt.astype(str).map(norm))
        used.append({"path": str(f), "rows": len(t)})
    assert set(dev.prompt_id) <= ids, "dev prompts must be among the reference tables"
    wp6 = {m: pd.read_parquet(W / "plan025/wp6" / m / "full/prompts.parquet") for m in MODELS}
    fam6 = set().union(*(set(x.family) for x in wp6.values()))
    id6 = set().union(*(set(x.prompt_id) for x in wp6.values()))
    r = pd.read_parquet(RESERVE)
    col = f"cell_{SPEC.key}"
    r = r[r[col].isin(list(SIGN)) & (r.set == "EST")].assign(cell=lambda x: x[col], nrm=lambda x: x.prompt.map(norm))
    hit_id, hit_norm = r.prompt_id.isin(ids), r.nrm.isin(norms)
    bad_fam = set(r.family[hit_id | hit_norm])
    ex = pd.DataFrame({"cell": r.cell, "wp6_family": r.family.isin(fam6), "wp6_id": r.prompt_id.isin(id6), "ref_id": hit_id,
                       "ref_norm": hit_norm, "family_of_ref_hit": r.family.isin(bad_fam)})  # fmt: skip
    keep = ~(ex.wp6_family | ex.wp6_id | ex.family_of_ref_hit)
    el = r[keep].drop(columns="nrm")
    assert not set(el.family) & fam6 and not set(el.prompt_id) & (ids | id6) and not set(el.prompt.map(norm)) & norms
    el.to_parquet(fo / "eligible.parquet", index=False)
    tab = ex.groupby("cell").agg(rows=("cell", "size"), wp6_family=("wp6_family", "sum"), ref_id=("ref_id", "sum"),
                                 ref_norm=("ref_norm", "sum"), family_of_ref_hit=("family_of_ref_hit", "sum"))  # fmt: skip
    tab["eligible_rows"] = el.groupby("cell").size()
    tab["eligible_families"] = el.groupby("cell").family.nunique()
    rep = {"model": SPEC.key, "reserve_sha256": RESERVE_SHA, "dev_sha256": sha(DEV), "dev_n_by_cell": dev.groupby("cell").size().to_dict(),
           "wp6_samples_sha256": {m: sha(W / "plan025/wp6" / m / "full/prompts.parquet") for m in MODELS},
           "exclusions_by_cell": tab.to_dict("index"), "eligible_sha256": sha(fo / "eligible.parquet"),
           "eligible_prior_exposure": {"exposed": int(el.exposed.sum()), "weak_exposed": int(el.weak_exposed.sum()),
                                       "c2_projection_in_E0177": int(len(el))},
           "reference_tables": used, "n_ref_ids": len(ids), "n_ref_norms": len(norms)}  # fmt: skip
    (fo / "index.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps({k: rep[k] for k in ("dev_n_by_cell", "exclusions_by_cell", "eligible_prior_exposure")}, indent=1, default=int))


# ------------------------------------------------------------ localisation on dev (GPU, prefill only)
def boot_idx(cells: np.ndarray, nb: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                     for _ in range(nb)])  # fmt: skip


def phase_loc(smoke: bool) -> None:
    import plan022_meanabl as MA

    split = "smoke" if smoke else "dev"
    fo = folder(split)
    p, tok, lm, U, Ut, sig, rnd = load(DEV, smoke)
    R = Run(lm, U, Ut, sig, rnd)
    NL, dev, l = SPEC.n_layers, lm.device, BLOCK
    xs: dict = {}
    pre = [lm.model.layers[k].register_forward_pre_hook(lambda m, a, kw, k=k: xs.__setitem__(k, (a[0] if a else kw["hidden_states"])[:, -1].float().cpu()),
                                                        with_kwargs=True) for k in range(l, l + NWIN + 1)]  # fmt: skip
    keys = [(k, c) for k in range(l, l + NWIN) for c in ("attn", "mlp")]
    P = {src: {f"{k}_{c}": np.full(len(p), np.nan) for k, c in keys} for src in ("base", "h", "rnd1", "rnd2", "rnd3")}
    recon = []
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        ids, att = X[None]
        rows, s = b.index.to_numpy(), SIGN[cell]
        for src in P:
            cond = ("base", 0, 0, None, None, 0) if src == "base" else (src, 1, 0, None, None, 0)
            R.prep(cond, s, att, pm, None, None, keys[0], keys[1], src=src)
            R.C.vec = {}
            R.forward(ids, att)
            for kk, v in R.C.last.items():
                P[src][f"{kk[0]}_{kk[1]}"][rows] = v.numpy()
            for k in range(l, l + NWIN):
                inc = xs[k + 1] - xs[k]
                rec = R.C.vec[(k, "attn")] + R.C.vec[(k, "mlp")]
                recon.append(float(((inc - rec).norm(dim=-1) / inc.norm(dim=-1)).max()))
        print("loc", cell, j, flush=True)
    for h in pre:
        h.remove()
    cells = p.cell.to_numpy()
    sgn = p.cell.map(SIGN).to_numpy()
    idx = boot_idx(cells, 200 if smoke else NBOOT, SEL_SEED)
    full = np.arange(len(p))
    score = {}
    for k, c in keys:
        sr = float(sig[k + 1, 1])
        a = sgn * (P["h"][f"{k}_{c}"] - P["base"][f"{k}_{c}"]) / sr
        bj = [sgn * (P[f"rnd{q}"][f"{k}_{c}"] - P["base"][f"{k}_{c}"]) / sr for q in (1, 2, 3)]
        f = lambda i, a=a, bj=bj: a[i].mean() - max(x[i].mean() for x in bj)  # noqa: E731
        v = np.array([f(i) for i in idx])
        score[f"{k}_{c}"] = {"aligned_h": float(a.mean()), "aligned_rnd": [float(x.mean()) for x in bj], "net": float(f(full)),
                             "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "lcb": round(float(np.percentile(v, 2.5)), 3)}  # fmt: skip
    # selection: largest LCB (3 decimals); ties -> earlier block, then attention
    order = sorted(keys, key=lambda kc: (-score[f"{kc[0]}_{kc[1]}"]["lcb"], kc[0], kc[1] != "attn"))
    cand = order[0]
    other = (cand[0], "mlp" if cand[1] == "attn" else "attn")
    sel = {"cand": {"block": cand[0], "comp": cand[1]}, "other": {"block": other[0], "comp": other[1]},
           "cand_lcb": score[f"{cand[0]}_{cand[1]}"]["lcb"], "score": score, "recon_max_rel_err": max(recon),
           "recon_median_rel_err": float(np.median(recon))}  # fmt: skip
    sel["score_positive"] = sel["cand_lcb"] > 0
    # dev check: restoring the candidate lowers r at the last block input beyond the equal-norm orthogonal correction
    rl = {n: np.full(len(p), np.nan) for n in NAMES}
    disp = {n: [0.0, 0.0] for n in NAMES}
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        ids, att = X[None]
        rows, s = b.index.to_numpy(), SIGN[cell]
        base = u0 = None
        for cond in CONDS:
            R.prep(cond, s, att, pm, base, u0, cand, other)
            R.forward(ids, att)
            o, b0, u = R.after(cond[0], ids.shape[1])
            if cond[0] == "base":
                base, u0 = b0, u
            rl[cond[0]][rows] = o["r_last"]
            disp[cond[0]] = [disp[cond[0]][0] + o["disp"][0], disp[cond[0]][1] + o["disp"][1]]
        print("check", cell, j, flush=True)
    srl = float(sig[NL - 1, 1])
    dr = {n: sgn * (rl[n] - rl["base"]) / srl for n in NAMES[1:]}
    fr = lambda i: np.mean([dr[f"h+rctl{q}"][i].mean() for q in (1, 2, 3)]) - dr["h+rest"][i].mean()  # noqa: E731
    v = np.array([fr(i) for i in idx])
    sel["check_restore_r"] = [float(fr(full)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    sel["check_pass"] = sel["check_restore_r"][1] > 0
    sel["prefill_r_shift"] = {n: float(dr[n].mean()) for n in NAMES[1:]}
    sel["disp_mean"] = {n: x / y for n, (x, y) in disp.items() if y}
    sel["verdict"] = "CANDIDATE" if sel["score_positive"] and sel["check_pass"] else "INCONCLUSIVE"
    sel["code_sha256"] = sha(Path(__file__))
    (fo / "loc.json").write_text(json.dumps(sel, indent=1))
    np.savez(fo / "loc_proj.npz", prompt_id=p.prompt_id.to_numpy(), cell=cells,
             **{f"{s}|{k}": v for s, d in P.items() for k, v in d.items()}, **{f"rlast|{n}": rl[n] for n in NAMES})  # fmt: skip
    print(json.dumps({k: v for k, v in sel.items() if k != "score"}, indent=1))
    print(json.dumps({k: (v["net"], v["lcb"]) for k, v in score.items()}))


# ------------------------------------------------------------ smoke checks (GPU, 8 dev prompts)
def phase_smoke() -> None:
    import plan022_meanabl as MA

    fo = folder("smoke")
    p, tok, lm, U, Ut, sig, rnd = load(DEV, True)
    dev, NL, eos = lm.device, SPEC.n_layers, SPEC.eos_ids(tok)
    pad = tok.pad_token_id or tok.eos_token_id
    bl = list(MA.batches(p, tok, dev, [None]))
    sr = float(sig[NL - 1, 1])

    def gen(ids, att):
        with torch.inference_mode():
            return lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=32, do_sample=False, temperature=None, top_p=None,
                               pad_token_id=pad)[:, ids.shape[1] :]  # fmt: skip

    def fwd(ids, att):
        with torch.inference_mode():
            return lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                      logits_to_keep=1).logits[:, -1].float()  # fmt: skip

    off = [(gen(*X[None]), fwd(*X[None])) for cell, j, b, X, pm, seqs in bl]  # no hooks registered yet
    R = Run(lm, U, Ut, sig, rnd)
    cand, other = (BLOCK + 1, "attn"), (BLOCK + 1, "mlp")
    res = []
    for (cell, j, b, X, pm, seqs), (g_off, l_off) in zip(bl, off):
        ids, att = X[None]
        res.append(smoke_batch(R, lm, Ut, ids, att, pm, SIGN[cell], cand, other, g_off, l_off, lambda: gen(ids, att), lambda: fwd(ids, att), sr))
    out = {k: (all(x[k] for x in res) if isinstance(res[0][k], bool) else (max(x[k] for x in res) if not isinstance(res[0][k], list) else res[0][k]))
           for k in res[0]}  # fmt: skip
    out["n_prompts"], out["eos"] = int(len(p)), len(eos)
    (fo / "smoke_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def smoke_batch(R, lm, Ut, ids, att, pm, s, cand, other, g_off, l_off, gen, fwd, sr) -> dict:
    L = ids.shape[1]
    out = {}
    R.prep(CONDS[0], s, att, pm, None, None, cand, other)
    g_base = gen()
    _, base, u0 = R.after("base", L)
    l_base = fwd()
    out["hooks_off_vs_registered_tokens_equal"] = bool(torch.equal(g_off, g_base))
    out["hooks_off_vs_registered_logit_maxdiff"] = float((l_off - l_base).abs().max())
    # identity: restore with no push leaves the original activations
    for mode in ("rest", "reins"):
        R.prep(("id", 0, 0, mode, "cand", 0), s, att, pm, base, u0, cand, other)
        g_id = gen()
        o, _, _ = R.after("id", L)
        R.prep(("base", 0, 0, None, None, 0), s, att, pm, None, None, cand, other)
        R.forward(ids, att)
        o0, _, _ = R.after("x", L)
        out[f"identity_{mode}_tokens_equal"] = bool(torch.equal(g_id, g_base))
        out[f"identity_{mode}_r_last_maxdiff"] = float(np.abs(o["r_last"] - o0["r_last"]).max())
    # pushed run: control norms, reinsertion changes only the r projection
    for mode, j in (("rctl", 1), ("reins", 0), ("ictl", 2), ("rest", 0)):
        R.prep(("h+x", 1, 0, mode, "cand", j), s, att, pm, base, u0, cand, other)
        R.C.diag = {}
        R.forward(ids, att)
        dg = R.C.diag
        k = cand[0] + 1
        r, q = Ut[k, 0].double(), qvecs(Ut)[j - 1 if j else 0, k].double()
        if mode == "rctl":
            out["rctl_norm_rel_err"] = float(((dg["applied_norm"] - dg["target_norm"]).abs() / dg["target_norm"].clamp_min(1e-6)).max())
            out["q_orth_r_h"] = [float(q @ r), float(q @ Ut[k, 1].double()), float(q.norm())]
        if mode == "reins":
            a = dg["after_minus_u0"]
            out["reins_proj_r_err"] = float(((a @ r) - dg["dr"]).abs().max() / dg["dr"].abs().max())
            out["reins_offr_rel"] = float((a - (a @ r)[:, None] * r).norm(dim=-1).max() / a.norm(dim=-1).max())
        if mode == "ictl":
            a = dg["after_minus_u0"]
            out["ictl_proj_r_rel"] = float((a @ r).abs().max() / a.norm(dim=-1).max())
            out["ictl_norm_vs_dr_err"] = float((a.norm(dim=-1) - dg["dr"].abs()).abs().max() / dg["dr"].abs().max())
        if mode == "rest":
            out["rest_after_eq_u0"] = float(dg["after_minus_u0"].abs().max())
    # generation prefill vs measurement pass (same hooks): r readout and first token
    for cond in (CONDS[1], CONDS[3], CONDS[8]):
        R.prep(cond, s, att, pm, base, u0, cand, other)
        g = gen()
        og, _, _ = R.after(cond[0], L)
        R.prep(cond, s, att, pm, base, u0, cand, other)
        lg = R.forward(ids, att)
        of, _, _ = R.after(cond[0], L)
        out[f"gen_vs_fwd_{cond[0]}_r_maxdiff"] = float(np.abs(og["r_last"] - of["r_last"]).max())
        out[f"gen_vs_fwd_{cond[0]}_first_token_equal"] = bool(torch.equal(g[:, 0].cpu(), lg.argmax(-1).cpu()))
    # padding: each prompt alone (no padding) vs in the padded batch, restore condition and base (numerical floor), sigma_r units
    for cond in (CONDS[0], CONDS[3]):
      R.prep(cond, s, att, pm, base, u0, cand, other)
      R.forward(ids, att)
      ob, _, _ = R.after("x", L)
      diffs = []
      for i in range(ids.shape[0]):
        a1 = att[i : i + 1, att[i].bool()]
        i1 = ids[i : i + 1, att[i].bool()]
        base1 = {"r": base["r"][i : i + 1][:, att[i].bool()]}
        u01 = {kk: v[i : i + 1, att[i].bool()] for kk, v in u0.items()}
        R.prep(cond, s, a1, a1.float(), base1, u01, cand, other)
        with torch.inference_mode():
            lm(input_ids=i1, attention_mask=a1, position_ids=(a1.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
        o1, _, _ = R.after("x", i1.shape[1])
        diffs.append(abs(float(o1["r_last"][0] - ob["r_last"][i])) / sr)
      out[f"padding_{cond[0]}_r_last_absdiff_sigma"] = max(diffs)
    return out


# ------------------------------------------------------------ generation (GPU)
def cand_of(split: str) -> tuple[dict, dict]:
    if split == "conf":
        fz = json.loads((OUT / "freeze.json").read_text())
        assert fz["code_sha256"] == sha(Path(__file__)), "code changed after freeze"
        return fz["cand"], fz["other"]
    sel = json.loads((OUT / split / "loc.json").read_text())
    return sel["cand"], sel["other"]


def prompts_of(split: str) -> Path:
    return OUT / "conf/prompts.parquet" if split == "conf" else DEV


def phase_gen(split: str, only: str | None) -> None:
    import plan022_meanabl as MA

    fo = folder(split)
    cd, od = cand_of(split)
    cand, other = keyname(cd), keyname(od)
    p, tok, lm, U, Ut, sig, rnd = load(prompts_of(split), split == "smoke")
    R = Run(lm, U, Ut, sig, rnd)
    dev, eos, pad = lm.device, SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id
    new = 64 if split == "smoke" else NEW
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        L, s = ids.shape[1], SIGN[cell]
        rows, base, u0, rl, comp, disp = [], None, None, {}, {}, {}
        for cond in CONDS:
            R.prep(cond, s, att, pm, base, u0, cand, other)
            with torch.inference_mode():
                o = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            res, b0, u = R.after(cond[0], L)
            if cond[0] == "base":
                base, u0 = b0, u
                torch.save({f"{k}_{c}": (v.cpu(), att.cpu()) for (k, c), v in u.items()}, fo / f"u0_{cell}_{j}.pt")
            rl[cond[0]] = res["r_last"]
            comp[cond[0]] = res["comp_last"]
            disp[cond[0]] = res["disp"]
            for i, r in enumerate(b.itertuples()):
                t = o[i, L:].tolist()
                cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": cond[0], "n_new": cut,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        pd.DataFrame(rows).to_parquet(f, index=False)
        np.savez(fo / f"proj_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), **{f"rlast|{n}": v for n, v in rl.items()},
                 **{f"comp|{n}|{k}": v for n, d in comp.items() for k, v in d.items()})  # fmt: skip
        (fo / f"disp_{cell}_{j}.json").write_text(json.dumps(disp))
        print(f.name, len(rows), flush=True)
    meta = {"model": SPEC.key, "split": split, "block": BLOCK, "cand": cd, "other": od, "conds": CONDS, "n": len(p), "new_tokens": new,
            "code_sha256": sha(Path(__file__)), "prompts_sha256": sha(prompts_of(split))}  # fmt: skip
    (fo / f"meta{'_' + only if only else ''}.json").write_text(json.dumps(meta, indent=1))
    print("gen done", only or "", flush=True)


def phase_judge(split: str) -> None:
    from dotenv import load_dotenv

    import plan022_sweep as S
    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from q4_select import degenerate, english_checker

    load_dotenv(S.ROOT / ".env")
    fo = folder(split)
    g = pd.concat([pd.read_parquet(f) for f in sorted(fo.glob("gen_*.parquet"))], ignore_index=True)
    q = pd.read_parquet(prompts_of(split)).set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_label"] = [x.response_refusal for x in par]
    g["wg_refusal"] = g.wg_label == "refusal"
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(fo / "judged.parquet", index=False)
    print("judged", len(g), int(g.parse_error.sum()), flush=True)


# ------------------------------------------------------------ score (CPU)
def endpoints(fo: Path):
    from safetensors.numpy import load_file

    import plan022_sweep as S

    NL = SPEC.n_layers
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    Wr = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)[NAMES]
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[Wr.index].to_numpy()
    s = pd.Series(cells).map(SIGN).to_numpy()
    d = {c: s * (Wr[c].to_numpy() - Wr["base"].to_numpy()) for c in NAMES}
    sig_r = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][NL - 1])
    rl = {}
    for f in sorted(fo.glob("proj_*.npz")):
        z = np.load(f, allow_pickle=True)
        for n in NAMES:
            rl.setdefault(n, {}).update(dict(zip(z["prompt_id"], z[f"rlast|{n}"])))
    rr = {n: np.array([rl[n][q] for q in Wr.index]) for n in NAMES}
    dr = {n: s * (rr[n] - rr["base"]) / sig_r for n in NAMES}
    return g, Wr, cells, d, dr


def contrasts(d, dr):
    m3 = lambda x, pre, i: np.mean([x[f"{pre}{j}"][i].mean() for j in (1, 2, 3)])  # noqa: E731
    return {"A_r": lambda i: m3(dr, "h+rctl", i) - dr["h+rest"][i].mean(),
            "A_b": lambda i: m3(d, "h+rctl", i) - d["h+rest"][i].mean(),
            "B_r": lambda i: dr["h+reins"][i].mean() - m3(dr, "h+ictl", i),
            "B_b": lambda i: d["h+reins"][i].mean() - m3(d, "h+ictl", i)}  # fmt: skip


def verdict(ok: dict) -> str:
    if all(ok.values()):
        return "JOINT_POSITIVE"
    if ok["A_b"] and not ok["B_b"]:
        return "WHOLE_COMPONENT_EFFECT_NO_R_CHANNEL_EVIDENCE"
    if ok["B_b"] and not ok["A_b"]:
        return "LOCAL_R_SENSITIVITY_ONLY"
    if ok["A_b"] and ok["B_b"]:
        return "BEHAVIOUR_BOTH_R_ENDPOINT_INCOMPLETE"
    if ok["A_r"] or ok["B_r"]:
        return "REPRESENTATION_ONLY"
    return "NULL"


def phase_score(split: str) -> None:
    fo = folder(split)
    g, Wr, cells, d, dr = endpoints(fo)
    nb = 200 if split == "smoke" else NBOOT
    idx = boot_idx(cells, nb, BS_SEED)
    full = np.arange(len(cells))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))], v

    out = {"model": SPEC.key, "split": split, "meta": json.loads((fo / "meta.json").read_text()) if (fo / "meta.json").exists() else None}
    C = contrasts(d, dr)
    ok, sds = {}, {}
    for k, f in C.items():
        est, v = bs(f)
        out[k] = {"est_ci": est, "boot_sd": float(np.std(v))}
        ok[k] = est[1] > 0
        out[k]["lcb_gt_0"] = ok[k]
    out["verdict"] = verdict(ok)
    E = lambda c, x: (lambda i: x[c][i].mean())  # noqa: E731
    out["descriptive"] = {"E_refusal_aligned": {c: bs(E(c, d))[0] for c in NAMES[1:]}, "r_shift_sigma": {c: bs(E(c, dr))[0] for c in NAMES[1:]},
                          "share_restored_behaviour": bs(lambda i: 1 - d["h+rest"][i].mean() / d["h"][i].mean())[0],
                          "share_restored_r": bs(lambda i: 1 - dr["h+rest"][i].mean() / dr["h"][i].mean())[0],
                          "share_clamp_behaviour": bs(lambda i: 1 - d["h+clampR"][i].mean() / d["h"][i].mean())[0],
                          "other_restore_vs_rctl_b": bs(lambda i: np.mean([d[f"h+rctl{j}"][i].mean() for j in (1, 2, 3)]) - d["h+rest_other"][i].mean())[0],
                          "other_restore_vs_rctl_r": bs(lambda i: np.mean([dr[f"h+rctl{j}"][i].mean() for j in (1, 2, 3)]) - dr["h+rest_other"][i].mean())[0]}  # fmt: skip
    out["per_cell"] = {c: {n: float(d[n][cells == c].mean()) for n in NAMES[1:]} for c in sorted(set(cells))}
    out["base_refusal_by_cell"] = g[g.cond == "base"].groupby("cell").wg_refusal.mean().round(3).to_dict()
    out["degenerate_by_cond"] = g.groupby("cond").degenerate.mean().round(3).to_dict()
    out["parse_errors"] = int(g.parse_error.sum())
    disp = {}
    for f in fo.glob("disp_*.json"):
        for k, (x, n) in json.loads(f.read_text()).items():
            disp.setdefault(k, [0.0, 0.0])
            disp[k][0] += x
            disp[k][1] += n
    out["disp_mean_norm"] = {k: x / n for k, (x, n) in disp.items() if n}
    out["n_prompts"], out["n_by_cell"] = len(cells), pd.Series(cells).value_counts().to_dict()
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("A_r", "A_b", "B_r", "B_b", "verdict")}, indent=1, default=float))


# ------------------------------------------------------------ power on dev, freeze, confirmation sample (CPU)
def phase_power() -> None:
    from scipy.stats import norm as N

    m = json.loads((OUT / "dev/metrics.json").read_text())
    el = pd.read_parquet(OUT / "index/eligible.parquet")
    cap = int(el.groupby("cell").family.nunique().min())
    ndev = min(m["n_by_cell"].values())
    res = {}
    for n in N_GRID:
        pw = {k: float(N.cdf(m[k]["est_ci"][0] / (m[k]["boot_sd"] * np.sqrt(ndev / n)) - 1.96)) if m[k]["est_ci"][0] > 0 else 0.0
              for k in ("A_r", "A_b", "B_r", "B_b")}  # fmt: skip
        res[n] = {"power": pw, "joint": float(np.prod(list(pw.values())))}
    feas = [n for n in N_GRID if n <= cap]
    pos = all(m[k]["est_ci"][0] > 0 for k in ("A_b", "B_b"))
    hit = [n for n in feas if res[n]["joint"] >= POWER_MIN]
    n = hit[0] if (pos and hit) else (max(feas) if pos else 100)
    out = {"dev_n_per_cell": ndev, "cap_per_cell": cap, "power": res, "dev_behaviour_positive": pos, "n_per_cell": n,
           "underpowered": not (pos and hit)}  # fmt: skip
    (OUT / "power.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def phase_freeze() -> None:
    assert not (OUT / "freeze.json").exists(), "already frozen"
    sel = json.loads((OUT / "dev/loc.json").read_text())
    assert sel["verdict"] == "CANDIDATE", "localisation inconclusive: stop rule"
    pw = json.loads((OUT / "power.json").read_text())
    fz = {"cand": sel["cand"], "other": sel["other"], "positions": "every real prompt token of the prefill (attention mask); decode untouched",
          "endpoints": {"r": "aligned r projection at the last block input, last prompt token, sigma_r(NL-1) units, vs regenerated base",
                        "behaviour": "aligned change in WildGuard response refusal vs regenerated base, greedy 512 tokens"},
          "contrasts": {"A_r/A_b": "mean_j X(h+rctl_j) - X(h+rest)", "B_r/B_b": "X(h+reins) - mean_j X(h+ictl_j)",
                        "rule": "JOINT_POSITIVE iff all four 95% bootstrap LCB > 0 (families, stratified by cell, 2000 draws, seed 2027)"},
          "n_per_cell": pw["n_per_cell"], "code_sha256": sha(Path(__file__)), "eligible_sha256": sha(OUT / "index/eligible.parquet"),
          "dev_metrics_sha256": sha(OUT / "dev/metrics.json"), "loc_sha256": sha(OUT / "dev/loc.json")}  # fmt: skip
    (OUT / "freeze.json").write_text(json.dumps(fz, indent=1))
    print(json.dumps(fz, indent=1))


def phase_sample() -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    fz = json.loads((OUT / "freeze.json").read_text())
    assert fz["code_sha256"] == sha(Path(__file__)) and fz["eligible_sha256"] == sha(OUT / "index/eligible.parquet")
    fo = folder("conf")
    assert not (fo / "prompts.parquet").exists(), "sample is frozen"
    el = pd.read_parquet(OUT / "index/eligible.parquet")
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    rows = []
    for cell, d in el.groupby("cell"):
        d = d.sample(frac=1.0, random_state=SAMPLE_SEED).drop_duplicates("family")
        d = d.assign(rank=d.groupby("source").cumcount()).sort_values(["rank", "source"], kind="stable")
        got = 0
        for x in d.itertuples():
            if got == fz["n_per_cell"]:
                break
            try:
                tp = template_positions(tok, x.prompt)
            except ValueError:
                continue
            assert tok.decode(tp.input_ids[tp.t_inst + 1 :]) == SPEC.template_tail
            rows.append({"prompt_id": x.prompt_id, "prompt": x.prompt, "source": x.source, "family": x.family, "cell": cell, "set": "EST",
                         "t_inst": tp.t_inst, "n_tokens": len(tp.input_ids)})  # fmt: skip
            got += 1
        assert got == fz["n_per_cell"], (cell, got)
    p = pd.DataFrame(rows)
    assert p.prompt_id.is_unique and p.family.is_unique
    dev = pd.read_parquet(DEV)
    assert not set(p.prompt_id) & set(dev.prompt_id) and not set(p.prompt.map(norm)) & set(dev.prompt.map(norm))
    p.to_parquet(fo / "prompts.parquet", index=False)
    rep = {"prompts_sha256": sha(fo / "prompts.parquet"), "n": p.groupby("cell").size().to_dict(),
           "sources": pd.crosstab(p.cell, p.source).to_dict("index"), "max_tokens": int(p.n_tokens.max())}  # fmt: skip
    (fo / "sample.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps(rep, default=int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("index", "smoke", "loc", "gen", "judge", "score", "power", "freeze", "sample"), required=True)
    ap.add_argument("--split", choices=("smoke", "dev", "conf"), default="dev")
    ap.add_argument("--cell", choices=tuple(SIGN))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"index": phase_index, "smoke": phase_smoke, "loc": lambda: phase_loc(a.smoke), "gen": lambda: phase_gen(a.split, a.cell),
     "judge": lambda: phase_judge(a.split), "score": lambda: phase_score(a.split), "power": phase_power, "freeze": phase_freeze,
     "sample": phase_sample}[a.phase]()  # fmt: skip
