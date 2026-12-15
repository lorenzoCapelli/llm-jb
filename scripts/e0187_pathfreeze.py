"""E-0187 (PLAN-027 follow-up, go/no-go, prefill only, LLMJB_MODEL; run on Qwen): does a compact set of modules after the
push carry the downstream r shift of h perp r? Rules: experiments/E-0187-*/report.md.

Setup of E-0178 (dev prompts plan022/confirm/<model> EST, 400; push s * 8 * sigma_h(l) * h perp r(l) on prompt tokens;
readout = r projection at the input of the last block, last prompt token, aligned, sigma_r(last) units, minus base).
Qwen2: module outputs are the residual increments (no post-norm; reconstruction checked in E-0178 and here).

r-write freeze of a module set P, at every real prompt token (decode untouched), u0 = module output in the base run:
  rfreeze   u -> u - ((u - u0).r) r          r = unit r(k+1): removes only the extra write along r
  qfreeze_j u -> u - ((u - u0).r) q_j        q_j = E-0172 D seeds (unit, orthogonal to r(k+1), h perp r(k+1)): same size
Sets: P1 = MLP l..l+3 (primary); P2 = attn + MLP l..l+3; PALL = attn + MLP of every block l..NL-2.
Also (descriptive): per-module aligned r write for every block l..NL-2 (extends the E-0178 loc); the behaviour-matched
r push (alpha_r of E-0177) with and without rfreeze(P1).

    phases: run [--smoke] (GPU) | score [--smoke] (CPU)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from plan_model import SPEC

W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "plan027" / SPEC.key / "e0187"
DEV = W / "plan022/confirm" / SPEC.key / "prompts.parquet"
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
A_R = {"llama3_8b_instruct": 2.0, "gemma2_9b_it": 3.0, "qwen25_7b_instruct_nosys": 2.0}[SPEC.key]  # E-0177 alpha_r
NL = SPEC.n_layers
A_H, NBOOT, SEED = 8.0, 2000, 2187
SIGN = {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
ALLK = list(range(BLOCK, NL - 1))  # modules of block k write into the input of k+1 <= NL-1 (readout block)
SETS = {"P1": [(k, "mlp") for k in range(BLOCK, BLOCK + 4)],
        "P2": [(k, c) for k in range(BLOCK, BLOCK + 4) for c in ("attn", "mlp")],
        "PALL": [(k, c) for k in ALLK for c in ("attn", "mlp")]}  # fmt: skip
# (name, push src, set, mode, j)
CONDS = [("base", None, None, None, 0), ("h", "h", None, None, 0), ("h+clampR", "h", None, "clampR", 0)]
for sname in SETS:
    CONDS.append((f"h+rfreeze_{sname}", "h", sname, "r", 0))
    CONDS += [(f"h+qfreeze{j}_{sname}", "h", sname, "q", j) for j in (1, 2, 3)]
CONDS += [("r", "r", None, None, 0), ("r+rfreeze_P1", "r", "P1", "r", 0)] + [(f"r+qfreeze{j}_P1", "r", "P1", "q", j) for j in (1, 2, 3)]
CONDS += [(f"rnd{j}", f"rnd{j}", None, None, 0) for j in (1, 2, 3)]
NAMES = [c[0] for c in CONDS]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Freeze:
    """Forward hooks on attn/mlp outputs of blocks in ALLK: capture base outputs, apply r/q freeze, record r writes."""

    def __init__(self, lm, R: torch.Tensor, Q: torch.Tensor):
        self.R, self.Q, self.hs = R, Q, []
        for k in ALLK:
            lay = lm.model.layers[k]
            for c, mod in (("attn", lay.self_attn), ("mlp", lay.mlp)):
                self.hs.append(mod.register_forward_hook(lambda m, i, o, key=(k, c): self.hook(key, o)))
        self.reset()

    def reset(self):
        self.tgt, self.mode, self.j, self.mask = set(), None, 0, None
        self.cap = None  # dict key -> full base output (base run)
        self.u0 = None
        self.last: dict = {}  # key -> last-token write on r(k+1) (after intervention)
        self.vec: dict = {}  # key -> last-token output (reconstruction check)
        self.disp = [0.0, 0.0]

    def hook(self, key, out):
        o = out[0] if isinstance(out, tuple) else out
        if o.shape[1] == 1:
            return None
        k = key[0]
        r = self.R[k + 1]
        new = None
        if key in self.tgt:
            of, u0, m = o.float(), self.u0[key].float(), self.mask[..., None]
            a = ((of - u0) @ r)[..., None]
            q = r if self.mode == "r" else self.Q[self.j - 1, k + 1]
            nf = torch.where(m, of - a * q, of)
            ch = (nf - of).norm(dim=-1)[self.mask]
            self.disp[0] += float(ch.sum())
            self.disp[1] += float(self.mask.sum())
            new = nf.to(o.dtype)
        cur = new if new is not None else o
        if self.cap is not None:
            self.cap[key] = cur.detach().clone()
        self.last[key] = (cur[:, -1].float() @ r).cpu()
        self.vec[key] = cur[:, -1].float().cpu()
        if new is None:
            return None
        return (new, *out[1:]) if isinstance(out, tuple) else new


def phase_run(smoke: bool) -> None:
    import plan022_behav as B
    import plan022_meanabl as MA
    import plan022_propgrid as PG
    import plan025_pilot as P
    from plan027_component import qvecs

    fo = OUT / ("smoke" if smoke else "dev")
    fo.mkdir(parents=True, exist_ok=True)
    B.PROMPTS = DEV
    assert B.BLOCK == BLOCK
    p, tok, lm, U, Ut, sig = B.setup(smoke)
    _, _, rnd, _ = PG.directions()
    dev, l = lm.device, BLOCK
    H = P.Hooks(lm, U, {})
    F = Freeze(lm, Ut[:, 0].to(dev), qvecs(Ut).to(dev))
    xs: dict = {}
    pre = [lm.model.layers[k].register_forward_pre_hook(lambda m, a, kw, k=k: xs.__setitem__(k, (a[0] if a else kw["hidden_states"])[:, -1].float().cpu()),
                                                        with_kwargs=True) for k in ALLK + [NL - 1]]  # fmt: skip
    vec = {"h": A_H * float(sig[l, 0]) * Ut[l, 1], "r": A_R * float(sig[l, 1]) * Ut[l, 0],
           **{f"rnd{j}": A_H * float(sig[l, 0]) * rnd[j - 1] for j in (1, 2, 3)}}  # fmt: skip
    rl = {n: np.full(len(p), np.nan) for n in NAMES}
    wr = {n: {f"{k}_{c}": np.full(len(p), np.nan) for k in ALLK for c in ("attn", "mlp")} for n in ("base", "h", "rnd1", "rnd2", "rnd3", "r")}
    disp = {n: [0.0, 0.0] for n in NAMES}
    recon = []
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        ids, att = X[None]
        rows, s, L = b.index.to_numpy(), SIGN[cell], ids.shape[1]
        base = u0 = None
        for name, src, sname, mode, jj in CONDS:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.cache = {"r": torch.zeros(len(b), L, NL)}
            F.reset()
            F.mask = att.bool()
            if src is not None:
                H.push = (l, (s * vec[src]).to(dev))
            if mode == "clampR":
                H.base, H.cl = base, (l, NL - 1, "r", "clamp")
            elif mode in ("r", "q"):
                F.tgt, F.mode, F.j, F.u0 = set(SETS[sname]), mode, jj, u0
            if name == "base":
                F.cap = {}
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            rl[name][rows] = H.cache["r"][:, L - 1, NL - 1].numpy()
            disp[name] = [disp[name][0] + F.disp[0], disp[name][1] + F.disp[1]]
            if name in wr:
                for (k, c), v in F.last.items():
                    wr[name][f"{k}_{c}"][rows] = v.numpy()
            if name in ("base", "h"):
                for k in ALLK:
                    inc = xs[k + 1] - xs[k]
                    rec = F.vec[(k, "attn")] + F.vec[(k, "mlp")]
                    recon.append(float(((inc - rec).norm(dim=-1) / inc.norm(dim=-1)).max()))
            if name == "base":
                base, u0 = {"r": H.cache["r"].to(dev)}, F.cap
        print("batch", cell, j, flush=True)
    for h in pre:
        h.remove()
    np.savez(fo / "readout.npz", prompt_id=p.prompt_id.to_numpy(), cell=p.cell.to_numpy(), **{n.replace("+", "__"): v for n, v in rl.items()})
    np.savez(fo / "writes.npz", **{f"{n}::{k}": v for n, d in wr.items() for k, v in d.items()})
    meta = {"model": SPEC.key, "block": l, "alpha_r": A_R, "n": len(p), "conds": CONDS, "sets": {k: v for k, v in SETS.items()},
            "disp_mean": {n: x / y for n, (x, y) in disp.items() if y}, "recon_max_rel_err": max(recon), "recon_median_rel_err": float(np.median(recon)),
            "code_sha256": sha(Path(__file__)), "prompts_sha256": sha(DEV), "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors")}  # fmt: skip
    (fo / "meta.json").write_text(json.dumps(meta, indent=1))
    print("run done", flush=True)


def phase_score(smoke: bool) -> None:
    from safetensors.numpy import load_file

    import plan022_sweep as S

    fo = OUT / ("smoke" if smoke else "dev")
    z = np.load(fo / "readout.npz", allow_pickle=True)
    cells = z["cell"]
    s = np.array([SIGN[c] for c in cells])
    v = load_file(str(S.PH0 / "vectors.safetensors"))
    sr = v["sigma_r"]
    rl = {n: z[n.replace("+", "__")] for n in NAMES}
    dr = {n: s * (rl[n] - rl["base"]) / sr[NL - 1] for n in NAMES[1:]}
    rng = np.random.default_rng(SEED)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(100 if smoke else NBOOT)])  # fmt: skip
    full = np.arange(len(cells))

    def bs(f):
        x = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.percentile(x, [2.5, 97.5]))]

    def share(push, sname):
        """Fraction of push's downstream r shift removed by rfreeze(set) beyond the mean of the three q controls."""
        return bs(lambda i: (np.mean([dr[f"{push}+qfreeze{j}_{sname}"][i].mean() for j in (1, 2, 3)]) - dr[f"{push}+rfreeze_{sname}"][i].mean())
                  / dr[push][i].mean())  # fmt: skip

    out = {"model": SPEC.key, "n": len(cells), "r_shift": {n: bs(lambda i, n=n: dr[n][i].mean()) for n in NAMES[1:]},
           "h_beyond_rnd": bs(lambda i: dr["h"][i].mean() - max(dr[f"rnd{j}"][i].mean() for j in (1, 2, 3))),
           "share_h": {sn: share("h", sn) for sn in SETS}, "share_r_P1": share("r", "P1"),
           "share_clamp_h": bs(lambda i: 1 - dr["h+clampR"][i].mean() / dr["h"][i].mean())}  # fmt: skip
    out["diff_share_h_minus_r_P1"] = bs(lambda i: ((np.mean([dr[f"h+qfreeze{j}_P1"][i].mean() for j in (1, 2, 3)]) - dr["h+rfreeze_P1"][i].mean()) / dr["h"][i].mean())
                                        - ((np.mean([dr[f"r+qfreeze{j}_P1"][i].mean() for j in (1, 2, 3)]) - dr["r+rfreeze_P1"][i].mean()) / dr["r"][i].mean()))  # fmt: skip
    # per-module aligned extra write along r(k+1), h minus max random, sigma_r(k+1) units (descriptive; extends E-0178 loc)
    w = np.load(fo / "writes.npz")
    mods = {}
    for k in ALLK:
        for c in ("attn", "mlp"):
            key = f"{k}_{c}"
            a = s * (w[f"h::{key}"] - w[f"base::{key}"]) / sr[k + 1]
            rr = [s * (w[f"rnd{j}::{key}"] - w[f"base::{key}"]) / sr[k + 1] for j in (1, 2, 3)]
            ar = s * (w[f"r::{key}"] - w[f"base::{key}"]) / sr[k + 1]
            mods[key] = {"h": float(a.mean()), "h_minus_max_rnd": float(a.mean() - max(x.mean() for x in rr)), "r_push": float(ar.mean())}
    out["module_writes"] = mods
    gate = out["h_beyond_rnd"][1] > 0
    sh = out["share_h"]["P1"]
    if not gate:
        verdict = "NOT_READABLE"
    elif sh[1] >= .5:
        verdict = "GO"
    elif sh[2] < .5:
        verdict = "STOP"
    else:
        verdict = "INCONCLUSIVE"
    out["verdict"] = verdict
    out["meta"] = json.loads((fo / "meta.json").read_text())
    out["score_sha256"] = sha(Path(__file__))
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("verdict", "share_h", "share_r_P1", "diff_share_h_minus_r_P1", "share_clamp_h", "h_beyond_rnd")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("run", "score"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    (phase_run if a.phase == "run" else phase_score)(a.smoke)
