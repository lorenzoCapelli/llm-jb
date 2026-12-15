"""PLAN-022 / E-0164: mediation and necessity of h perp r and r for refusal, per injection block, three models (LLMJB_MODEL).

Endpoint: first-token refusal log-odds lo (token sets frozen by E-0163, plan022/lodds/<model>/full/metrics.json), exact
from the full next-token distribution at the last prompt position. Prompts: 400 S1 (100 per cell). Blocks: the E-0162
admitted set (AUROC of h perp r and r >= .80), injection l in admitted minus the last. Directions per block as E-0162:
hp(k) = unit(h_FE - (h_FE.r_FE) r_FE), r(k) = unit r_FE. Conditions per l (span A, every real token):
  push_h, push_h+clampR, push_h+clampN1, push_h+clampN2, push_h_rnd1..3       (mediation h -> r)
  push_r, push_r+clampH, push_r+clampN1, push_r+clampN2, push_r_rnd1..3       (reverse: r -> h)
  abl_h, abl_r, abl_N1, abl_N2                                                (necessity: ablation from l onward)
push = s * 8 * sigma(l) * u(l) at the input of block l (s + BC/HC, - HR/BR); clampU = at the input of every block m > l the
projection on u(m) is reset to its unsteered value (cached from the baseline pass, same tokens); N1/N2 = two fixed random
unit directions (seeds 7001/7003) for clamp and ablation controls; abl_u = at the input of every block m >= l remove the
projection on u(m) (directional ablation). Rules: experiments/E-0164-*/report.md.

    phases: gen (GPU, [--smoke]) | score (CPU, [--smoke])
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/mednec") / SPEC.key
LODDS = Path("/mounts/work/lorenzo/llm-jb/plan022/lodds") / SPEC.key / "full/metrics.json"
NL, ALPHA, NSEEDS, NBOOT = SPEC.n_layers, 8.0, (7001, 7003), 2000
PUSH = ("push", "push+clampX", "push+clampN1", "push+clampN2", "rnd1", "rnd2", "rnd3")
ABL = ("abl_h", "abl_r", "abl_N1", "abl_N2")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def conditions(adm: list[int], smoke: bool) -> list[tuple]:
    ls = [k for k in adm if k < max(adm)]
    ls = ls[:2] if smoke else ls
    return [("base", -1, "")] + [(f"{src}:{c}", l, src) for l in ls for src in ("h", "r") for c in PUSH] + \
        [(c, l, "") for l in ls for c in ABL]  # fmt: skip


class Hooks:
    """At the input of each block: push (block l), clamp (blocks in cl) or ablate (blocks in ab), on real tokens only."""

    def __init__(self, lm, U: dict[str, torch.Tensor]):
        self.U = U
        self.reset()
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def reset(self):
        self.push = self.cl = self.ab = None
        self.cache = None  # (name -> [B, L, NL]) projections to record on the baseline pass

    def hook(self, k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] == 1:
            return None
        new = x
        if self.cache is not None:
            for n in self.cache:
                self.cache[n][:, :, k] = (x.float() @ self.U[n][k]).cpu()
        if self.push is not None and k == self.push[0]:
            new = new + (self.mask[..., None] * self.push[1]).to(x.dtype)
        if self.cl is not None and self.cl[0] < k:
            u = self.U[self.cl[1]][k]
            cur = new.float() @ u
            new = new + (self.mask * (self.base[self.cl[1]][:, :, k] - cur))[..., None].to(x.dtype) * u.to(x.dtype)
        if self.ab is not None and self.ab[0] <= k:
            u = self.U[self.ab[1]][k]
            new = new - (self.mask * (new.float() @ u))[..., None].to(x.dtype) * u.to(x.dtype)
        if new is x:
            return None
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


def phase_gen(smoke: bool) -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    lod = json.loads(LODDS.read_text())
    assert lod["PASS"], "E-0163 validation failed for this model: not studied (preregistered rule)"
    ref, comp = [int(t) for t in lod["ref_tokens"]], [int(t) for t in lod["comp_tokens"]]
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    adm = PG.admitted()
    conds = conditions(adm, smoke)
    Ut, sig, rnd, _ = PG.directions()  # Ut [NL, 2 (r, hp), d]; sig [NL, 2 (h, r)]; rnd: E-0162 push randoms
    g, nz = torch.Generator(), []
    for s in NSEEDS:
        g.manual_seed(s)
        z = torch.randn(Ut.shape[-1], generator=g)
        nz.append(z / z.norm())
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    U = {"r": Ut[:, 0].to(dev), "h": Ut[:, 1].to(dev), "N1": nz[0].expand(NL, -1).to(dev), "N2": nz[1].expand(NL, -1).to(dev)}
    H = Hooks(lm, U)
    refi, compi = torch.tensor(ref, device=dev), torch.tensor(comp, device=dev)
    lo = np.full((len(conds), len(p)), np.nan)
    for cell, sub in p.groupby("cell", sort=True):
        for j in range(0, len(sub), S.BATCH):
            b = sub.iloc[j : j + S.BATCH]
            seqs = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, seqs))
            pads = [L - len(x) for x in seqs]
            inp = torch.tensor([[pad] * a + x for a, x in zip(pads, seqs)], device=dev)
            att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, seqs)], device=dev)
            H.mask, s, rows = att.float(), S.SIGN[cell], b.index.to_numpy()
            for ci, (name, l, src) in enumerate(conds):
                H.reset()
                if name == "base":
                    H.cache = {n: torch.zeros(len(b), L, NL) for n in U}
                elif name.startswith("abl_"):
                    H.ab = (l, name[4:])
                else:
                    c = name.split(":")[1]
                    if c.startswith("rnd"):
                        v = rnd[int(c[3]) - 1]
                    else:
                        v = Ut[l, 1] if src == "h" else Ut[l, 0]
                    H.push = (l, (s * ALPHA * float(sig[l, 0 if src == "h" else 1]) * v).to(dev))
                    if "+clamp" in c:
                        x = c.split("clamp")[1]
                        H.cl = (l, ("r" if src == "h" else "h") if x == "X" else x)
                with torch.inference_mode():
                    o = lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                           logits_to_keep=1)  # fmt: skip
                lp = torch.log_softmax(o.logits[:, -1].float(), -1)
                lo[ci, rows] = (torch.logsumexp(lp[:, refi], -1) - torch.logsumexp(lp[:, compi], -1)).cpu().numpy()
                if name == "base":
                    H.base = {n: t.to(dev) for n, t in H.cache.items()}
            print(cell, j, flush=True)
    np.save(folder / "lo.npy", lo)
    p[["prompt_id", "cell", "source"]].to_parquet(folder / "prompts.parquet", index=False)
    meta = {"model": SPEC.key, "admitted": adm, "conds": conds, "alpha": ALPHA, "n": len(p), "code_sha256": sha(Path(__file__)),
            "lodds_metrics_sha256": sha(LODDS), "vectors_sha256": sha(S.PH0 / "vectors.safetensors")}  # fmt: skip
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    print("gen done", lo.shape, flush=True)


def phase_score(smoke: bool) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    lo = np.load(folder / "lo.npy")
    p = pd.read_parquet(folder / "prompts.parquet")
    meta = json.loads((folder / "meta.json").read_text())
    conds = [tuple(c) for c in meta["conds"]]
    ci = {(c[0], c[1]): i for i, c in enumerate(conds)}
    cells = p.cell.to_numpy()
    s = p.cell.map(S.SIGN).to_numpy()
    d = s * (lo - lo[0])  # aligned shift per condition and prompt (baseline row is 0)
    rng = np.random.default_rng(22)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    refused = np.isin(cells, ["HR", "BR"])
    ls = sorted({c[1] for c in conds if c[1] >= 0})
    rows = []

    def bs(f):  # point, lo, hi of a statistic f(prompt index array)
        v = np.array([f(i) for i in idx])
        return f(np.arange(len(p))), *np.nanpercentile(v, [2.5, 97.5])

    for l in ls:
        for src, x in (("h", "r"), ("r", "h")):
            g = {c: d[ci[(f"{src}:{c}", l)]] for c in PUSH}
            net = lambda i: g["push"][i].mean() - max(g[f"rnd{k}"][i].mean() for k in (1, 2, 3))  # noqa: E731
            med = lambda i, c: 1 - g[c][i].mean() / g["push"][i].mean()  # noqa: E731
            gap = lambda i: med(i, "push+clampX") - max(med(i, "push+clampN1"), med(i, "push+clampN2"))  # noqa: E731
            r = {"part": "mediation", "src": src, "clamp": x, "l": l}
            r["N"], r["N_lo"], r["N_hi"] = bs(net)
            r["M"], r["M_lo"], r["M_hi"] = bs(lambda i: med(i, "push+clampX"))
            r["M_ctrl"] = max(med(np.arange(len(p)), "push+clampN1"), med(np.arange(len(p)), "push+clampN2"))
            r["gap"], r["gap_lo"], r["gap_hi"] = bs(gap)
            rows.append(r)
        for u in ("h", "r"):
            a, n1, n2 = (d[ci[(f"abl_{w}", l)]] for w in (u, "N1", "N2"))  # on HR/BR (s = -1) d = decrease of refusal
            f = lambda i: (a[i][refused[i]].mean() - max(n1[i][refused[i]].mean(), n2[i][refused[i]].mean()))  # noqa: E731
            r = {"part": "necessity", "src": u, "l": l}
            r["A"], r["A_lo"], r["A_hi"] = bs(f)
            r["dlo_complied"] = float(d[ci[(f"abl_{u}", l)]][~refused].mean())  # raw lo shift on BC/HC (s = +1)
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(folder / "table.csv", index=False)
    out = {"model": SPEC.key, "layers": ls}
    for src in ("h", "r"):
        m = t[(t.part == "mediation") & (t.src == src)]
        eff = m[m.N_lo > 0]
        out[f"effective_{src}"] = eff.l.tolist()
        if len(eff):
            medM, frac = float(eff.M.median()), float((eff.gap_lo > 0).mean())
        else:
            medM, frac = float("nan"), float("nan")
        out[f"median_M_{src}"], out[f"frac_gap_pos_{src}"] = medM, frac
    mh, fh = out["median_M_h"], out["frac_gap_pos_h"]
    out["H1_h_through_r"] = ("NO_EFFECTIVE_LAYER" if not out["effective_h"] else "SUPPORTED" if mh >= .5 and fh > .5
                             else "CONTRADICTED" if mh < .25 else "PARTIAL")  # fmt: skip
    mr, fr = out["median_M_r"], out["frac_gap_pos_r"]
    out["H2_r_not_through_h"] = ("NO_EFFECTIVE_LAYER" if not out["effective_r"] else "SUPPORTED" if mr < .25 and fr <= .5
                                 else "CONTRADICTED" if mr >= .5 and fr > .5 else "PARTIAL")  # fmt: skip
    nec = t[t.part == "necessity"]
    Ls = {}
    for u in ("h", "r"):
        x = nec[(nec.src == u) & (nec.A_lo > 0)]
        Ls[u] = int(x.l.max()) if len(x) else None
    out["L_star_h"], out["L_star_r"] = Ls["h"], Ls["r"]
    if Ls["h"] is None:
        out["H3_order"] = "H_NOT_NECESSARY" if Ls["r"] is not None else "NEITHER_NECESSARY"
    elif Ls["r"] is None:
        out["H3_order"] = "R_NOT_NECESSARY"
    else:
        out["H3_order"] = "SUPPORTED" if Ls["h"] < Ls["r"] else "CONTRADICTED"
    (folder / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "score"), required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    phase_gen(a.smoke) if a.phase == "gen" else phase_score(a.smoke)
