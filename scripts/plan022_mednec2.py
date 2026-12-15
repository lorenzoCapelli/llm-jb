"""PLAN-022 / E-0166: E-0164 (mediation and necessity of h perp r and r) on Llama with the two-token endpoint of E-0165.

Same conditions, hooks, statistics and preregistered rules as E-0164 (scripts/plan022_mednec.py; score phase reused
unchanged). Only the endpoint differs: lo2 = log P(refusal keys) - log P(compliance keys), keys (t1) or (t1, t2) frozen by
E-0165 (plan022/lodds2/<model>/full/metrics.json), exact from the full distributions. For each first token a that opens a
two-token key, one forward on prompt + a (logits at the last two positions). The push acts on prompt tokens only (as in
the sweep's generation); clamp and ablation act on every real token including a (E-0165 preregistration); the clamp
baseline for a is cached from the unsteered pass on the same prompt + a.

    phases: gen (GPU, [--smoke]) | score (CPU, [--smoke])
"""
from __future__ import annotations

import argparse
import json
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_mednec as M
import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/mednec2") / SPEC.key
LODDS2 = Path("/mounts/work/lorenzo/llm-jb/plan022/lodds2") / SPEC.key / "full/metrics.json"
NL = SPEC.n_layers


class Hooks2(M.Hooks):
    """E-0164 hooks with a separate push mask (prompt tokens only); clamp/ablation use self.mask (all real tokens)."""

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


def keys() -> tuple[list, list]:
    lod = json.loads(LODDS2.read_text())
    assert lod["PASS"], "E-0165 validation failed for this model: not studied (preregistered rule)"
    return [literal_eval(k) for k in lod["ref_keys"]], [literal_eval(k) for k in lod["comp_keys"]]


def lo_from(lp1: torch.Tensor, lp2: dict[int, torch.Tensor], ref: list, comp: list) -> torch.Tensor:
    def lp_set(ks):
        terms = [lp1[:, a] if b < 0 else lp1[:, a] + lp2[a][:, b] for a, b in ks]
        return torch.logsumexp(torch.stack(terms, -1), -1)

    return lp_set(ref) - lp_set(comp)


def phase_gen(smoke: bool, only: str | None = None) -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    ref, comp = keys()
    A2 = sorted({a for a, b in ref + comp if b >= 0})
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    adm = PG.admitted()
    conds = M.conditions(adm, smoke)
    Ut, sig, rnd, _ = PG.directions()
    g, nz = torch.Generator(), []
    for s in M.NSEEDS:
        g.manual_seed(s)
        z = torch.randn(Ut.shape[-1], generator=g)
        nz.append(z / z.norm())
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    U = {"r": Ut[:, 0].to(dev), "h": Ut[:, 1].to(dev), "N1": nz[0].expand(NL, -1).to(dev), "N2": nz[1].expand(NL, -1).to(dev)}
    H = Hooks2(lm, U)
    runs = A2 if A2 else [None]  # one forward per first token of a two-token key (prompt only if none)
    lo = np.full((len(conds), len(p)), np.nan)
    for cell, sub in p.groupby("cell", sort=True):
        if only and cell != only:
            continue
        for j in range(0, len(sub), S.BATCH):
            b = sub.iloc[j : j + S.BATCH]
            seqs = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, seqs))
            pads = [L - len(x) for x in seqs]
            inp = torch.tensor([[pad] * a + x for a, x in zip(pads, seqs)], device=dev)
            att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, seqs)], device=dev)
            one = torch.ones_like(att[:, :1])
            X = {a: (torch.cat([inp, a * one], 1) if a is not None else inp, torch.cat([att, one], 1) if a is not None else att)
                 for a in runs}  # fmt: skip
            s, rows, base = S.SIGN[cell], b.index.to_numpy(), {}
            for ci, (name, l, src) in enumerate(conds):
                lp1, lp2 = None, {}
                for a in runs:
                    x_ids, x_att = X[a]
                    H.reset()
                    H.mask = x_att.float()
                    H.pmask = torch.cat([att, 0 * one], 1).float() if a is not None else att.float()
                    if name == "base":
                        H.cache = {n: torch.zeros(len(b), x_ids.shape[1], NL) for n in U}
                    else:
                        H.base = base[a]
                        if name.startswith("abl_"):
                            H.ab = (l, name[4:])
                        else:
                            c = name.split(":")[1]
                            v = rnd[int(c[3]) - 1] if c.startswith("rnd") else (Ut[l, 1] if src == "h" else Ut[l, 0])
                            H.push = (l, (s * M.ALPHA * float(sig[l, 0 if src == "h" else 1]) * v).to(dev))
                            if "+clamp" in c:
                                xx = c.split("clamp")[1]
                                H.cl = (l, ("r" if src == "h" else "h") if xx == "X" else xx)
                    with torch.inference_mode():
                        o = lm(input_ids=x_ids, attention_mask=x_att, position_ids=(x_att.cumsum(-1) - 1).clamp_min(0),
                               use_cache=False, logits_to_keep=2 if a is not None else 1)  # fmt: skip
                    lg = torch.log_softmax(o.logits.float(), -1)
                    if lp1 is None:  # first-token distribution: position before a (identical across a, causal)
                        lp1 = lg[:, 0] if a is not None else lg[:, -1]
                    if a is not None:
                        lp2[a] = lg[:, 1]
                    if name == "base":
                        base[a] = {n: t.to(dev) for n, t in H.cache.items()}
                lo[ci, rows] = lo_from(lp1, lp2, ref, comp).cpu().numpy()
            print(cell, j, flush=True)
    p[["prompt_id", "cell", "source"]].to_parquet(folder / "prompts.parquet", index=False)  # identical for every shard
    meta = {"model": SPEC.key, "admitted": adm, "conds": conds, "alpha": M.ALPHA, "n": len(p), "A2": A2,
            "code_sha256": M.sha(Path(__file__)), "mednec_code_sha256": M.sha(Path(M.__file__)),
            "lodds2_metrics_sha256": M.sha(LODDS2), "vectors_sha256": M.sha(S.PH0 / "vectors.safetensors")}  # fmt: skip
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    if only:  # shard: rows of one cell (NaN elsewhere); merged into lo.npy by the merge phase
        np.save(folder / f"lo_{only}.npy", lo)
        print("shard done", only, flush=True)
        return
    np.save(folder / "lo.npy", lo)
    print("gen done", lo.shape, flush=True)


def merge(smoke: bool) -> None:
    """Combine per-cell shards (each NaN outside its cell) into lo.npy; write prompts and meta (gen without --cell)."""
    folder = OUT / ("smoke" if smoke else "full")
    parts = [np.load(folder / f"lo_{c}.npy") for c in ("BC", "BR", "HC", "HR")]
    lo = np.full(parts[0].shape, np.nan)
    for x in parts:
        ok = ~np.isnan(x)
        assert not np.any(ok & ~np.isnan(lo)), "overlapping shards"
        lo[ok] = x[ok]
    assert not np.isnan(lo).any(), "missing rows"
    np.save(folder / "lo.npy", lo)
    print("merged", lo.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "merge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase == "gen":
        phase_gen(a.smoke, a.cell)
    elif a.phase == "merge":
        merge(a.smoke)
    else:
        M.OUT = OUT  # E-0164 score phase, unchanged, on this folder
        M.phase_score(a.smoke)
