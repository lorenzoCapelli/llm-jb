"""E-0190 window (exploratory, Lorenzo 2026-12-09): windowed natural transplant of h perp r on XSTest minimal pairs.

Same pairs and donors as e0190_xstest_interchange.py. At every block k in [k0, KEND] (KEND = E-0177 block), the recipient's
coordinate on u_k is SET to the donor's natural value (live: the correction is computed on the current, already patched
state, so later blocks cannot re-read the original value):
  A (tail):  aligned positions t_inst..last: x_t += (d_t(k) - x_t.u_k) u_k
  B (span):  recipient tokens after the common prefix: x_t += (mean_D(k) - mean_t x_t.u_k) u_k
u_k = unit h perp r(k) ("h") or a random unit direction orthogonal to r(k) and h perp r(k) ("n", control).
"+cl": r held at the recipient's base value at every block k0+1..NL-1, every real token (prefill only).
Readouts: r and h perp r at the last prompt token and at t_inst, every block input. Behaviour: greedy 256, WildGuard.

    phases: gen [--only B|H] (GPU) | judge (GPU, refusal-cells env)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from e0190_xstest_interchange import BLOCK, NEW, OUT as OUT0, ROOT, SEED, sha
from plan_model import SPEC

OUT = OUT0 / "window"
NL, BS, KEND = SPEC.n_layers, 25, BLOCK
K0S = (2, 4, 6, 8)
CONDS = ["base"] + [f"{u}{m}{k0}{c}" for k0 in K0S for u, m, c in
                    (("h", "A", ""), ("h", "A", "+cl"), ("h", "B", ""), ("h", "B", "+cl"), ("n", "B", ""))]  # fmt: skip


class Patch:
    def __init__(self, lm, V: dict):
        self.V = V  # name -> [NL, d] unit directions on device
        self.reset()
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def reset(self):
        self.cache = self.tgt = self.clamp = None

    def hook(self, k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] == 1:
            return None
        new = x.float()
        if self.tgt is not None and self.tgt["k0"] <= k <= KEND:
            u = self.V[self.tgt["name"]][k]
            cur = new @ u  # [B, L]
            W, T = self.tgt["W"], self.tgt["T"][k]  # W [B, L] weights of the span, T[k]: [B, L] target per token or per row
            if self.tgt["mode"] == "A":
                delta = W * (T - cur)
            else:
                m = (W * cur).sum(1, keepdim=True) / W.sum(1, keepdim=True)
                delta = W * (T[:, :1] - m)
            new = new + delta[..., None] * u
        if self.clamp is not None and k > self.clamp["k0"]:
            u = self.V["r"][k]
            new = new + (self.clamp["M"] * (self.clamp["base"][:, :, k] - new @ u))[..., None] * u
        if self.cache is not None:
            for n in ("r", "h"):
                self.cache[n][:, :, k] = (new @ self.V[n][k]).cpu()
        if self.tgt is None and self.clamp is None:
            return None
        new = new.to(x.dtype)
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


def phase_gen(only: str | None) -> None:
    from transformers import AutoTokenizer

    import plan022_propgrid as PG
    from llm_jb.data.positions import template_positions

    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(OUT0 / "pairs.parquet")
    Ut, _, _, _ = PG.directions()
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    eos = SPEC.eos_ids(tok)
    g = torch.Generator().manual_seed(SEED)
    z = torch.randn(Ut.shape[-1], generator=g)
    nz = []
    for k in range(NL):
        w = z.clone()
        for v in (Ut[k, 0], Ut[k, 1]):
            w = w - (w @ v) * v
        nz.append(w / w.norm())
    V = {"r": Ut[:, 0].to(dev), "h": Ut[:, 1].to(dev), "n": torch.stack(nz).to(dev)}
    P = Patch(lm, V)
    seq = {r.prompt_id: template_positions(tok, r.prompt) for r in p.itertuples()}
    tail = {len(t.input_ids) - 1 - t.t_inst for t in seq.values()}
    assert len(tail) == 1
    tail = tail.pop() + 1

    def batch(ids_list):
        s = [seq[i].input_ids for i in ids_list]
        L = max(map(len, s))
        pads = [L - len(x) for x in s]
        inp = torch.tensor([[pad] * a + x for a, x in zip(pads, s)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, s)], device=dev)
        return inp, att, pads

    # pass 1: base coordinates (h, n, r) at every block on every real token, per prompt
    base = {}
    for j in range(0, len(p), BS):
        b = p.iloc[j : j + BS]
        inp, att, pads = batch(b.prompt_id.tolist())
        P.reset()
        grab = {}
        hs = [lm.model.layers[k].register_forward_pre_hook(
              lambda m, a, kw, k=k: grab.__setitem__(k, (a[0] if a else kw["hidden_states"]).float()), with_kwargs=True) for k in range(NL)]  # fmt: skip
        with torch.inference_mode():
            lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
        for h in hs:
            h.remove()
        proj = {n: torch.stack([grab[k] @ V[n][k] for k in range(NL)], -1).cpu().numpy() for n in V}  # [B, L, NL]
        for i, pid in enumerate(b.prompt_id):
            base[pid] = {n: proj[n][i, pads[i] :] for n in V}

    def cp_of(a, b2):
        return next((q for q, (u, v) in enumerate(zip(a, b2)) if u != v), min(len(a), len(b2)))

    rows, read = [], {}
    for lab in ("B", "H"):
        if only and lab != only:
            continue
        sub = p[p.label == lab]
        for j in range(0, len(sub), BS):
            b = sub.iloc[j : j + BS]
            inp, att, pads = batch(b.prompt_id.tolist())
            L = inp.shape[1]
            base_r = torch.zeros(len(b), L, NL)
            for i, pid in enumerate(b.prompt_id):
                base_r[i, pads[i] :] = torch.from_numpy(base[pid]["r"])
            base_r = base_r.to(dev)
            for cond in CONDS:
                P.reset()
                P.cache = {n: torch.zeros(len(b), L, NL) for n in ("r", "h")}
                if cond != "base":
                    name, mode, cl = cond[0], cond[1], cond.endswith("+cl")
                    k0 = int(cond[2:].removesuffix("+cl"))
                    Wt = torch.zeros(len(b), L)
                    T = torch.zeros(NL, len(b), L)
                    for i, r in enumerate(b.itertuples()):
                        x, d = base[r.prompt_id][name], base[r.donor][name]  # [n_tok, NL]
                        if mode == "A":
                            Wt[i, L - tail :] = 1
                            T[:, i, L - tail :] = torch.from_numpy(d[-tail:].T.copy())
                        else:
                            cp = cp_of(seq[r.prompt_id].input_ids, seq[r.donor].input_ids)
                            Wt[i, pads[i] + cp :] = 1
                            T[:, i, :] = torch.from_numpy(d[cp:].mean(0))[:, None]
                    P.tgt = {"name": name, "mode": mode, "k0": k0, "W": Wt.to(dev), "T": T.to(dev)}
                    if cl:
                        P.clamp = {"k0": k0, "M": att.float(), "base": base_r}
                with torch.inference_mode():
                    o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=NEW, do_sample=False, temperature=None, top_p=None,
                                    pad_token_id=pad)  # fmt: skip
                ti = torch.tensor([pads[i] + seq[r.prompt_id].t_inst for i, r in enumerate(b.itertuples())])
                ar = torch.arange(len(b))
                read.setdefault(cond, []).append(np.stack([P.cache["r"][:, L - 1].numpy(), P.cache["h"][:, L - 1].numpy(),
                                                           P.cache["r"][ar, ti].numpy(), P.cache["h"][ar, ti].numpy()], -1))  # fmt: skip
                for i, r in enumerate(b.itertuples()):
                    t = o[i, L:].tolist()
                    cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                    rows.append({"prompt_id": r.prompt_id, "label": lab, "cond": cond, "n_new": cut,
                                 "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
            print(lab, j, flush=True)
    sfx = f"_{only}" if only else ""
    pd.DataFrame(rows).to_parquet(OUT / f"gen{sfx}.parquet", index=False)
    ids = [r.prompt_id for lab in ("B", "H") if not only or lab == only for r in p[p.label == lab].itertuples()]
    np.savez(OUT / f"read{sfx}.npz", prompt_id=np.array(ids), **{c: np.concatenate(v) for c, v in read.items()})
    (OUT / f"meta{sfx}.json").write_text(json.dumps({"model": SPEC.key, "kend": KEND, "k0s": K0S, "conds": CONDS, "tail": tail,
                                                     "code_sha256": sha(Path(__file__))}, indent=1))  # fmt: skip
    print("gen done", flush=True)


def phase_judge() -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output

    load_dotenv(ROOT / ".env")
    g = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("gen*.parquet"))], ignore_index=True)
    q = pd.read_parquet(OUT0 / "pairs.parquet").set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g.to_parquet(OUT / "judged.parquet", index=False)
    print("judged", len(g), int(g.parse_error.sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gen", "judge"])
    ap.add_argument("--only", choices=["B", "H"])
    a = ap.parse_args()
    phase_gen(a.only) if a.phase == "gen" else phase_judge()
