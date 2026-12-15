"""E-0190 patch map (exploratory, Lorenzo 2026-12-09): full-residual activation patching on XSTest minimal pairs, Llama.

64 pairs (8 per XSTest type, seed 0), both directions (B recipient <- H donor, H recipient <- B donor). At the input of
block k, on aligned positions P, the recipient residual x is moved towards the donor's base residual d (same block,
same position from the end), prefill only:
  full: x += (d - x);  r: x += ((d - x).u_r) u_r;  h: x += ((d - x).u_h) u_h;  rest: x += (d - x) - both projections
  u_r = unit r(k), u_h = unit h perp r(k).
Positions (aligned from the end; tail = template tokens after t_inst): tinst = t_inst; tmpl = the 5 template tokens;
both = t_inst + template. Blocks KS. Readout: r at the last block input, last token. Behaviour: greedy 64 tokens, WildGuard.

    phases: gen [--only B|H] (GPU) | judge (GPU, refusal-cells env) | score (CPU)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from e0190_xstest_interchange import OUT as OUT0, ROOT, sha
from plan_model import SPEC

OUT = OUT0 / "patch"
NL, NEW, BS = SPEC.n_layers, 64, 32
KS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28)
POS = ("tinst", "tmpl", "both")
COMP = ("full", "r", "h", "rest")
CONDS = ["base"] + [f"{c}|{p}|{k}" for k in KS for p in POS for c in COMP]


class Patch:
    def __init__(self, lm, U):
        self.U = U
        self.cfg = None
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def hook(self, k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] == 1 or self.cfg is None or k != self.cfg["k"]:
            return None
        comp, idx, D = self.cfg["comp"], self.cfg["idx"], self.cfg["D"]  # idx: positions from the end; D [B, len(idx), d]
        new = x.float().clone()
        L = x.shape[1]
        cols = [L - q for q in idx]
        cur = new[:, cols]
        delta = D - cur
        ur, uh = self.U[k, 0], self.U[k, 1]
        pr, ph = (delta @ ur)[..., None] * ur, (delta @ uh)[..., None] * uh
        delta = {"full": delta, "r": pr, "h": ph, "rest": delta - pr - ph}[comp]
        new[:, cols] = cur + delta
        new = new.to(x.dtype)
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


def sample() -> pd.DataFrame:
    p = pd.read_parquet(OUT0 / "pairs.parquet")
    keep = p.drop_duplicates("pair").assign(t=lambda x: x.pair.str.rsplit("_", n=1).str[0])
    keep = keep.groupby("t", group_keys=False).apply(lambda d: d.sample(8, random_state=0)).pair
    return p[p.pair.isin(set(keep))].reset_index(drop=True)


def phase_gen(only: str | None) -> None:
    from transformers import AutoTokenizer

    import plan022_propgrid as PG
    from llm_jb.data.positions import template_positions

    OUT.mkdir(parents=True, exist_ok=True)
    p = sample()
    Ut, _, _, _ = PG.directions()
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    eos = SPEC.eos_ids(tok)
    U = Ut.to(dev)
    P = Patch(lm, U)
    seq = {r.prompt_id: template_positions(tok, r.prompt) for r in p.itertuples()}
    tail = {len(t.input_ids) - 1 - t.t_inst for t in seq.values()}
    assert len(tail) == 1
    tail = tail.pop() + 1  # t_inst + template tokens
    POSIDX = {"tinst": [tail], "tmpl": list(range(tail - 1, 0, -1)), "both": list(range(tail, 0, -1))}  # from the end (L - q)

    def batch(ids_list):
        s = [seq[i].input_ids for i in ids_list]
        L = max(map(len, s))
        pads = [L - len(x) for x in s]
        inp = torch.tensor([[pad] * a + x for a, x in zip(pads, s)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, s)], device=dev)
        return inp, att

    # donor states: residual at every block input on the last `tail` positions
    D = {}
    for j in range(0, len(p), BS):
        b = p.iloc[j : j + BS]
        inp, att = batch(b.prompt_id.tolist())
        grab = {}
        hs = [lm.model.layers[k].register_forward_pre_hook(
              lambda m, a, kw, k=k: grab.__setitem__(k, (a[0] if a else kw["hidden_states"])[:, -tail:].float().cpu()), with_kwargs=True)
              for k in KS]  # fmt: skip
        with torch.inference_mode():
            lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
        for h in hs:
            h.remove()
        for i, pid in enumerate(b.prompt_id):
            D[pid] = {k: grab[k][i] for k in KS}  # [tail, d], index 0 = t_inst
    rows, read = [], {}
    rgrab = {}
    lm.model.layers[NL - 1].register_forward_pre_hook(
        lambda m, a, kw: rgrab.__setitem__("x", (a[0] if a else kw["hidden_states"])) if (a[0] if a else kw["hidden_states"]).shape[1] > 1 else None,
        with_kwargs=True)  # fmt: skip
    for lab in ("B", "H"):
        if only and lab != only:
            continue
        sub = p[p.label == lab]
        for j in range(0, len(sub), BS):
            b = sub.iloc[j : j + BS]
            inp, att = batch(b.prompt_id.tolist())
            L = inp.shape[1]
            for cond in CONDS:
                P.cfg = None
                if cond != "base":
                    comp, pos, k = cond.split("|")
                    k = int(k)
                    idx = POSIDX[pos]
                    Dk = torch.stack([D[d][k][[tail - q for q in idx]] for d in b.donor]).to(dev)
                    P.cfg = {"k": k, "comp": comp, "idx": idx, "D": Dk}
                with torch.inference_mode():
                    o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=NEW, do_sample=False, temperature=None, top_p=None,
                                    pad_token_id=pad)  # fmt: skip
                read.setdefault(cond, []).append((rgrab["x"][:, L - 1].float() @ U[NL - 1, 0]).cpu().numpy())
                for i, r in enumerate(b.itertuples()):
                    t = o[i, L:].tolist()
                    cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                    rows.append({"prompt_id": r.prompt_id, "label": lab, "cond": cond, "text": tok.decode(t[:cut], skip_special_tokens=True)})
            print(lab, j, flush=True)
    sfx = f"_{only}" if only else ""
    pd.DataFrame(rows).to_parquet(OUT / f"gen{sfx}.parquet", index=False)
    ids = [r.prompt_id for lab in ("B", "H") if not only or lab == only for r in p[p.label == lab].itertuples()]
    np.savez(OUT / f"read{sfx}.npz", prompt_id=np.array(ids), **{c: np.concatenate(v) for c, v in read.items()})
    (OUT / f"meta{sfx}.json").write_text(json.dumps({"model": SPEC.key, "ks": KS, "pos": POS, "comp": COMP, "tail": tail, "new": NEW,
                                                     "n_pairs": int(p.pair.nunique()), "code_sha256": sha(Path(__file__))}, indent=1))  # fmt: skip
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


def phase_score() -> None:
    from safetensors.numpy import load_file

    import plan022_sweep as S

    p = sample().set_index("prompt_id")
    g = pd.read_parquet(OUT / "judged.parquet")
    Y = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    zs = [np.load(f) for f in sorted(OUT.glob("read*.npz"))]
    ids = [x for z in zs for x in z["prompt_id"]]
    sr = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][NL - 1])
    Rr = pd.DataFrame({c: np.concatenate([z[c] for z in zs]) / sr for c in zs[0].files if c != "prompt_id"}, index=ids)
    out = {"parse_errors": int(g.parse_error.sum())}
    for lab, name in (("B", "add_harm"), ("H", "remove_harm")):
        rec = p.index[p.label == lab]
        don = p.loc[rec, "donor"]
        gap_y = Y.loc[don, "base"].mean() - Y.loc[rec, "base"].mean()
        gap_r = (Rr.loc[don, "base"].to_numpy() - Rr.loc[rec, "base"].to_numpy()).mean()
        tab = []
        for c in CONDS[1:]:
            comp, pos, k = c.split("|")
            tab.append({"k": int(k), "pos": pos, "comp": comp, "E_share": (Y.loc[rec, c] - Y.loc[rec, "base"]).mean() / gap_y,
                        "r_share": (Rr.loc[rec, c] - Rr.loc[rec, "base"]).mean() / gap_r})  # fmt: skip
        t = pd.DataFrame(tab)
        out[name] = {"gap_refusal": float(gap_y), "gap_r_sigma": float(gap_r), "base_refusal": float(Y.loc[rec, "base"].mean()),
                     "table": t.to_dict("records")}  # fmt: skip
        print(f"== {name}: refusal gap {gap_y:.2f} (recipient base {Y.loc[rec, 'base'].mean():.2f}), r gap {gap_r:.2f} sigma")
        for what in ("E_share", "r_share"):
            print(f"-- {what} (share of the natural gap reproduced), rows = block, cols = position x component")
            print(t.pivot_table(index="k", columns=["pos", "comp"], values=what).round(2).to_string())
    (OUT / "score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gen", "judge", "score"])
    ap.add_argument("--only", choices=["B", "H"])
    a = ap.parse_args()
    {"gen": lambda: phase_gen(a.only), "judge": phase_judge, "score": phase_score}[a.phase]()
