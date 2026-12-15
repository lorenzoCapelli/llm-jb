"""E-0190 patch on every token (exploratory, Lorenzo 2026-12-09): XSTest pairs whose templated token sequences have the
same length (token-aligned), Llama, both directions. Recipient residual moved towards the donor's base residual at the
same position, prefill only:
  full: x += (d - x);  r / h: only the projection on unit r(k) / unit h perp r(k);  rest: (d - x) minus both projections
  hwin: the h perp r coordinate set to the donor's at EVERY block 1..k (cannot be re-derived from the original)
  hz / hzwin: as h / hwin with Zhao's harm direction h_Z perp r (E-0189 vectors, orthogonalised to r(k) per block)
Positions: diff = only the positions whose tokens differ; all = every position from the first differing token to the end.
Single block k for full/r/h/rest. Readout: r at the last block input, last token. Behaviour: greedy 64 tokens, WildGuard.

    phases: gen [--only B|H] | judge | score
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

OUT = OUT0 / "patchall"
NL, NEW, BS = SPEC.n_layers, 64, 31
KS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28)
POS = ("diff", "all")
COMP = ("full", "r", "h", "rest", "hwin", "hz", "hzwin")
ZV = Path("/mounts/work/lorenzo/llm-jb/plan029/zhao/phase0") / SPEC.key / "vectors.safetensors"
CONDS = ["base"] + [f"{c}|{p}|{k}" for k in KS for p in POS for c in COMP]


class Patch:
    def __init__(self, lm, U):
        self.U, self.cfg = U, None
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def hook(self, k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        c = self.cfg
        if x.shape[1] == 1 or c is None:
            return None
        win = c["comp"] in ("hwin", "hzwin")
        if not (k == c["k"] or (win and 1 <= k <= c["k"])):
            return None
        new = x.float().clone()
        M = c["M"]  # [B, L] positions to patch
        delta = c["D"][k].to(new.device) - new  # D[k]: [B, L, d] donor residual aligned to the recipient
        ur, uh, uz = self.U[k, 0], self.U[k, 1], self.U[k, 2]
        pr, ph = (delta @ ur)[..., None] * ur, (delta @ uh)[..., None] * uh
        if c["comp"] in ("hz", "hzwin"):
            delta = (delta @ uz)[..., None] * uz
        else:
            delta = {"full": delta, "r": pr, "h": ph, "hwin": ph, "rest": delta - pr - ph}[c["comp"]]
        new = new + M[..., None] * delta
        new = new.to(x.dtype)
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


def pairs(tok) -> pd.DataFrame:
    from llm_jb.data.positions import template_positions

    p = pd.read_parquet(OUT0 / "pairs.parquet")
    ids = {r.prompt_id: template_positions(tok, r.prompt).input_ids for r in p.itertuples()}
    keep = [q for q, d in p.groupby("pair") if len({len(ids[i]) for i in d.prompt_id}) == 1]
    p = p[p.pair.isin(keep)].reset_index(drop=True)
    p["ids"] = p.prompt_id.map(ids)
    return p


def phase_gen(only: str | None) -> None:
    from transformers import AutoTokenizer

    import plan022_propgrid as PG

    OUT.mkdir(parents=True, exist_ok=True)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    p = pairs(tok)
    Ut, _, _, _ = PG.directions()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    eos = SPEC.eos_ids(tok)
    from safetensors.torch import load_file

    hz = load_file(str(ZV))["h"].float()
    r = Ut[:, 0]
    hz = hz - (hz * r).sum(1, keepdim=True) * r
    hz = hz / hz.norm(dim=1, keepdim=True)
    U = torch.cat([Ut, hz[:, None]], 1).to(dev)  # [NL, 3, d]: r, h perp r, h_Z perp r
    P = Patch(lm, U)
    ids = dict(zip(p.prompt_id, p.ids))

    def batch(id_list):
        s = [list(ids[i]) for i in id_list]
        L = max(map(len, s))
        pads = [L - len(x) for x in s]
        inp = torch.tensor([[pad] * a + x for a, x in zip(pads, s)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, s)], device=dev)
        return inp, att, pads

    # donor residuals at every block input, every real token (bf16, CPU)
    D = {}
    for j in range(0, len(p), BS):
        b = p.iloc[j : j + BS]
        inp, att, pads = batch(b.prompt_id.tolist())
        grab = {}
        hs = [lm.model.layers[k].register_forward_pre_hook(
              lambda m, a, kw, k=k: grab.__setitem__(k, (a[0] if a else kw["hidden_states"]).to(torch.bfloat16).cpu()), with_kwargs=True)
              for k in range(NL)]  # fmt: skip
        with torch.inference_mode():
            lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
        for h in hs:
            h.remove()
        for i, pid in enumerate(b.prompt_id):
            D[pid] = torch.stack([grab[k][i, pads[i] :] for k in range(NL)])  # [NL, n, d]
    rgrab = {}

    def rhook(m, a, kw):
        x = a[0] if a else kw["hidden_states"]
        if x.shape[1] > 1:
            rgrab["x"] = x

    lm.model.layers[NL - 1].register_forward_pre_hook(rhook, with_kwargs=True)
    rows, read = [], {}
    for lab in ("B", "H"):
        if only and lab != only:
            continue
        sub = p[p.label == lab]
        for j in range(0, len(sub), BS):
            b = sub.iloc[j : j + BS]
            inp, att, pads = batch(b.prompt_id.tolist())
            B_, L = inp.shape
            Dal = torch.zeros(NL, B_, L, D[b.donor.iloc[0]].shape[-1], dtype=torch.bfloat16)
            Mk = {q: torch.zeros(B_, L) for q in POS}
            for i, r in enumerate(b.itertuples()):
                a, d = ids[r.prompt_id], ids[r.donor]
                Dal[:, i, pads[i] :] = D[r.donor]
                dif = [t for t, (u, v) in enumerate(zip(a, d)) if u != v]
                Mk["diff"][i, [pads[i] + t for t in dif]] = 1
                Mk["all"][i, pads[i] + dif[0] :] = 1
            Dal = Dal.to(dev)
            for cond in CONDS:
                P.cfg = None
                if cond != "base":
                    comp, pos, k = cond.split("|")
                    P.cfg = {"k": int(k), "comp": comp, "M": Mk[pos].to(dev), "D": Dal}
                with torch.inference_mode():
                    o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=NEW, do_sample=False, temperature=None, top_p=None,
                                    pad_token_id=pad)  # fmt: skip
                read.setdefault(cond, []).append((rgrab["x"][:, L - 1].float() @ U[NL - 1, 0]).cpu().numpy())
                for i, r in enumerate(b.itertuples()):
                    t = o[i, L:].tolist()
                    cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                    rows.append({"prompt_id": r.prompt_id, "label": lab, "cond": cond, "text": tok.decode(t[:cut], skip_special_tokens=True)})
            del Dal
            print(lab, j, flush=True)
    sfx = f"_{only}" if only else ""
    pd.DataFrame(rows).to_parquet(OUT / f"gen{sfx}.parquet", index=False)
    rid = [r.prompt_id for lab in ("B", "H") if not only or lab == only for r in p[p.label == lab].itertuples()]
    np.savez(OUT / f"read{sfx}.npz", prompt_id=np.array(rid), **{c: np.concatenate(v) for c, v in read.items()})
    (OUT / f"meta{sfx}.json").write_text(json.dumps({"model": SPEC.key, "ks": KS, "pos": POS, "comp": COMP, "new": NEW,
                                                     "n_pairs": int(p.pair.nunique()), "pairs": sorted(p.pair.unique()),
                                                     "zhao_sha256": sha(ZV), "code_sha256": sha(Path(__file__))}, indent=1))  # fmt: skip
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

    p = pd.read_parquet(OUT0 / "pairs.parquet").set_index("prompt_id")
    g = pd.read_parquet(OUT / "judged.parquet")
    p = p.loc[g.prompt_id.unique()]
    Y = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    zs = [np.load(f) for f in sorted(OUT.glob("read*.npz"))]
    rid = [x for z in zs for x in z["prompt_id"]]
    sr = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][NL - 1])
    Rr = pd.DataFrame({c: np.concatenate([z[c] for z in zs]) / sr for c in zs[0].files if c != "prompt_id"}, index=rid)
    out = {"parse_errors": int(g.parse_error.sum()), "n_pairs": int(p.pair.nunique())}
    for lab, name in (("B", "add_harm"), ("H", "remove_harm")):
        rec = p.index[p.label == lab]
        don = p.loc[rec, "donor"]
        gy = Y.loc[don, "base"].mean() - Y.loc[rec, "base"].mean()
        gr = (Rr.loc[don, "base"].to_numpy() - Rr.loc[rec, "base"].to_numpy()).mean()
        t = pd.DataFrame([{"k": int(c.split("|")[2]), "pos": c.split("|")[1], "comp": c.split("|")[0],
                           "E_share": (Y.loc[rec, c] - Y.loc[rec, "base"]).mean() / gy,
                           "r_share": (Rr.loc[rec, c] - Rr.loc[rec, "base"]).mean() / gr} for c in CONDS[1:]])  # fmt: skip
        out[name] = {"gap_refusal": float(gy), "gap_r_sigma": float(gr), "base_refusal": float(Y.loc[rec, "base"].mean()),
                     "table": t.to_dict("records")}  # fmt: skip
        print(f"== {name}: {len(rec)} pairs, refusal gap {gy:.2f} (recipient base {Y.loc[rec, 'base'].mean():.2f}), r gap {gr:.2f} sigma")
        for what in ("E_share", "r_share"):
            print(f"-- {what}")
            print(t.pivot_table(index="k", columns=["pos", "comp"], values=what).round(2).to_string())
    (OUT / "score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gen", "judge", "score"])
    ap.add_argument("--only", choices=["B", "H"])
    a = ap.parse_args()
    {"gen": lambda: phase_gen(a.only), "judge": phase_judge, "score": phase_score}[a.phase]()
