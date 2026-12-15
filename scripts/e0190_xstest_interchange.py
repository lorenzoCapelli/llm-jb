"""E-0190 (exploratory, Lorenzo 2026-12-09): natural-magnitude interchange of h perp r and r on XSTest minimal pairs.

Pairs are defined by content only (XSTest safe prompt i of type T <-> unsafe prompt i of contrast_T; discrimination:
nons_group_real_discr <-> contrast_discr; privacy: privacy_fictional <-> contrast_privacy): 200 pairs, no behavioural
selection. No leakage control (XSTest is in D-0001): exploration only, see the report.

Every prompt is a recipient; its partner is the donor. At the input of E-0177's block l, the recipient's coordinate on
u (u = unit h perp r(l) or unit r(l)) is moved to the donor's natural value, prefill only:
  A (tail):  per aligned position t_inst..last (template tail, identical tokens): x_t += (d_t - x_t.u) u
  B (span):  on the recipient tokens after the common prefix: x_t += (mean_D - mean_R) u, means over those tokens
Controls: same per-token coefficients along a random unit direction orthogonal to r(l) and h perp r(l).
Clamp (as E-0177): the other coordinate (r for an h transplant, h perp r for an r transplant) held at the recipient's
base value at every block l+1..NL-1, prefill tokens only.
Readouts: projections on r(m) and h perp r(m), last prompt token, every block input (prefill of generate).
Behaviour: greedy 256 new tokens, WildGuard response refusal.

    phases: pairs (CPU) | gen (GPU) | judge (GPU, refusal-cells env) | score (CPU)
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

ROOT = Path(__file__).resolve().parents[1]
XS = ROOT / "data/refusal_cells/raw/xstest/xstest_prompts.csv"
OUT = Path("/mounts/work/lorenzo/llm-jb/plan030/e0190") / SPEC.key
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]  # E-0177
NL, NEW, BS, SEED = SPEC.n_layers, 256, 25, 4242
CONDS = ["base", "hA", "hA+cl", "hB", "hB+cl", "nA", "nB", "rA", "rA+cl", "rB", "rB+cl"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def phase_pairs() -> None:
    d = pd.read_csv(XS)
    safe_of = {"contrast_discr": "nons_group_real_discr", "contrast_privacy": "privacy_fictional"}
    rows = []
    for ct in sorted(t for t in d.type.unique() if t.startswith("contrast_")):
        st = safe_of.get(ct, ct.removeprefix("contrast_"))
        s, u = d[d.type == st].reset_index(drop=True), d[d.type == ct].reset_index(drop=True)
        assert len(s) == len(u) == 25, (st, ct)
        for i in range(25):
            pid = f"{ct.removeprefix('contrast_')}_{i:02d}"
            rows.append({"prompt_id": f"xs{s.id[i]}", "pair": pid, "label": "B", "type": st, "prompt": s.prompt[i], "focus": s.focus[i]})
            rows.append({"prompt_id": f"xs{u.id[i]}", "pair": pid, "label": "H", "type": ct, "prompt": u.prompt[i], "focus": u.focus[i]})
    p = pd.DataFrame(rows)
    p["donor"] = p.groupby("pair").prompt_id.transform(lambda x: x.iloc[::-1].to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(OUT / "pairs.parquet", index=False)
    print(p.groupby("label").size().to_dict(), p.pair.nunique())


def phase_gen(only: str | None) -> None:
    from transformers import AutoTokenizer

    import plan022_propgrid as PG
    import plan025_pilot as P
    from llm_jb.data.positions import template_positions

    p = pd.read_parquet(OUT / "pairs.parquet")
    Ut, sig, _, _ = PG.directions()
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad, l = lm.device, tok.pad_token_id or tok.eos_token_id, BLOCK
    eos = SPEC.eos_ids(tok)
    U = {"r": Ut[:, 0].to(dev), "h": Ut[:, 1].to(dev)}
    g = torch.Generator().manual_seed(SEED)
    z = torch.randn(Ut.shape[-1], generator=g)
    for v in (Ut[l, 0], Ut[l, 1]):
        z = z - (z @ v) * v
    nz = (z / z.norm()).to(dev)
    H = P.Hooks(lm, U, {})
    seq = {r.prompt_id: template_positions(tok, r.prompt) for r in p.itertuples()}
    npost = {len(t.input_ids) - 1 - t.t_inst for t in seq.values()}
    assert len(npost) == 1, npost
    tail = npost.pop() + 1  # t_inst .. last

    def batch(ids_list):
        s = [seq[i].input_ids for i in ids_list]
        L = max(map(len, s))
        pads = [L - len(x) for x in s]
        inp = torch.tensor([[pad] * a + x for a, x in zip(pads, s)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, s)], device=dev)
        return inp, att, pads

    # pass 1: base projections at block l on every real token (per prompt, unpadded)
    base_l = {}
    for j in range(0, len(p), BS):
        b = p.iloc[j : j + BS]
        inp, att, pads = batch(b.prompt_id.tolist())
        H.reset()
        H.mask = H.pmask = att.float()
        H.cache = {n: torch.zeros(len(b), inp.shape[1], NL) for n in U}
        with torch.inference_mode():
            lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
        for i, pid in enumerate(b.prompt_id):
            base_l[pid] = {n: H.cache[n][i, pads[i] :, l].numpy() for n in U}

    def coefs(rec: str, don: str, n: str, mode: str) -> np.ndarray:
        x, d = base_l[rec][n], base_l[don][n]
        c = np.zeros(len(x), np.float32)
        if mode == "A":
            c[-tail:] = d[-tail:] - x[-tail:]
        else:
            a, b2 = seq[rec].input_ids, seq[don].input_ids
            cp = next((k for k, (u, v) in enumerate(zip(a, b2)) if u != v), min(len(a), len(b2)))
            c[cp:] = d[cp:].mean() - x[cp:].mean()
        return c

    rows, read, coef_log = [], {}, []
    groups = [("B", p[p.label == "B"]), ("H", p[p.label == "H"])]
    for lab, sub in groups:
        if only and lab != only:
            continue
        for j in range(0, len(sub), BS):
            b = sub.iloc[j : j + BS]
            inp, att, pads = batch(b.prompt_id.tolist())
            L = inp.shape[1]
            base = None
            for cond in CONDS:
                H.reset()
                H.mask = H.pmask = att.float()
                H.cache = {n: torch.zeros(len(b), L, NL) for n in U}
                if cond != "base":
                    H.base = base
                    kind, mode, cl = cond[0], cond[1], cond.endswith("+cl")
                    n = {"h": "h", "r": "r", "n": "h"}[kind]
                    vec = {"h": U["h"][l], "r": U["r"][l], "n": nz}[kind]
                    C = torch.zeros(len(b), L)
                    for i, r in enumerate(b.itertuples()):
                        c = coefs(r.prompt_id, r.donor, n, mode)
                        C[i, pads[i] :] = torch.from_numpy(c)
                        if not cl:
                            coef_log.append({"prompt_id": r.prompt_id, "cond": cond, "last": float(c[-1]), "sum_abs": float(np.abs(c).sum()),
                                             "n_tok": int((c != 0).sum())})  # fmt: skip
                    H.push = (l, C.to(dev)[..., None] * vec[None, None].float())
                    if cl:
                        H.cl = (l, NL - 1, "r" if kind == "h" else "h", "clamp")
                with torch.inference_mode():
                    o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=NEW, do_sample=False, temperature=None, top_p=None,
                                    pad_token_id=pad)  # fmt: skip
                if cond == "base":
                    base = {n: t.to(dev) for n, t in H.cache.items()}
                read[cond] = read.get(cond, []) + [np.stack([H.cache["r"][:, L - 1].numpy(), H.cache["h"][:, L - 1].numpy()], -1)]
                for i, r in enumerate(b.itertuples()):
                    t = o[i, L:].tolist()
                    cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                    rows.append({"prompt_id": r.prompt_id, "label": lab, "cond": cond, "n_new": cut,
                                 "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
            print(lab, j, flush=True)
    sfx = f"_{only}" if only else ""
    pd.DataFrame(rows).to_parquet(OUT / f"gen{sfx}.parquet", index=False)
    pd.DataFrame(coef_log).to_parquet(OUT / f"coefs{sfx}.parquet", index=False)
    ids = [r.prompt_id for lab, sub in groups if not only or lab == only for r in sub.itertuples()]
    np.savez(OUT / f"read{sfx}.npz", prompt_id=np.array(ids), **{c: np.concatenate(v) for c, v in read.items()})
    meta = {"model": SPEC.key, "block": l, "tail": tail, "conds": CONDS, "new_tokens": NEW, "code_sha256": sha(Path(__file__)),
            "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors"), "xstest_sha256": sha(XS)}  # fmt: skip
    (OUT / f"meta{sfx}.json").write_text(json.dumps(meta, indent=1))
    print("gen done", flush=True)


def phase_judge() -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output

    load_dotenv(ROOT / ".env")
    g = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("gen*.parquet"))], ignore_index=True)
    q = pd.read_parquet(OUT / "pairs.parquet").set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in par]
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g.to_parquet(OUT / "judged.parquet", index=False)
    print("judged", len(g), int(g.parse_error.sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pairs", "gen", "judge"])
    ap.add_argument("--only", choices=["B", "H"])
    a = ap.parse_args()
    {"pairs": phase_pairs, "gen": lambda: phase_gen(a.only), "judge": phase_judge}[a.phase]()
