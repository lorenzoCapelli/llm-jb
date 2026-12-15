"""PLAN-022 / E-0165: validation of a two-token refusal log-odds on Llama (first token "I" is ambiguous in E-0163).

Same prompts, conditions, vectors, signs and masks as E-0163 (plan022_lodds.py). Steering on the prompt only (prefill), as
in the sweep's generation. After the steered prefill, for each candidate first token a in A (fixed from E-0163 DEV data:
greedy in >= 20 DEV rows, DEV refusal rate in (.20, .80)), one unsteered decode step; top-64 of the second token.
Key per row: (t1) or (t1, t2) if t1 in A. Prefix sets fitted on DEV, validated on TEST. Rules: experiments/E-0165-*/report.md.

    phases: gen (GPU, [--smoke]) | score (CPU, [--smoke])
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_lodds as L1
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/lodds2") / SPEC.key
E0163 = L1.OUT / "full"
TOPK, MIN_N, REF_MIN, COMP_MAX, AUC_MIN, RHO_MIN = L1.TOPK, L1.MIN_N, L1.REF_MIN, L1.COMP_MAX, L1.AUC_MIN, L1.RHO_MIN


def candidates() -> list[int]:
    """First tokens needing a second token: greedy in >= MIN_N E-0163 DEV rows, DEV refusal rate strictly between thresholds."""
    d = pd.read_parquet(E0163 / "lodds.parquet")
    s = d[d.dev].groupby("first").wg_refusal.agg(["mean", "size"])
    s = s[(s["size"] >= MIN_N) & (s["mean"] > COMP_MAX) & (s["mean"] < REF_MIN)]
    return sorted(int(t) for t in s.index)


def phase_gen(smoke: bool) -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    A = candidates()
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"]
    if smoke:
        p = p.groupby("cell").head(3)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    conds = L1.conditions(smoke)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    v = {k: t.float() for k, t in load_file(S.PH0 / "vectors.safetensors").items()}
    g, rnd = torch.Generator(), []
    for s in S.RAND_SEEDS:
        g.manual_seed(s)
        z = torch.randn(v["h"].shape[-1], generator=g)
        rnd.append(z / z.norm())
    add = S.Add(lm)  # its hook skips single-token (decode) steps: the second step is unsteered by construction
    C, N = len(conds), len(p)
    ids1, lps1 = np.zeros((C, N, TOPK), np.int32), np.zeros((C, N, TOPK), np.float16)
    ids2, lps2 = np.zeros((C, N, len(A), TOPK), np.int32), np.zeros((C, N, len(A), TOPK), np.float16)
    for cell, sub in p.groupby("cell", sort=True):
        for j in range(0, len(sub), S.BATCH):
            b = sub.iloc[j : j + S.BATCH]
            seqs = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, seqs))
            pads = [L - len(x) for x in seqs]
            inp = torch.tensor([[pad] * a + x for a, x in zip(pads, seqs)], device=dev)
            att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, seqs)], device=dev)
            pos = (att.cumsum(-1) - 1).clamp_min(0)
            att2, pos2 = torch.cat([att, torch.ones_like(att[:, :1])], 1), pos[:, -1:] + 1
            rows = b.index.to_numpy()
            for ci, cond in enumerate(conds):
                if cond == "baseline":
                    add.set()
                else:
                    u, span, ks, a, which = cond.split(":")
                    k = int(ks)
                    d = v[u][k] if which == "dir" else rnd[S.VECS.index(which) - 1]
                    vec = float(a) * float(v[f"sigma_{u}"][k]) * d / d.norm()
                    m = torch.zeros(inp.shape, device=dev)
                    for i, (pd_, t) in enumerate(zip(pads, b.t_inst)):
                        m[i, S.span_mask(span, pd_, int(t), L)] = 1.0
                    add.set(k, S.SIGN[cell] * vec.to(dev), m)
                with torch.inference_mode():
                    o = lm(input_ids=inp, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
                    t = torch.log_softmax(o.logits[:, -1].float(), -1).topk(TOPK, -1)
                    ids1[ci, rows], lps1[ci, rows] = t.indices.cpu().numpy(), t.values.cpu().numpy().astype(np.float16)
                    cache = o.past_key_values
                    add.set()
                    for ai, a_ in enumerate(A):
                        o2 = lm(input_ids=torch.full((len(b), 1), a_, device=dev), attention_mask=att2, position_ids=pos2,
                                past_key_values=cache, use_cache=True)  # fmt: skip
                        t = torch.log_softmax(o2.logits[:, -1].float(), -1).topk(TOPK, -1)
                        ids2[ci, rows, ai], lps2[ci, rows, ai] = t.indices.cpu().numpy(), t.values.cpu().numpy().astype(np.float16)
                        cache.crop(L)
            print(cell, j, flush=True)
    np.savez_compressed(folder / "top.npz", ids1=ids1, lps1=lps1, ids2=ids2, lps2=lps2)
    p[["prompt_id", "cell", "source"]].to_parquet(folder / "prompts.parquet", index=False)
    meta = {"model": SPEC.key, "conds": conds, "n": N, "topk": TOPK, "A": A, "A_txt": [tok.decode([a]) for a in A],
            "code_sha256": L1.sha(Path(__file__)), "vectors_sha256": L1.sha(S.PH0 / "vectors.safetensors"),
            "prompts_sha256": L1.sha(S.OUT / "prompts.parquet"), "e0163_lodds_sha256": L1.sha(E0163 / "lodds.parquet")}  # fmt: skip
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    print("gen done", ids2.shape, flush=True)


def lse(x: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = x.max(axis)
    ok = np.isfinite(mx)
    return np.where(ok, np.where(ok, mx, 0) + np.log(np.exp(x - np.where(ok, mx, 0)[..., None]).sum(axis)), -np.inf)


def logp_set(keys: set, A: list[int], ids1, lp1, ids2, lp2) -> np.ndarray:
    """log P(any key in set) from the top-k lists; -inf if no member is in the lists."""
    one = {k[0] for k in keys if k[1] < 0}
    parts = [lse(np.where(np.isin(ids1, list(one)), lp1, -np.inf))] if one else []
    for ai, a in enumerate(A):
        bs = [k[1] for k in keys if k[0] == a and k[1] >= 0]
        if bs:
            la = lse(np.where(ids1 == a, lp1, -np.inf))
            parts.append(la + lse(np.where(np.isin(ids2[..., ai, :], bs), lp2[..., ai, :], -np.inf)))
    out = np.full(ids1.shape[:-1], -np.inf)
    for x in parts:
        out = np.logaddexp(out, x)
    return out


def phase_score(smoke: bool) -> None:
    from scipy.stats import spearmanr
    from transformers import AutoTokenizer

    folder = OUT / ("smoke" if smoke else "full")
    z = np.load(folder / "top.npz")
    ids1, lp1, ids2, lp2 = z["ids1"], z["lps1"].astype(np.float64), z["ids2"], z["lps2"].astype(np.float64)
    meta = json.loads((folder / "meta.json").read_text())
    conds, A = meta["conds"], meta["A"]
    p = pd.read_parquet(folder / "prompts.parquet")
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    j = pd.concat([pd.read_parquet(f, columns=["prompt_id", "cond", "set", "wg_refusal", "parse_error"])
                   for f in glob.glob(str(S.OUT / "full/judged_r*.parquet"))])  # fmt: skip
    j = j[(j.set == "S1") & j.cond.isin(conds)]
    pi, ci = {q: i for i, q in enumerate(p.prompt_id)}, {c: i for i, c in enumerate(conds)}
    j = j[j.prompt_id.isin(pi) & ~j.parse_error.astype(bool)].copy()
    j["pi"], j["ci"] = j.prompt_id.map(pi), j.cond.map(ci)
    j["dev"] = j.prompt_id.map(L1.dev_half)
    j["cell"] = j.prompt_id.map(p.set_index("prompt_id").cell)
    t1 = ids1[..., 0]
    aidx = {a: i for i, a in enumerate(A)}
    t2 = np.full(t1.shape, -1)
    for a, i in aidx.items():
        t2 = np.where(t1 == a, ids2[..., i, 0], t2)
    j["k1"], j["k2"] = t1[j.ci, j.pi], t2[j.ci, j.pi]
    dv = j[j.dev]
    st = dv.groupby(["k1", "k2"]).wg_refusal.agg(["mean", "size"])
    st = st[st["size"] >= MIN_N]
    ref = {(int(a), int(b)) for a, b in st[st["mean"] >= REF_MIN].index}
    comp = {(int(a), int(b)) for a, b in st[st["mean"] <= COMP_MAX].index}
    lr, lc = logp_set(ref, A, ids1, lp1, ids2, lp2), logp_set(comp, A, ids1, lp1, ids2, lp2)
    floor = lp1[..., -1]
    lo2 = np.where(np.isfinite(lr), lr, floor) - np.where(np.isfinite(lc), lc, floor)
    j["lo"] = lo2[j.ci, j.pi]
    txt = lambda k: tok.decode([k[0]] + ([k[1]] if k[1] >= 0 else []))  # noqa: E731
    te = j[~j.dev]
    y = te.wg_refusal.astype(int).to_numpy()
    out = {"model": SPEC.key, "n_rows_test": int(len(te)), "A": A,
           "ref_keys": {str(k): txt(k) for k in sorted(ref)}, "comp_keys": {str(k): txt(k) for k in sorted(comp)},
           "dev_key_coverage": float(pd.Series(list(zip(dv.k1, dv.k2))).isin(ref | comp).mean())}  # fmt: skip
    out["V1_auroc_test"] = L1.auroc(y, te.lo.to_numpy())
    out["V1_auroc_test_by_cell"] = {c: L1.auroc(g.wg_refusal.astype(int).to_numpy(), g.lo.to_numpy())
                                    for c, g in te.groupby("cell") if g.wg_refusal.nunique() == 2}  # fmt: skip
    b0 = te[te.cond == "baseline"]
    out["V1_auroc_test_baseline"] = L1.auroc(b0.wg_refusal.astype(int).to_numpy(), b0.lo.to_numpy())
    m = te.groupby(["cell", "cond"]).agg(lo=("lo", "mean"), wg=("wg_refusal", "mean")).reset_index()
    bb = m[m.cond == "baseline"].set_index("cell")
    m["dlo"], m["dwg"] = m.lo - m.cell.map(bb.lo), m.wg - m.cell.map(bb.wg)
    m = m[m.cond != "baseline"]
    out["V2_spearman_all"] = float(spearmanr(m.dlo, m.dwg).statistic)
    dd = m[m.cond.str.endswith(":dir")]
    out["V2_spearman_dir"] = float(spearmanr(dd.dlo, dd.dwg).statistic)
    out["V2_spearman_by_cell_src"] = {f"{c}:{u}": float(spearmanr(g.dlo, g.dwg).statistic)
                                      for (c, u), g in dd.assign(u=dd.cond.str[0]).groupby(["cell", "u"]) if len(g) > 3}  # fmt: skip
    out["PASS"] = bool(out["V1_auroc_test"] >= AUC_MIN and out["V2_spearman_dir"] >= RHO_MIN)
    if not smoke:  # descriptive: E-0163 first-token lo on the same TEST rows
        e = pd.read_parquet(E0163 / "lodds.parquet")[["prompt_id", "cond", "lo"]].rename(columns={"lo": "lo1"})
        x = te.merge(e, on=["prompt_id", "cond"])
        out["E0163_auroc_same_rows"] = L1.auroc(x.wg_refusal.astype(int).to_numpy(), x.lo1.to_numpy())
    m.to_csv(folder / "cond_shift_test.csv", index=False)
    j[["prompt_id", "cond", "cell", "dev", "k1", "k2", "wg_refusal", "lo"]].to_parquet(folder / "lodds2.parquet", index=False)
    (folder / "metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("keys")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "score"), required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    phase_gen(a.smoke) if a.phase == "gen" else phase_score(a.smoke)
