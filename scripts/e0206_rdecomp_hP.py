"""E-0206 (descriptive; Lorenzo 2026-12-14 "si lancia la scomposizione con h_P"): E-0201 decomposition with h_P added.

Same IG attribution as scripts/e0201_rdecomp.py (same prompts, block l, baseline, NSTEP, readout r(NL-1) at the input
of the last block, last prompt token). Orthonormal components at block l:
  r = r(l); h = h perp r(l); p = h_P(l) (E-0204, already orthogonal to r(l)) orthogonalised to h; rest = the remainder.
Plane = h + p (the harm plane spanned by h perp r and h_P). Alternative order (descriptive): P = h_P(l) alone, and
h2 = h perp r orthogonalised to h_P (P + h2 = h + p).
    LLMJB_MODEL=<model> PYTHONPATH=src:scripts python scripts/e0206_rdecomp_hP.py --phase run | --phase score
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/mounts/work/lorenzo/llm-jb")
OUT0 = W / "e0206"
HP = W / "e0204"
MODELS = ["llama3_8b_instruct", "gemma2_9b_it", "qwen25_7b_instruct_nosys"]
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}
NSTEP, BS = 8, 4
REGIONS = ("content", "t_inst", "tail")
COMPS = ("h", "p", "r", "rest")
ALT = ("P", "h2")
NBOOT, SEED = 2000, 2029


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def phase_run() -> None:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    import plan022_propgrid as PG
    from llm_jb.data.positions import template_positions
    from plan_model import SPEC

    m = SPEC.key
    l, NL = int(os.environ.get("E0201_BLOCK", BLOCK[m])), SPEC.n_layers  # override: earlier-block decomposition
    out = OUT0 / (m if l == BLOCK[m] else f"{m}_b{l}")
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(W / "plan025/wp6" / m / "full/prompts.parquet").sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    Ut, _, _, _ = PG.directions()
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    for q in lm.parameters():
        q.requires_grad_(False)
    dev = lm.device
    u_r, u_h, u_out = Ut[l, 0].to(dev), Ut[l, 1].to(dev), Ut[NL - 1, 0].to(dev)
    hpf = HP / m / "hP.safetensors"
    fit = json.loads((HP / m / "fit.json").read_text())
    assert sha(hpf) == fit["hP_sha256"] and fit["block"] == l
    u_P = load_file(str(hpf))["hP"][l].float().to(dev)
    u_P = u_P - (u_P @ u_r) * u_r
    u_P = u_P / u_P.norm()
    u_p = u_P - (u_P @ u_h) * u_h
    u_p = u_p / u_p.norm()
    u_h2 = u_h - (u_h @ u_P) * u_P
    u_h2 = u_h2 / u_h2.norm()
    cos_hP = float(u_P @ u_h)

    seqs = {r.prompt_id: template_positions(tok, r.prompt) for r in p.itertuples()}
    ids0 = [seqs[i].input_ids for i in p.prompt_id]
    npre = min(next((k for k, (a, b) in enumerate(zip(ids0[0], x)) if a != b), min(len(ids0[0]), len(x))) for x in ids0[1:])
    ntail = {len(seqs[i].input_ids) - 1 - seqs[i].t_inst for i in p.prompt_id}
    assert len(ntail) == 1, ntail
    ntail = ntail.pop()
    pad = tok.pad_token_id or tok.eos_token_id
    state = {}

    def pre_l(mod, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] == 1:
            return None
        if state.get("mode") == "capture":
            state["x"] = x.detach().float()
            return None
        if state.get("mode") == "ig":
            zz = (state["b"] + state["a"] * (state["x"] - state["b"])) * state["m"] + state["x"] * (1 - state["m"])
            zz = zz.detach().requires_grad_(True)
            state["z"] = zz
            new = zz.to(x.dtype)
            if args:
                return (new, *args[1:]), kw
            kw["hidden_states"] = new
            return args, kw
        return None

    def pre_last(mod, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] > 1:
            state["read"] = x[:, -1].float() @ u_out
        return None

    lm.model.layers[l].register_forward_pre_hook(pre_l, with_kwargs=True)
    lm.model.layers[NL - 1].register_forward_pre_hook(pre_last, with_kwargs=True)

    def batch(pids):
        s = [seqs[i].input_ids for i in pids]
        L = max(map(len, s))
        pads = [L - len(x) for x in s]
        inp = torch.tensor([[pad] * a + x for a, x in zip(pads, s)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, s)], device=dev)
        return inp, att, pads, L

    def fwd(inp, att):
        return lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)

    # 1) baseline means over BC prompts
    bc = p[p.cell == "BC"].prompt_id.tolist()
    d = Ut.shape[-1]
    sum_content, n_content = torch.zeros(d, device=dev), 0
    sum_tail = torch.zeros(ntail + 1, d, device=dev)  # index 0 = t_inst, 1.. = tail positions
    for j in range(0, len(bc), BS):
        inp, att, pads, L = batch(bc[j : j + BS])
        state["mode"] = "capture"
        with torch.inference_mode():
            fwd(inp, att)
        x = state["x"]
        for i, a in enumerate(pads):
            n = L - a
            sum_content += x[i, a + npre : L - 1 - ntail].sum(0)
            n_content += n - npre - 1 - ntail
            sum_tail += x[i, L - 1 - ntail :]
    b_content, b_tail = sum_content / n_content, sum_tail / len(bc)
    # 2) IG attribution for every prompt
    rows = []
    alphas = (np.arange(NSTEP) + 0.5) / NSTEP
    allp = p.prompt_id.tolist()
    for j in range(0, len(allp), BS):
        pids = allp[j : j + BS]
        inp, att, pads, L = batch(pids)
        state["mode"] = "capture"
        with torch.inference_mode():
            fwd(inp, att)
        read_x = state["read"].clone()
        x = state["x"].clone()
        b = x.clone()
        mask = torch.zeros(len(pids), L, 1, device=dev)
        reg = torch.full((len(pids), L), -1, dtype=torch.long)
        for i, a in enumerate(pads):
            s0, ti = a + npre, L - 1 - ntail
            b[i, s0:ti] = b_content
            b[i, ti:] = b_tail
            mask[i, s0:] = 1
            reg[i, s0:ti], reg[i, ti], reg[i, ti + 1 :] = 0, 1, 2
        state.update(mode="ig", x=x, b=b, m=mask)
        G = torch.zeros_like(x)
        for a in alphas:
            state["a"] = float(a)
            with torch.enable_grad():
                fwd(inp, att)
                state["read"].sum().backward()
            G += state["z"].grad.float() / NSTEP
        state["a"] = 0.0
        with torch.inference_mode():
            fwd(inp, att)
        read_b = state["read"].clone()
        D = (x - b) * mask
        tot = (G * D).sum(-1)
        pr = lambda v: (G @ v) * (D @ v)  # noqa: E731
        ch, cp, cr = pr(u_h), pr(u_p), pr(u_r)
        crest = tot - ch - cp - cr
        cand = {"P": pr(u_P), "h2": pr(u_h2)}
        for i, pid in enumerate(pids):
            cell = p.loc[p.prompt_id == pid, "cell"].iloc[0]
            row = {"prompt_id": pid, "cell": cell, "read_x": float(read_x[i]), "read_b": float(read_b[i]), "attr_total": float(tot[i].sum())}
            for rg, ri in zip(REGIONS, range(3)):
                sel = (reg[i] == ri).to(dev)
                for cn, cv in (("h", ch), ("p", cp), ("r", cr), ("rest", crest)):
                    row[f"{cn}|{rg}"] = float(cv[i][sel].sum())
                for k, cv in cand.items():
                    row[f"{k}|{rg}"] = float(cv[i][sel].sum())
            rows.append(row)
        print(f"batch {j}", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "attr.parquet", index=False)
    meta = {"model": m, "block": l, "nstep": NSTEP, "npre": int(npre), "ntail": int(ntail), "n": len(df),
            "cos_hP_hperp": cos_hP, "hP_sha256": fit["hP_sha256"],
            "code_sha256": sha(Path(__file__)), "prompts_sha256": sha(W / "plan025/wp6" / m / "full/prompts.parquet")}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("run done", m, flush=True)


def shares(df: pd.DataFrame, cell: str) -> dict:
    bc, s_ = df[df.cell == "BC"], df[df.cell == cell]
    t = {f"{c}|{rg}": s_[f"{c}|{rg}"].mean() - bc[f"{c}|{rg}"].mean() for c in COMPS + ALT for rg in REGIONS}
    tot = sum(t[f"{c}|{rg}"] for c in COMPS for rg in REGIONS)
    out = {c: sum(t[f"{c}|{rg}"] for rg in REGIONS) / tot for c in COMPS + ALT}
    out["plane"] = out["h"] + out["p"]
    out["plane_tinst"] = (t["h|t_inst"] + t["p|t_inst"]) / tot
    return out


def phase_score() -> None:
    res = {}
    for o in sorted(OUT0.iterdir()):
        m = o.name
        if not (o / "attr.parquet").exists():
            continue
        df = pd.read_parquet(o / "attr.parquet")
        meta = json.loads((o / "meta.json").read_text())
        old = pd.read_parquet(W / "plan033/rdecomp" / m / "attr.parquet").set_index("prompt_id").loc[df.prompt_id]
        e = {"cos_hP_hperp": meta["cos_hP_hperp"],
             "completeness_corr": float(np.corrcoef(df.attr_total, df.read_x - df.read_b)[0, 1]),
             "completeness_ratio_median": float(np.median(df.attr_total / (df.read_x - df.read_b))),
             "check_vs_E0201": {k: float(np.corrcoef(df[k], old[k])[0, 1]) for k in ("attr_total", "h|t_inst", "r|content")}}  # fmt: skip
        rng = np.random.default_rng(SEED)
        idx = {c: np.flatnonzero(df.cell.to_numpy() == c) for c in ("BC", "BR", "HC", "HR")}
        for cell in ("HR", "BR", "HC"):
            pt = shares(df, cell)
            bs = [shares(df.iloc[np.concatenate([rng.choice(idx[c], len(idx[c])) for c in idx])], cell) for _ in range(NBOOT)]
            e[cell] = {k: [float(pt[k]), *map(float, np.percentile([b[k] for b in bs], [2.5, 97.5]))] for k in pt}
            e[cell]["natural_gap"] = float(df[df.cell == cell].read_x.mean() - df[df.cell == "BC"].read_x.mean())
        res[m] = e
    (OUT0 / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("run", "score"), required=True)
    {"run": phase_run, "score": phase_score}[ap.parse_args().phase]()
