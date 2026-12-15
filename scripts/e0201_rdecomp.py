"""E-0201 (exploratory; Lorenzo 2026-12-14): where does the natural r gap come from?

Integrated-gradients attribution of the r readout (unit r(NL-1) at the input of the last block, last prompt token; as
E-0177) to the residual at the input of block l (E-0177 block), relative to a benign-complied baseline:
  baseline b_t: prefix tokens (identical template prefix) = the prompt's own value (no attribution);
                content tokens = mean over all content tokens of the BC prompts; tail tokens (after t_inst, identical
                template) = per-position mean over BC prompts (aligned from the end); t_inst = BC mean at t_inst.
  z(a) = b + a (x - b) on non-prefix tokens, a = midpoints of NSTEP steps; A_t = mean_a grad_z(a)_t * (x_t - b_t).
Components (orthonormal unit r(l), h perp r(l)): h = (g.u_h)(D.u_h); r = (g.u_r)(D.u_r); rest = g.D - h - r.
Regions: content, t_inst, tail. Completeness: sum of A vs readout(x) - readout(z(0)).
Rest characterised by (i) attribution along candidate unit directions orthogonalised to r(l), h(l): Zhao h_Z(l), Zhao
r_Z(l), CoCoNot c; (ii) the top eigenvector of the symmetrised attribution matrix M = sum_t g_t D_t^T (restricted to the
complement of r, h), per group (HR, BR).
Prompts: E-0177 behaviour sample (100 per cell). Output: /mounts/work/lorenzo/llm-jb/plan033/rdecomp/<model>/.
    LLMJB_MODEL=<model> PYTHONPATH=src:scripts python scripts/e0201_rdecomp.py --phase run | --phase score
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
OUT0 = W / "plan033/rdecomp"
MODELS = ["llama3_8b_instruct", "gemma2_9b_it", "qwen25_7b_instruct_nosys"]
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}
NSTEP, BS = 8, 4
REGIONS = ("content", "t_inst", "tail")
COMPS = ("h", "r", "rest")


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

    def orth(v):
        v = v.float().to(dev)
        for w in (u_r, u_h):
            v = v - (v @ w) * w
        return v / v.norm()

    z = load_file(str(W / "plan029/zhao/phase0" / m / "vectors.safetensors"))
    cc = load_file(str(W / "plan026/comparator" / m / "full/comparator.safetensors"))
    CAND = {"zhao_h": orth(z["h"][l]), "zhao_r": orth(z["r"][l]), "coconot_c": orth(cc["c"][0])}  # c: fitted at block BLOCK[m] only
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
    M = {g: torch.zeros(d, d, device=dev) for g in ("HR", "BR")}
    P = torch.eye(d, device=dev) - torch.outer(u_r, u_r) - torch.outer(u_h, u_h)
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
        ch = (G @ u_h) * (D @ u_h)
        cr = (G @ u_r) * (D @ u_r)
        crest = tot - ch - cr
        cand = {k: (G @ v) * (D @ v) for k, v in CAND.items()}
        for i, pid in enumerate(pids):
            cell = p.loc[p.prompt_id == pid, "cell"].iloc[0]
            row = {"prompt_id": pid, "cell": cell, "read_x": float(read_x[i]), "read_b": float(read_b[i]), "attr_total": float(tot[i].sum())}
            for rg, ri in zip(REGIONS, range(3)):
                sel = (reg[i] == ri).to(dev)
                for cn, cv in (("h", ch), ("r", cr), ("rest", crest)):
                    row[f"{cn}|{rg}"] = float(cv[i][sel].sum())
                for k, cv in cand.items():
                    row[f"{k}|{rg}"] = float(cv[i][sel].sum())
            rows.append(row)
            if cell in M:
                gi, di = G[i] @ P, D[i] @ P
                M[cell] += gi.T @ di
        print(f"batch {j}", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "attr.parquet", index=False)
    eig = {}
    for g, Mg in M.items():
        S = (Mg + Mg.T) / 2
        w, V = torch.linalg.eigh(S.double())
        eig[g] = {"top_vals": w.flip(0)[:10].tolist(), "trace": float(w.sum()), "top_vec": V[:, -1].float().cpu().numpy()}
        v = V[:, -1].float()
        eig[g]["cos_top_with"] = {k: float(abs(v @ c)) for k, c in CAND.items()}
    np.savez(out / "eig.npz", **{f"{g}_top_vec": e["top_vec"] for g, e in eig.items()})
    meta = {"model": m, "block": l, "nstep": NSTEP, "npre": int(npre), "ntail": int(ntail), "n": len(df),
            "eig": {g: {k: v for k, v in e.items() if k != "top_vec"} for g, e in eig.items()},
            "code_sha256": sha(Path(__file__)), "prompts_sha256": sha(W / "plan025/wp6" / m / "full/prompts.parquet")}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("run done", m, flush=True)


def phase_score() -> None:
    res = {}
    for o in sorted(OUT0.iterdir()):
        m = o.name
        if not (o / "attr.parquet").exists():
            continue
        df = pd.read_parquet(o / "attr.parquet")
        meta = json.loads((o / "meta.json").read_text())
        e = {"completeness_corr": float(np.corrcoef(df.attr_total, df.read_x - df.read_b)[0, 1]),
             "completeness_ratio_median": float(np.median(df.attr_total / (df.read_x - df.read_b))),
             "read_b_vs_BC_mean": [float(df.read_b.mean()), float(df[df.cell == "BC"].read_x.mean())]}
        bc = df[df.cell == "BC"]
        for cell in ("HR", "BR", "HC"):
            s = df[df.cell == cell]
            gap = s.read_x.mean() - bc.read_x.mean()
            # attribution of the gap: group mean minus BC mean of each attribution term
            terms = {f"{c}|{rg}": float(s[f"{c}|{rg}"].mean() - bc[f"{c}|{rg}"].mean()) for c in COMPS for rg in REGIONS}
            tot = sum(terms.values())
            comp = {c: sum(terms[f"{c}|{rg}"] for rg in REGIONS) for c in COMPS}
            reg = {rg: sum(terms[f"{c}|{rg}"] for c in COMPS) for rg in REGIONS}
            cand = {k: float(sum(s[f"{k}|{rg}"].mean() - bc[f"{k}|{rg}"].mean() for rg in REGIONS)) for k in ("zhao_h", "zhao_r", "coconot_c")}
            e[cell] = {"natural_gap": float(gap), "attributed_gap": float(tot),
                       "share_by_component": {c: v / tot for c, v in comp.items()},
                       "share_by_region": {rg: v / tot for rg, v in reg.items()},
                       "share_component_x_region": {k: v / tot for k, v in terms.items()},
                       "share_candidates_within_rest": {k: v / tot for k, v in cand.items()}}  # fmt: skip
        e["eig"] = {g: {"top1_over_trace": meta["eig"][g]["top_vals"][0] / meta["eig"][g]["trace"] if meta["eig"][g]["trace"] else None,
                        "top5": meta["eig"][g]["top_vals"][:5], "cos_top_with": meta["eig"][g]["cos_top_with"]} for g in meta["eig"]}  # fmt: skip
        res[m] = e
    (OUT0 / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("run", "score"), required=True)
    {"run": phase_run, "score": phase_score}[ap.parse_args().phase]()
