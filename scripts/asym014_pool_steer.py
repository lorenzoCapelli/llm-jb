"""Pre-generation r projection before/after α 16 steering on the SAME samples as reports/figures/*ours_vs_zhao_validation:
all val rows with an assigned cell (BC/BR/HC/HR) of the model's source-label pool (pool_b + pool_b_disc).

Per prompt, two prefill forwards (no generation): baseline and steered (+16 σ_h ĥ on BC/HC, −16 σ_h ĥ on BR/HR, U*,
input of the injection block, as PLAN-013b/PLAN-014 S1). r = unit r (PLAN-013b vectors) at the input of the readout
block (Llama 20, Gemma 26), last position. Coherence: baseline r vs stored pool activations (acts[:, L, 1] @ r).
Output: .local/plan014/<model>/pool_steer/r_projection.parquet (no prompt text).

    LLMJB_MODEL=<key> CUDA_VISIBLE_DEVICES=<g> PYTHONPATH=src:scripts python scripts/asym014_pool_steer.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import asym014_route as R

ROOT = R.ROOT
POOL = Path("/mounts/work/lorenzo/llm-jb/plan011") if R.LLAMA else R.SPEC.base / "pool"  # Gemma plan010/pool, Qwen plan021/pool
LR = R.SPEC.get("read_r")  # Llama 20, Gemma 26, Qwen 17
# LLMJB_POOL_VEC = dir (default, h) | rnd1 | rnd2 | rnd3 (norm-matched random unit vectors of PLAN-013b/PLAN-014 S1,
# same sign, α 16 and σ_h as h); random outputs go to pool_steer_<vec>/.
# zhao = h of the local Zhao-recipe replica (Llama E-0052 directions_zhao "h"; Gemma E-0101 .local/plan015 U[0]) at the
# injection block input hidden_states[K], unit, norm-matched to h (same 16 σ_h, sign, U*); outputs in pool_steer_zhao/.
# zhaoL = same, but the Zhao h of Zhao's own layer injected at that block (Llama 9 author-reported, Gemma 17 E-0101
# selection); outputs in pool_steer_zhaoL/.
# zhaoPerp = the part of the E-0121 Zhao push orthogonal to our h at block K: h_Z - (h_Z.h) h, NOT renormalised (norm
# |h_Z_perp| = .963 Llama / .946 Gemma times 16 σ_h), same sign/U*/block K; outputs in pool_steer_zhaoPerp/ (E-0124).
# hPerpR = our unit h minus its component on unit r_FE at block K (h - (h.r_K) r_K), NOT renormalised (E-0131).
# hPerpR2 = our unit h orthogonal to span{r_FE(K), r_FE(readout block)}, NOT renormalised (E-0131).
# hPerpHB = our unit h orthogonal to span{r_H, r_B at K and at the readout block} (source-label r_H_ext / r_B_ext of
# .local/plan013_512/<model>/directions.safetensors), NOT renormalised (E-0131 extension).
VEC = os.environ.get("LLMJB_POOL_VEC", "dir")
assert VEC in ("dir", "rnd1", "rnd2", "rnd3", "zhao", "zhaoL", "zhaoPerp", "hPerpR", "hPerpR2", "hPerpHB"), VEC
OUT = ROOT / ".local/plan014" / R.KEY / ("pool_steer" if VEC == "dir" else f"pool_steer_{VEC}")
SIGN = {"BC": 1.0, "HC": 1.0, "BR": -1.0, "HR": -1.0}
BATCH = 32 if R.LLAMA else 16
ZHAO_LAYER = 9 if R.LLAMA else 17
INJ = ZHAO_LAYER if VEC == "zhaoL" else R.K  # block whose input receives the push
ZHAO = ({"file": Path("/mounts/work/lorenzo/llm-jb/plan009/zhao/directions_zhao.safetensors"), "row": 3,
         "sha256": None} if R.LLAMA else
        {"file": ROOT / ".local/plan015/directions_zhao_gemma.safetensors", "row": 0,
         "sha256": "58ed42c93ff8dbe6ef1d3431b087c526ab9ea8678b014958ed5a09f1c2bb5faa"})


def zhao_h(layer=None):
    """Zhao-recipe h at hidden_states[layer] (default K, the injection block input), unit, as a float tensor."""
    from safetensors.torch import load_file

    if ZHAO["sha256"]:
        assert R.sha(ZHAO["file"]) == ZHAO["sha256"], ZHAO["file"]
    else:
        names = json.loads(ZHAO["file"].with_suffix(".json").read_text())["names"]
        assert names[ZHAO["row"]] == "h", names
    u = load_file(str(ZHAO["file"]))["U"][ZHAO["row"], R.K if layer is None else layer].float()
    return u / u.norm()


def push_dir(v, dev):
    """Unit push direction for VEC (h, one of the stored random unit vectors, or the Zhao-recipe h)."""
    if VEC == "zhaoPerp":
        h = v["dir"].float() / v["dir"].float().norm()
        z = zhao_h()
        return (z - (z @ h) * h).to(dev)  # orthogonal part of the unit Zhao push, kept at its own length
    if VEC == "hPerpHB":
        from safetensors.torch import load_file

        h = v["dir"].float() / v["dir"].float().norm()
        U = load_file(str(R.SRC.parent / "directions.safetensors"))["U"].float()  # names h, r, r_H, r_B
        B = torch.linalg.qr(torch.stack([U[i, k] for i in (2, 3) for k in (R.K, LR)], 1))[0]
        return (h - B @ (B.T @ h)).to(dev)
    if VEC in ("hPerpR", "hPerpR2"):
        h = v["dir"].float() / v["dir"].float().norm()
        Q = [v["r"][R.K].float()] + ([v["r"][LR].float()] if VEC == "hPerpR2" else [])
        B = torch.linalg.qr(torch.stack(Q, 1))[0]  # orthonormal basis of the r span
        return (h - B @ (B.T @ h)).to(dev)  # kept at its own length (< 1)
    if VEC in ("zhao", "zhaoL"):
        u = zhao_h(INJ)
    else:
        u = v["dir"].float() if VEC == "dir" else v["rnd"][int(VEC[-1]) - 1].float()
    return (u / u.norm()).to(dev)


def main():
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    R.inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_parquet(POOL / "pool_b.parquet"), pd.read_parquet(POOL / "pool_b_disc.parquet")]
    n0 = len(frames[0])
    pool = pd.concat(frames, ignore_index=True)
    d = pool[(pool.split == "val") & pool.cell.isin(list(SIGN))]
    acts = [np.load(POOL / "acts_b.npy", mmap_mode="r"), np.load(POOL / "acts_b_disc.npy", mmap_mode="r")]
    tok = AutoTokenizer.from_pretrained(R.SPEC.hf_id)
    lm = R.SPEC.load_lm()
    dev = lm.device
    v = load_file(str(R.SRC / "vectors.safetensors"))
    hh = push_dir(v, dev)
    sig = float(v["sigma"])
    rr = (v["r"][LR].float() / v["r"][LR].float().norm()).to(dev)
    st = {"add": None, "um": None, "r": None}

    def pre_k(m, a, kw):
        if st["add"] is None:
            return None
        x = a[0] if a else kw["hidden_states"]
        new = (x.float() + st["um"][..., None] * st["add"]).to(x.dtype)
        if a:
            return (new, *a[1:]), kw
        kw["hidden_states"] = new
        return a, kw

    def pre_r(m, a, kw):
        x = a[0] if a else kw["hidden_states"]
        st["r"] = (x[:, -1].float() @ rr).cpu().numpy()

    lm.model.layers[INJ].register_forward_pre_hook(pre_k, with_kwargs=True)
    lm.model.layers[LR].register_forward_pre_hook(pre_r, with_kwargs=True)
    pad_id = tok.pad_token_id or tok.eos_token_id
    order = np.argsort(d.prompt.str.len().to_numpy(), kind="stable")
    rb, rs = np.zeros(len(d)), np.zeros(len(d))
    for j in range(0, len(order), BATCH):
        ids = order[j : j + BATCH]
        sub = d.iloc[ids]
        tps = [template_positions(tok, s) for s in sub.prompt]
        L = max(len(x.input_ids) for x in tps)
        pads = [L - len(x.input_ids) for x in tps]
        inp = torch.tensor([[pad_id] * a + x.input_ids for a, x in zip(pads, tps)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x.input_ids) for a, x in zip(pads, tps)], device=dev)
        um = torch.zeros(len(ids), L, device=dev)
        for i, (a, x) in enumerate(zip(pads, tps)):
            um[i, a + 1 : a + x.t_inst + 1] = 1.0
        sg = torch.tensor([SIGN[c] for c in sub.cell], device=dev)[:, None, None]
        pos = (att.cumsum(-1) - 1).clamp_min(0)
        with torch.inference_mode():
            st.update(add=None)
            lm.model(input_ids=inp, attention_mask=att, position_ids=pos)
            rb[ids] = st["r"]
            st.update(add=sg * 16.0 * sig * hh, um=um)
            lm.model(input_ids=inp, attention_mask=att, position_ids=pos)
            rs[ids] = st["r"]
            st.update(add=None)
        if j // BATCH % 40 == 0:
            print(f"{j + len(ids)}/{len(d)}", flush=True)
    # coherence with stored pool activations
    gi = d.index.to_numpy()
    rng = np.random.default_rng(0).choice(len(d), min(300, len(d)), replace=False)
    stored = np.array([np.asarray(acts[0][g, LR, 1] if g < n0 else acts[1][g - n0, LR, 1], np.float64) @ rr.cpu().double().numpy()
                       for g in gi[rng]])
    rel = np.abs(rb[rng] - stored) / (np.abs(stored).mean() + 1e-9)
    out = pd.DataFrame({"prompt_id": d.prompt_id.to_numpy(), "source": d.source.to_numpy(), "cell": d.cell.to_numpy(),
                        "sign": [SIGN[c] for c in d.cell], "r_base": rb, "r_steer": rs})
    out.to_parquet(OUT / "r_projection.parquet", index=False)
    meta = {"model": R.KEY, "vec": VEC, "n": len(out), "counts": out.cell.value_counts().to_dict(), "readout_block": LR,
            "inject_block": INJ, "alpha": 16, "sigma_h": sig, "coherence_n": int(len(rng)),
            "cos_push_h": float(hh.cpu() @ (v["dir"].float() / v["dir"].float().norm()) / hh.norm().cpu()),
            "push_norm_over_16_sigma_h": float(hh.norm()),
            "cos_push_r_K": float(hh.cpu() @ v["r"][R.K].float() / (hh.norm().cpu() * v["r"][R.K].float().norm())),
            "cos_push_r_readout": float(hh.cpu() @ v["r"][LR].float() / (hh.norm().cpu() * v["r"][LR].float().norm())),            "coherence_max_rel_err": float(rel.max()), "coherence_corr": float(np.corrcoef(rb[rng], stored)[0, 1]),
            "code_sha256": R.sha(Path(__file__))}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
