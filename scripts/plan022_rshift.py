"""PLAN-022 / E-0148: shift of the r projection under h steering (span A, alpha 8, chosen layers), three models (LLMJB_MODEL).

Forward only (prefill): h at block k_h pushed on the whole prompt, sign + on BC/HC and - on HR/BR; 3 norm-matched randoms.
Read <x, r_FE(l)> at the last prompt token, input of block l, l = readout (Llama 20, Gemma 26, Qwen 17) on the 400 S1 prompts.
Also saves the geometric direct part alpha*sigma_h*(h(k_h).r(l)). Output <BASE>/plan022/rshift/<model>.parquet/json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

import plan022_sweep as S
from llm_jb.data.positions import template_positions
from plan_model import SPEC

KH = {"llama3_8b_instruct": 10, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
READ = {"llama3_8b_instruct": 20, "gemma2_9b_it": 26, "qwen25_7b_instruct_nosys": 17}[SPEC.key]
ALPHA = 8.0
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/rshift")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"].reset_index(drop=True)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    v = {k: t.float() for k, t in load_file(S.PH0 / "vectors.safetensors").items()}
    d, sig, r = v["h"][KH], float(v["sigma_h"][KH]), v["r"][READ]
    g, vecs = torch.Generator(), {"dir": d / d.norm()}
    for i, s in enumerate(S.RAND_SEEDS):
        g.manual_seed(s)
        z = torch.randn(d.shape[0], generator=g)
        vecs[f"rnd{i + 1}"] = z / z.norm()
    add, grab = S.Add(lm), {}
    r = r.to(lm.device)
    lm.model.layers[READ].register_forward_pre_hook(lambda m, a, kw: grab.__setitem__("x", (a[0] if a else kw["hidden_states"])[:, -1].float() @ r), with_kwargs=True)  # fmt: skip
    pad = tok.pad_token_id or tok.eos_token_id
    rows = []
    for (cell,), sub in p.groupby(["cell"]):
        for j in range(0, len(sub), 50):
            b = sub.iloc[j : j + 50].reset_index(drop=True)
            ids = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, ids))
            pads = [L - len(x) for x in ids]
            inp = torch.tensor([[pad] * a + x for a, x in zip(pads, ids)], device=lm.device)
            att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, ids)], device=lm.device)
            mask = att.float()  # span A = every real token
            for c in ("baseline", *vecs):
                add.set() if c == "baseline" else add.set(KH, (S.SIGN[cell] * ALPHA * sig * vecs[c]).to(lm.device), mask)
                with torch.inference_mode():
                    lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0))
                rows += [{"prompt_id": q, "cell": cell, "cond": c, "r": float(x)} for q, x in zip(b.prompt_id, grab["x"].tolist())]
    f = pd.DataFrame(rows)
    f.to_parquet(OUT / f"{SPEC.key}.parquet", index=False)
    meta = {"model": SPEC.key, "k_h": KH, "readout": READ, "alpha": ALPHA, "n": len(p), "sigma_h": sig,
            "cos_h_r": float(v["h"][KH] @ v["r"][READ] / v["h"][KH].norm() / v["r"][READ].norm()),
            "direct_part": ALPHA * sig * float(v["h"][KH] @ v["r"][READ])}  # fmt: skip
    b = f[f.cond == "baseline"].set_index("prompt_id").r
    meta["sd_baseline"] = float(b.std())
    f["dr"] = f.r - f.prompt_id.map(b)
    meta["mean_dz"] = (f[f.cond != "baseline"].groupby(["cell", "cond"]).dr.mean() / b.std()).unstack().round(3).to_dict("index")
    (OUT / f"{SPEC.key}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
