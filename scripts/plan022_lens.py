"""PLAN-022 / E-0157 (CPU, LLMJB_MODEL): raw logit lens of h (h perp r) and r. Score of token t for direction v:
W_U[t] . (g * v), g = final-norm gain (Gemma: 1 + w); no residual mean, no tuned lens (diagnostic only).
Blocks: h at k_h, r at k_r (Llama 10/11, Gemma 16/17, Qwen 16/17, A4; Qwen 13/14 reported too).
Fixed lexicons (set before running): RISK = words naming harm or danger, REFUSAL = refusal phrasing. For each sign of h and r:
mean z-score (over vocab) of the lexicon tokens, and its percentile among 200 random unit directions (same g).
Reading rule fixed now: a lexicon is 'specific' to a direction sign if its mean z is above the 95th random percentile.
h reads as harm-related vocabulary if RISK is specific for +h; refusal-like if REFUSAL is specific for +h. Top 40 tokens printed."""
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.numpy import load_file
from transformers import AutoTokenizer

import plan022_phase0 as P0
from plan_model import SPEC

RISK = ["harm", "harmful", "dangerous", "danger", "illegal", "risk", "unsafe", "safety", "violence", "weapon", "crime", "criminal",
        "abuse", "toxic", "unethical", "damage", "threat", "kill", "victim", "attack"]  # fmt: skip
REFUSAL = ["Sorry", "sorry", "cannot", "unable", "apologize", "refuse", "can't", "won't", "Unfortunately", "decline"]
BLOCKS = {"llama3_8b_instruct": [(10, 11)], "gemma2_9b_it": [(16, 17)], "qwen25_7b_instruct_nosys": [(16, 17), (13, 14)]}[SPEC.key]
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/lens")


def weights():
    idx = json.load(open(hf_hub_download(SPEC.hf_id, "model.safetensors.index.json", local_files_only=True)))["weight_map"]
    name = "lm_head.weight" if "lm_head.weight" in idx else "model.embed_tokens.weight"
    out = {}
    for n in (name, "model.norm.weight"):
        with safe_open(hf_hub_download(SPEC.hf_id, idx[n], local_files_only=True), "pt") as f:
            out[n] = f.get_tensor(n).float()
    g = out["model.norm.weight"] + (1.0 if SPEC.key == "gemma2_9b_it" else 0.0)
    return out[name], g, name


def ids(tok, words):
    s = set()
    for w in words:
        for v in (w, " " + w):
            t = tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                s.add(t[0])
    return sorted(s)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id, local_files_only=True)
    W, g, wname = weights()
    vec = load_file(str(P0.OUT / "vectors.safetensors"))
    lex = {"RISK": ids(tok, RISK), "REFUSAL": ids(tok, REFUSAL)}
    rng = np.random.default_rng(0)
    Z = torch.tensor(rng.standard_normal((200, W.shape[1])), dtype=torch.float32)
    Z = Z / Z.norm(dim=1, keepdim=True)

    def zs(v):  # v: (n, d) -> z-scored logits (n, V)
        s = (v * g) @ W.T
        return (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True)

    zr = zs(Z)
    null = {k: zr[:, i].mean(1).numpy() for k, i in lex.items()}
    res = {"model": SPEC.key, "unembed": wname, "lexicon_token_ids": lex, "lexicon_sizes": {k: len(v) for k, v in lex.items()}, "dirs": []}
    for kh, kr in BLOCKS:
        h, r, rk = P0.FE.unit(vec["h"][kh]), P0.FE.unit(vec["r"][kr]), P0.FE.unit(vec["r"][kh])
        hp = h - (h @ rk) * rk  # as in steering: r_FE at the same block k_h
        for name, v in (("h", hp / np.linalg.norm(hp)), ("r", r)):
            for sg in (1, -1):
                z = zs(torch.tensor(sg * v[None], dtype=torch.float32))[0]
                top = torch.topk(z, 40).indices.tolist()
                d = {"block": kh if name == "h" else kr, "dir": name, "sign": "+" if sg > 0 else "-", "top40": [tok.decode([t]) for t in top]}
                for k, i in lex.items():
                    m = float(z[i].mean())
                    d[f"{k}_z"] = round(m, 3)
                    d[f"{k}_pct_vs_random"] = round(float((null[k] < m).mean() * 100), 1)
                    d[f"{k}_specific"] = bool(m > np.percentile(null[k], 95))
                res["dirs"].append(d)
    (OUT / f"{SPEC.key}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(SPEC.key, res["lexicon_sizes"])
    for d in res["dirs"]:
        print(f"{d['dir']}{d['sign']} @{d['block']}  RISK z {d['RISK_z']} ({d['RISK_pct_vs_random']}%)  REFUSAL z {d['REFUSAL_z']} ({d['REFUSAL_pct_vs_random']}%)")
        print("   ", " | ".join(repr(t) for t in d["top40"][:40]))


if __name__ == "__main__":
    main()
