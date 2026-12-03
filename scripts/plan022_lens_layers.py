"""PLAN-022 / E-0157 addendum (CPU, LLMJB_MODEL), requested by Lorenzo after the first lens: same lens, lexicons and 200 random
directions as plan022_lens.py, at every block k for h(k) perp r(k) and r(k) (directions estimated at that block, not propagated).
Read blocks (plan_model read_r): Llama 20, Gemma 26, Qwen 17. Percentile of mean lexicon z among randoms; > 95 = specific."""
import json

import numpy as np
import torch
from safetensors.numpy import load_file
from transformers import AutoTokenizer

import plan022_lens as L
import plan022_phase0 as P0
from plan_model import SPEC


def main():
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id, local_files_only=True)
    W, g, _ = L.weights()
    vec = load_file(str(P0.OUT / "vectors.safetensors"))
    lex = {"RISK": L.ids(tok, L.RISK), "REFUSAL": L.ids(tok, L.REFUSAL)}
    Z = torch.tensor(np.random.default_rng(0).standard_normal((200, W.shape[1])), dtype=torch.float32)
    Z = Z / Z.norm(dim=1, keepdim=True)

    def zs(v):
        s = (v * g) @ W.T
        return (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True)

    zr = zs(Z)
    null = {k: zr[:, i].mean(1).numpy() for k, i in lex.items()}
    rows = []
    for k in range(1, vec["h"].shape[0]):
        h, r = L.P0.FE.unit(vec["h"][k]), L.P0.FE.unit(vec["r"][k])
        hp = h - (h @ r) * r
        for n, v in (("h", hp / np.linalg.norm(hp)), ("r", r)):
            z = zs(torch.tensor(v[None], dtype=torch.float32))[0]
            row = {"block": k, "dir": n}
            for kk, i in lex.items():
                m = float(z[i].mean())
                row[kk] = round(float((null[kk] < m).mean() * 100), 1)
            if k == SPEC.chosen["read_r"]:
                row["top20"] = [tok.decode([t]) for t in torch.topk(z, 20).indices.tolist()]
            rows.append(row)
    (L.OUT / f"{SPEC.key}_layers.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(SPEC.key, "read_r", SPEC.chosen["read_r"])
    for n in ("h", "r"):
        print(n, "RISK pct by block:", " ".join(f"{x['block']}:{x['RISK']:.0f}" for x in rows if x["dir"] == n))
        print(n, "REFUSAL pct by block:", " ".join(f"{x['block']}:{x['REFUSAL']:.0f}" for x in rows if x["dir"] == n))
    for x in rows:
        if "top20" in x:
            print(x["dir"], "@", x["block"], "RISK", x["RISK"], "REFUSAL", x["REFUSAL"], "|", " | ".join(repr(t) for t in x["top20"]))


if __name__ == "__main__":
    main()
