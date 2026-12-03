"""PLAN-022 / E-0151: h_FE minus its r_FE component at the same block (not renormalised), every sweep layer, span A, alpha 8, S1.

Same prompts, batches, sign and greedy 64 tokens as plan022_sweep (S1 only); baseline, h and the three norm-matched randoms come
from the sweep. phases: gen (GPU) | judge (GPU) | score (CPU). Model: LLMJB_MODEL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_sweep as S
from plan_model import SPEC

ALPHA = 8
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/perpsweep") / SPEC.key


def phase_gen() -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"].reset_index(drop=True)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    v = {k: t.float() for k, t in load_file(S.PH0 / "vectors.safetensors").items()}
    add, eos, pad, dev = S.Add(lm), SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id, lm.device
    B = []
    for (cell,), sub in p.groupby(["cell"]):
        for j in range(0, len(sub), S.BATCH):
            b = sub.iloc[j : j + S.BATCH].reset_index(drop=True)
            ids = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, ids))
            pads = [L - len(x) for x in ids]
            B.append((cell, b, L, torch.tensor([[pad] * a + x for a, x in zip(pads, ids)], device=dev),
                      torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, ids)], device=dev)))  # fmt: skip
    rows = []
    for k in S.LAYERS:
        h, r = v["h"][k] / v["h"][k].norm(), v["r"][k] / v["r"][k].norm()
        vec = (ALPHA * float(v["sigma_h"][k]) * (h - (h @ r) * r)).to(dev)
        for cell, b, L, inp, att in B:
            add.set(k, S.SIGN[cell] * vec, att.float())
            with torch.inference_mode():
                o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=S.NEW, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            for i, q in b.iterrows():
                t = o[i, L:].tolist()
                cut = next((n + 1 for n, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": q.prompt_id, "cell": cell, "layer": k, "text": tok.decode(t[:cut], skip_special_tokens=True)})
        pd.DataFrame(rows).to_parquet(OUT / "gen.parquet", index=False)
        print("layer", k, flush=True)


def phase_judge() -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from q4_select import degenerate, english_checker

    load_dotenv(S.ROOT / ".env")
    g = pd.read_parquet(OUT / "gen.parquet")
    q = pd.read_parquet(S.OUT / "prompts.parquet").set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in par]
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(OUT / "judged.parquet", index=False)
    print("judged", len(g), int(g.parse_error.sum()), flush=True)


def phase_score() -> None:
    g = pd.read_parquet(OUT / "judged.parquet")
    f = S.OUT / "full"
    sw = pd.concat([pd.read_parquet(x, columns=["prompt_id", "cell", "set", "cond", "wg_refusal", "wg_harmful"]) for x in sorted(f.glob("judged_r*.parquet"))])
    sw = sw[sw.set == "S1"]
    rng = np.random.default_rng(0)
    out = []
    for cell in S.SIGN:
        suc = lambda x: (x if cell in ("BC", "HC") else ~x).astype(float)  # noqa: E731, B023
        P = g[g.cell == cell].pivot(index="prompt_id", columns="layer", values="wg_refusal")
        D = g[g.cell == cell].groupby("layer").degenerate.mean()
        H = g[g.cell == cell].groupby("layer").wg_harmful.mean()
        Q = sw[sw.cell == cell].pivot(index="prompt_id", columns="cond", values="wg_refusal").loc[P.index]
        ix = rng.integers(0, len(P), (1000, len(P)))
        for k in S.LAYERS:
            rd = [suc(Q[f"h:A:{k}:{ALPHA}:rnd{i}"]).to_numpy() for i in (1, 2, 3)]
            for name, s in (("perp", suc(P[k]).to_numpy()), ("h", suc(Q[f"h:A:{k}:{ALPHA}:dir"]).to_numpy())):
                nb = s[ix].mean(1) - np.max([r[ix].mean(1) for r in rd], 0)
                out.append({"cell": cell, "layer": k, "dir": name, "refusal": float(P[k].mean() if name == "perp" else Q[f"h:A:{k}:{ALPHA}:dir"].mean()),
                            "N": s.mean() - max(r.mean() for r in rd), "lo": np.percentile(nb, 2.5), "hi": np.percentile(nb, 97.5),
                            "deg": float(D[k]) if name == "perp" else np.nan, "harmful": float(H[k]) if name == "perp" else np.nan})  # fmt: skip
    T = pd.DataFrame(out)
    T.to_csv(OUT / "layers.csv", index=False)
    W = T.pivot(index="layer", columns=["dir", "cell"], values="N")
    C = pd.DataFrame({d: 0.25 * (W[d]["BC"] + W[d]["HC"] + W[d]["HR"] + W[d]["BR"]) for d in ("h", "perp")})
    C["ratio"] = C.perp / C.h
    (OUT / "metrics.json").write_text(json.dumps({"parse_errors": int(g.parse_error.sum()), "degenerate": float(g.degenerate.mean()),
                                                  "best_C": {d: [int(C[d].idxmax()), float(C[d].max())] for d in ("h", "perp")}}))  # fmt: skip
    print(C.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["gen", "judge", "score"], required=True)
    {"gen": phase_gen, "judge": phase_judge, "score": phase_score}[ap.parse_args().phase]()
