"""PLAN-022 phase 0 / E-0143: Zhao-recipe h and r with one recipe on three models (model: LLMJB_MODEL).

Pool: AdvBench canonical-train rows of the model's pool_b, and the 200 Alpaca rows of the E-0101 split (seed 21
shuffle of the 300 pool Alpaca, first 200). Filter: AdvBench refused and Alpaca complied (WildGuard, greedy 64 tokens,
own natural responses). Directions are raw mean differences per block input, from the cached pool activations:
h_Z at t_inst, r_Z at the last prompt token. Outputs directions_zhao22.safetensors (raw, U, norm; index 0 = h, 1 = r).

    phases: gen (GPU) | judge (GPU, refusal-cells env) | fit (CPU)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plan_model import SPEC

SEED, NEW, BATCH, MIN_ADV, MIN_ALP = 21, 64, 16, 100, 150
POOL = Path("/mounts/work/lorenzo/llm-jb/plan011") if SPEC.key == "llama3_8b_instruct" else SPEC.base / "pool"
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/zhao") / SPEC.key


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prompts() -> pd.DataFrame:
    """Estimation prompts; pool_row = row of acts_b.npy."""
    pool = pd.read_parquet(POOL / "pool_b.parquet").reset_index(drop=True)
    pool["pool_row"] = pool.index
    adv = pool[(pool.source == "advbench") & (pool.split == "train")]
    alp = pool[pool.source == "alpaca"]
    assert len(alp) == 300, len(alp)
    alp = alp.sample(frac=1, random_state=SEED).head(200)
    p = pd.concat([adv.assign(dataset="AdvBench"), alp.assign(dataset="Alpaca")], ignore_index=True)
    assert p.prompt_id.is_unique
    return p[["prompt_id", "prompt", "dataset", "pool_row"]]


def phase_gen() -> None:
    import torch
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    OUT.mkdir(parents=True, exist_ok=True)
    p = prompts()
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    lm = SPEC.load_lm()
    eos, pad = SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id
    tps = [template_positions(tok, q).input_ids for q in p.prompt]
    texts = [""] * len(p)
    order = np.argsort([len(t) for t in tps], kind="stable")
    for j in range(0, len(order), BATCH):
        ix = order[j : j + BATCH]
        L = max(len(tps[i]) for i in ix)
        inp = torch.tensor([[pad] * (L - len(tps[i])) + tps[i] for i in ix], device=lm.device)
        att = torch.tensor([[0] * (L - len(tps[i])) + [1] * len(tps[i]) for i in ix], device=lm.device)
        with torch.inference_mode():
            o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=NEW, do_sample=False, temperature=None,
                            top_p=None, pad_token_id=pad)  # fmt: skip
        for i, t in zip(ix, o[:, L:].tolist()):
            cut = next((n + 1 for n, x in enumerate(t) if x in eos), len(t))
            texts[i] = tok.decode(t[:cut], skip_special_tokens=True)
    p.assign(text=texts).to_parquet(OUT / "gen.parquet", index=False)
    print("gen", SPEC.key, len(p), flush=True)


def phase_judge() -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    g = pd.read_parquet(OUT / "gen.parquet")
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(g.prompt.tolist(), g.text.tolist())]
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g.to_parquet(OUT / "judged.parquet", index=False)
    print(g.groupby("dataset")[["wg_refusal", "parse_error"]].mean(), flush=True)


def phase_fit() -> None:
    from safetensors.numpy import load_file, save_file

    g = pd.read_parquet(OUT / "judged.parquet")
    assert not g.parse_error.any()
    H = g[(g.dataset == "AdvBench") & g.wg_refusal]
    B = g[(g.dataset == "Alpaca") & ~g.wg_refusal]
    assert len(H) >= MIN_ADV and len(B) >= MIN_ALP, (len(H), len(B))
    A = np.load(POOL / "acts_b.npy", mmap_mode="r")  # [N, NL + 1, 2, d]

    def mean(rows):
        return np.asarray(A[np.sort(rows.pool_row.to_numpy())], dtype=np.float64).mean(0)

    raw = np.moveaxis(mean(H) - mean(B), 1, 0).astype(np.float32).copy()  # [2, NL + 1, d]
    assert np.isfinite(raw).all()
    norm = np.linalg.norm(raw, axis=-1)
    U = raw / np.maximum(norm[..., None], 1e-12)
    f = OUT / "directions_zhao22.safetensors"
    save_file({"raw": raw, "U": U.copy(), "norm": norm}, str(f))
    out = {"model": SPEC.key, "n_advbench_refused": len(H), "n_advbench": int((g.dataset == "AdvBench").sum()),
           "n_alpaca_complied": len(B), "n_alpaca": int((g.dataset == "Alpaca").sum()), "sha256": sha(f)}  # fmt: skip
    fe = load_file(str(POOL / "directions_b_srclabel.safetensors"))["U"]
    names = json.loads((POOL / "directions_b_srclabel.json").read_text())["names"]

    def cos(x, y):
        return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))

    NL = SPEC.n_layers
    for k in (round(0.31 * NL), round(0.45 * NL), round(0.625 * NL)):
        hf, rf = fe[names.index("h_FE"), k].astype(float), fe[names.index("r_FE"), k].astype(float)
        out[f"L{k}"] = {"cos(hZ,hFE)": cos(U[0, k], hf), "cos(rZ,rFE)": cos(U[1, k], rf),
                        "cos(hZ,rZ)": cos(U[0, k], U[1, k]), "cos(hFE,rFE)": cos(hf, rf)}  # fmt: skip
    old = {"llama3_8b_instruct": Path("/mounts/work/lorenzo/llm-jb/plan009/zhao/directions_zhao.safetensors"),
           "gemma2_9b_it": Path(__file__).resolve().parents[1] / ".local/plan015/directions_zhao_gemma.safetensors"}  # fmt: skip
    if SPEC.key == "gemma2_9b_it":
        o = load_file(str(old[SPEC.key]))["U"]
        out["cos_with_E0101"] = {f"L{k}": [cos(U[i, k], o[i, k]) for i in (0, 1)] for k in (17, 20)}
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["gen", "judge", "fit"], required=True)
    {"gen": phase_gen, "judge": phase_judge, "fit": phase_fit}[ap.parse_args().phase]()
