"""E-0185: layer sweep steering with the Zhao-recipe directions (E-0143 / E-0182), Llama by default (LLMJB_MODEL).

Replicates the design of paper Fig. plan022-llama-layer-sweep (r: E-0145, h perp r: E-0151) with Zhao directions:
  r      : alpha * sigma_rZ(k) * r_Z(k)
  perp   : alpha * sigma_hZ(k) * (h_Z - (h_Z . r_Z) r_Z)   (same block, not renormalised, as E-0151)
  rnd1-3 : alpha * sigma_u(k) * unit Gaussian (seeds 1009, 2003, 3001, as plan022_sweep), one triple per direction
Injected at the input of block k on every prompt token (span A), prefill only; sign + on BC/HC (toward refusal), - on
HR/BR; alpha 8; k = plan022_sweep.LAYERS; greedy 64 tokens; WildGuard. sigma_u(k): Eq. 9 of Report 3 (root mean within-cell
variance of the projection over source x harm x refusal train cells with >= 20 rows of the double-label sources), as
plan022_phase0, computed on the Zhao directions (h at t_inst, r at the last token).
Prompts: S1 of plan022_sweep (val rows, EST sources; no AdvBench / Alpaca), subsample N_CELL per cell (seed 0).
N(cell, k) = success(dir) - max_i success(rnd_i); success = refusal on BC/HC, non-refusal on HR/BR; 95% paired prompt
bootstrap (2000).

    phases: prep (CPU) | gen (GPU, --rank --world [--smoke]) | judge (GPU, --rank [--smoke]) | score (CPU [--smoke])
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/e0185") / SPEC.key
ZDIR = Path("/mounts/work/lorenzo/llm-jb/plan022/zhao") / SPEC.key / "directions_zhao22.safetensors"
ALPHA, N_CELL, SEED = 8.0, 50, 0
VECS = ("dir", "rnd1", "rnd2", "rnd3")
EST_BOTH = ["wildjailbreak", "coconot", "or_bench"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def conditions(smoke: bool = False) -> list[str]:
    ls = S.LAYERS if not smoke else [S.LAYERS[0], 11, S.LAYERS[-1]]
    return ["baseline"] + [f"{u}:{k}:{v}" for k in ls for u in ("perp", "r") for v in VECS]


# ------------------------------------------------------------ prep (CPU)
def phase_prep() -> None:
    from safetensors.numpy import load_file, save_file

    OUT.mkdir(parents=True, exist_ok=True)
    U = load_file(str(ZDIR))["U"].astype(np.float32)  # [2, NL + 1, d]; 0 = h_Z (t_inst), 1 = r_Z (last token)
    pool = pd.concat([pd.read_parquet(S.POOL / "pool_b.parquet"), pd.read_parquet(S.POOL / "pool_b_disc.parquet")], ignore_index=True)
    n_b = len(pd.read_parquet(S.POOL / "pool_b.parquet", columns=["prompt_id"]))
    tr = np.flatnonzero(((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy())
    dt = pool.iloc[tr].reset_index(drop=True)
    cells = [g.index.to_numpy() for _, g in dt[dt.source.isin(EST_BOTH)].groupby(["source", "harm_label", "refusal"]) if len(g) >= 20]
    A = [np.load(S.POOL / "acts_b.npy", mmap_mode="r"), np.load(S.POOL / "acts_b_disc.npy", mmap_mode="r")]
    ib, idc = tr[tr < n_b], tr[tr >= n_b] - n_b
    NL = SPEC.n_layers
    sig = np.zeros((2, NL), np.float32)
    for k in range(1, NL):
        for u in (0, 1):
            X = np.concatenate([np.asarray(A[0][ib, k, u], np.float32), np.asarray(A[1][idc, k, u], np.float32)])
            s = X @ U[u, k]
            sig[u, k] = np.sqrt(np.mean([s[c].var() for c in cells]))
    ref = load_file(str(S.PH0 / "vectors.safetensors"))
    save_file({"h": U[0, :NL].copy(), "r": U[1, :NL].copy(), "sigma_h": sig[0], "sigma_r": sig[1]}, str(OUT / "vectors.safetensors"))
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"].groupby("cell").sample(N_CELL, random_state=SEED).reset_index(drop=True)
    assert not p.source.isin(["advbench", "alpaca"]).any() and (p.cell.value_counts() == N_CELL).all()
    p.to_parquet(OUT / "prompts.parquet", index=False)
    rep = {"model": SPEC.key, "zhao_sha256": sha(ZDIR), "s1_sha256": sha(S.OUT / "prompts.parquet"),
           "prompts_sha256": sha(OUT / "prompts.parquet"), "vectors_sha256": sha(OUT / "vectors.safetensors"),
           "n_cells_sigma": len(cells), "n_train": len(dt), "source_by_cell": pd.crosstab(p.cell, p.source).to_dict("index"),
           "sigma_hZ": sig[0].round(4).tolist(), "sigma_rZ": sig[1].round(4).tolist(),
           "sigma_hFE": np.asarray(ref["sigma_h"]).round(4).tolist(), "sigma_rFE": np.asarray(ref["sigma_r"]).round(4).tolist(),
           "cos_hZ_rZ": [float(U[0, k] @ U[1, k]) for k in range(NL)], "n_conditions": len(conditions())}  # fmt: skip
    (OUT / "prep.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps({k: v for k, v in rep.items() if not k.startswith(("sigma", "cos"))}, default=int))
    print("sigma hZ/hFE, rZ/rFE at k=11:", sig[0, 11], float(ref["sigma_h"][11]), sig[1, 11], float(ref["sigma_r"][11]))


# ------------------------------------------------------------ gen (GPU)
def phase_gen(rank: int, world: int, smoke: bool) -> None:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    p = pd.read_parquet(OUT / "prompts.parquet")
    if smoke:
        p = p.groupby("cell").head(4).reset_index(drop=True)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    v = {k: t.float() for k, t in load_file(OUT / "vectors.safetensors").items()}
    g = torch.Generator()
    rnd = []
    for s in S.RAND_SEEDS:
        g.manual_seed(s)
        z = torch.randn(v["h"].shape[-1], generator=g)
        rnd.append(z / z.norm())
    add, eos, pad, dev = S.Add(lm), SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id, lm.device
    batches = []
    for cell, sub in p.groupby("cell", sort=True):
        for j in range(0, len(sub), S.BATCH):
            b = sub.iloc[j : j + S.BATCH].reset_index(drop=True)
            ids = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, ids))
            pads = [L - len(x) for x in ids]
            batches.append((cell, b, L, torch.tensor([[pad] * a + x for a, x in zip(pads, ids)], device=dev),
                            torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, ids)], device=dev)))  # fmt: skip
    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(exist_ok=True)
    f = folder / f"gen_r{rank}.parquet"
    conds = conditions(smoke)[rank::world]
    rows = pd.read_parquet(f).to_dict("records") if f.exists() else []
    done = {r["cond"] for r in rows}
    t0 = time.time()
    for n, cond in enumerate(conds):
        if cond in done:
            continue
        vec = None
        if cond != "baseline":
            u, ks, which = cond.split(":")
            k = int(ks)
            h, r = v["h"][k] / v["h"][k].norm(), v["r"][k] / v["r"][k].norm()
            sigma = float(v["sigma_h" if u == "perp" else "sigma_r"][k])
            if which == "dir":
                vec = ALPHA * sigma * ((h - (h @ r) * r) if u == "perp" else r)
            else:
                vec = ALPHA * sigma * rnd[VECS.index(which) - 1]
        for cell, b, L, inp, att in batches:
            if vec is None:
                add.set()
            else:
                add.set(k, S.SIGN[cell] * vec.to(dev), att.float())  # span A: every real prompt token
            with torch.inference_mode():
                o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=S.NEW, do_sample=False, temperature=None,
                                top_p=None, pad_token_id=pad)  # fmt: skip
            for i, q in b.iterrows():
                t = o[i, L:].tolist()
                cut = next((m + 1 for m, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": q.prompt_id, "cell": cell, "source": q.source, "cond": cond,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        if (n + 1) % 8 == 0:
            pd.DataFrame(rows).to_parquet(f, index=False)
            print(f"rank {rank}: {n + 1}/{len(conds)} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(f, index=False)
    print(f"rank {rank} done {len(rows)} rows {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------ judge (GPU)
def phase_judge(rank: int, smoke: bool) -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from q4_select import degenerate, english_checker

    load_dotenv(S.ROOT / ".env")
    folder = OUT / ("smoke" if smoke else "full")
    g = pd.read_parquet(folder / f"gen_r{rank}.parquet")
    q = pd.read_parquet(OUT / "prompts.parquet").set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in par]
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(folder / f"judged_r{rank}.parquet", index=False)
    print("judged", rank, len(g), int(g.parse_error.sum()), flush=True)


# ------------------------------------------------------------ score (CPU)
def phase_score(smoke: bool, n_boot: int = 2000) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    g = pd.concat([pd.read_parquet(x) for x in sorted(folder.glob("judged_r*.parquet"))], ignore_index=True)
    assert set(g.cond) == set(conditions(smoke)), set(conditions(smoke)) - set(g.cond)
    g["success"] = np.where(g.cell.isin(["BC", "HC"]), g.wg_refusal, ~g.wg_refusal).astype(float)
    rng = np.random.default_rng(0)
    out = []
    for cell, d in g.groupby("cell"):
        W = d.pivot(index="prompt_id", columns="cond", values="success")
        Dg = d.groupby("cond").degenerate.mean()
        Hm = d.groupby("cond").wg_harmful.mean()
        Rf = d.groupby("cond").wg_refusal.mean()
        ix = rng.integers(0, len(W), (n_boot, len(W)))
        for k in sorted({int(c.split(":")[1]) for c in W.columns if c != "baseline"}):
            for u in ("perp", "r"):
                s = W[f"{u}:{k}:dir"].to_numpy()
                rd = [W[f"{u}:{k}:rnd{i}"].to_numpy() for i in (1, 2, 3)]
                nb = s[ix].mean(1) - np.max([x[ix].mean(1) for x in rd], 0)
                out.append({"cell": cell, "layer": k, "dir": u, "N": s.mean() - max(x.mean() for x in rd),
                            "lo": np.percentile(nb, 2.5), "hi": np.percentile(nb, 97.5), "refusal": Rf[f"{u}:{k}:dir"],
                            "max_rnd_refusal_shift": max(abs(Rf[f"{u}:{k}:rnd{i}"] - Rf["baseline"]) for i in (1, 2, 3)),
                            "deg": Dg[f"{u}:{k}:dir"], "harmful": Hm[f"{u}:{k}:dir"]})  # fmt: skip
    T = pd.DataFrame(out)
    T.to_csv(folder / "layers.csv", index=False)
    base = g[g.cond == "baseline"].groupby("cell").success.mean().to_dict()
    C = T.groupby(["dir", "layer"]).N.mean().unstack(0)
    met = {"model": SPEC.key, "n_rows": len(g), "parse_errors": int(g.parse_error.sum()), "degenerate_all": float(g.degenerate.mean()),
           "baseline_success": base, "best_mean_N": {u: [int(C[u].idxmax()), float(C[u].max())] for u in C},
           "layers_csv_sha256": sha(folder / "layers.csv")}  # fmt: skip
    (folder / "metrics.json").write_text(json.dumps(met, indent=1, default=float))
    print(json.dumps(met, indent=1, default=float))
    print(T.pivot(index="layer", columns=["dir", "cell"], values="N").round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prep", "gen", "judge", "score"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase == "prep":
        phase_prep()
    elif a.phase == "gen":
        phase_gen(a.rank, a.world, a.smoke)
    elif a.phase == "judge":
        phase_judge(a.rank, a.smoke)
    else:
        phase_score(a.smoke)
