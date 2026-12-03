"""Source-label-only interventions, using the verified PLAN-009/010 engines.

LLMJB_MODEL=... PYTHONPATH=src:scripts python scripts/plan013_srclabel.py 
  --exp h|r|clamp --phase prep|gen|judge|score --rank 0 --world 4 [--smoke]

Isolated outputs; original plans, specs, direction files and results stay intact.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

import plan_model as pm

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = pm.SPEC
LLAMA = ORIGINAL.key == "llama3_8b_instruct"
# PLAN-013b (LLMJB_PLAN013_TAG=512): same design with 512 new tokens, as in the cell-labelling generation.
TAG = os.environ.get("LLMJB_PLAN013_TAG", "")
assert TAG in ("", "512"), TAG
NEW_TOK = 512 if TAG == "512" else 64
BASE = ROOT / ".local" / ("plan013" + (f"_{TAG}" if TAG else "")) / ORIGINAL.key
POOL = Path("/mounts/work/lorenzo/llm-jb/plan011") if LLAMA else ORIGINAL.base / "pool"
IDS = dict(zip(("h", "r", "clamp"), (140, 140, 140) if ORIGINAL.key == "qwen25_7b_instruct_nosys" else {("", True): (85, 86, 87), ("", False): (88, 89, 90),
                                     ("512", True): (91, 92, 93), ("512", False): (94, 95, 96)}[TAG, LLAMA]))
# Roles whose record is archived (tag archive/pre-three-model-core) get no folder: using one raises KeyError instead of
# falling back to the cell-derived experiment of the same role.
EXPS = {role: p for role, n in IDS.items() if (p := next((ROOT / "experiments").glob(f"E-{n:04d}-*"), None))}
# Keep the original engine's model, attention and layer choices, but supply a unified
# h/r file with the source-label FE directions. No special Gemma FE fallback paths.
pm.SPEC = replace(ORIGINAL, base=BASE, h_dir="p9",
                  exps={**{k: v for k, v in ORIGINAL.exps.items() if k not in ("steer_h", "steer_r", "clamp")},
                        **{"clamp" if e == "clamp" else f"steer_{e}": p.name for e, p in EXPS.items()}})
import plan009_steer as S
import plan009_clamp as C

S.NEW_TOK = C.NEW_TOK = NEW_TOK
if TAG == "512" and not LLAMA:
    C.BATCH = 50  # two Gemma KV caches (reference + steered) of 100 x ~580 tokens exceed a 48 GB A6000
if TAG == "512":
    # Shared host: another user's job holds ~7 GB on some GPUs, so vLLM cannot reserve 85%. The judge is
    # a 7B model; 75% leaves ample KV cache and does not change its greedy labels' definition.
    import functools
    import llm_jb.refusal_cells.config as _cfg
    _cfg.JudgeConfig = functools.partial(_cfg.JudgeConfig, gpu_memory_utilization=0.75)

NL = ORIGINAL.n_layers
CORE = ["BC", "HC", "Alpaca", "HR", "AdvBench"]
SIGN = {**S.SIGN, **S.TRANSFER}
S.SIGN = C.SIGN = SIGN
S.EXPS = {
    "h": {"role": "steer_h", "out": "h", "u": "h", "layer": S.K_H,
          "spans": ["U*", "t_inst"] if LLAMA else ["U*"], "primary": "U*"},
    "r": {"role": "steer_r", "out": "r", "u": "r", "layer": S.K_R,
          "spans": ["U", "U*", "T", "A"], "primary": "T", "groups": CORE},
}
C.EXP, C.OUT, C.PROMPTS = EXPS.get("clamp"), BASE / "clamp", BASE / "prompts_phase2-4.parquet"
# Both models' shared files may hold transfer groups, which are not clamp groups.
C.LLAMA = False


def input_paths():
    return {"directions": POOL / "directions_b_srclabel.safetensors",
            "direction_names": POOL / "directions_b_srclabel.json",
            "pool": POOL / "pool_b.parquet", "discordant_pool": POOL / "pool_b_disc.parquet",
            "acts": POOL / "acts_b.npy", "discordant_acts": POOL / "acts_b_disc.npy",
            "prompts": ORIGINAL.base / "prompts_phase2-4.parquet"}


def prepare():
    """Freeze inputs and scale both new axes without re-estimation or resampling."""
    BASE.mkdir(parents=True, exist_ok=True)
    paths = input_paths()
    # Preparation is immutable: generation/score invocations never change inputs.
    if (BASE / "prepared.json").exists():
        verify()
        print("Existing preparation verified", flush=True)
        return
    names = json.loads(paths["direction_names"].read_text())["names"]
    raw = load_file(paths["directions"])["U"].float()
    mapping = {"h": "h_FE", "r": "r_FE", "r_H": "r_H_ext", "r_B": "r_B_ext"}
    U = torch.stack([raw[names.index(n), :NL] for n in mapping.values()])
    assert torch.isfinite(U).all()
    assert torch.allclose(U[:, 1:].norm(dim=-1), torch.ones_like(U[:, 1:, 0]), atol=1e-4)
    pools = [pd.read_parquet(paths[n]) for n in ("pool", "discordant_pool")]
    pool = pd.concat(pools, ignore_index=True)
    est = pool[(pool.split == "train") & pool.role.isin(["est_both", "est_one"])]
    p = pd.read_parquet(paths["prompts"])
    assert p.prompt_id.is_unique and p.prompt.is_unique
    assert not set(p.prompt_id) & set(est.prompt_id), "estimation/evaluation ID overlap"
    assert not set(p.prompt) & set(est.prompt), "estimation/evaluation text overlap"
    assert set(CORE) <= set(p.group) <= set(SIGN)
    assert all((p.group == g).sum() == 100 for g in CORE)
    # Only inspect metadata for selected WJB IDs; do not load test prompt text.
    cells = pd.read_parquet(ORIGINAL.data / "cells_table.parquet", columns=["prompt_id", "split"])
    selected = cells[cells.prompt_id.isin(p.prompt_id)]
    assert set(selected.split) <= {"val"}, "WJB held-out split accessed"
    tr = pool[(pool.split == "train") & pool.source.isin(["wildjailbreak", "coconot", "or_bench"])]
    groups = [g.index.to_numpy() for _, g in tr.groupby(["source", "harm_label", "refusal"]) if len(g) >= 20]
    # Sequential reads avoid many tiny disk faults across the large activation
    # files. The host has enough RAM for both models' pools (checked before run).
    print(f"{ORIGINAL.key}: input/leakage checks passed; reading activation pools", flush=True)
    acts = [np.load(paths[n]) for n in ("acts", "discordant_acts")]
    print(f"{ORIGINAL.key}: activation pools loaded", flush=True)
    boundary = len(pools[0])
    sig = torch.zeros((len(mapping), NL))
    # Only the injection-layer sigmas are required. A cell's variance is computed
    # over the union of original and discordant rows, never the mean of two variances.
    for ui, k, pos in [(0, S.K_H, 0), (1, S.K_R, 1)]:
        u = U[ui, k].numpy()
        variances = []
        for ids in groups:
            pieces = []
            for a, mask, offset in [(acts[0], ids < boundary, 0), (acts[1], ids >= boundary, boundary)]:
                idx = ids[mask] - offset
                if len(idx):
                    x = np.asarray(a[idx, k, pos], dtype=np.float32)
                    pieces.append(x @ u)
            variances.append(np.concatenate(pieces).var())
        sig[ui, k] = float(np.sqrt(np.mean(variances)))
        assert torch.isfinite(sig[ui, k]) and sig[ui, k] > 0
    save_file({"U": U.contiguous(), "sigma": sig}, BASE / "directions.safetensors")
    S.dump(BASE / "directions.json", {"names": list(mapping), "mapping": mapping,
                                    "mode": "source label only", "source": str(paths["directions"])})
    shutil.copyfile(paths["prompts"], C.PROMPTS)
    # The existing prep engine reads the immutable shared sample and our unified file.
    S.phase_prep("h")
    S.phase_prep("r")
    C.OUT.mkdir(exist_ok=True)
    hashes = {n: S.sha(path) for n, path in paths.items()}
    code = {n: S.sha(ROOT / "scripts" / n) for n in
            ["plan013_srclabel.py", "plan009_steer.py", "plan009_clamp.py", "plan009_sweep.py", "plan_model.py"]}
    meta = {"model": ORIGINAL.key, "mapping": mapping, "inputs": {n: str(v) for n, v in paths.items()},
            "input_sha256": hashes, "code_sha256": code, "groups": p.group.value_counts().to_dict(),
            "leakage_checks": {"id_disjoint": True, "text_disjoint": True, "wjb_val_only": True},
            "sigma_cells": len(groups), "sigma_h": float(sig[0, S.K_H]), "sigma_r": float(sig[1, S.K_R]),
            "k_h": S.K_H, "k_r": S.K_R, "read_r": S.READ_R, "alpha_clamp": C.ALPHA,
            "max_new_tokens": NEW_TOK, "clamp_batch": C.BATCH, "tag": TAG,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "output_sha256": {n: S.sha(BASE / n) for n in
                              ["directions.safetensors", "directions.json", "prompts_phase2-4.parquet"]}}
    S.dump(BASE / "prepared.json", meta)
    for exp in EXPS.values():
        S.dump(exp / "input_provenance.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("inputs", "input_sha256", "code_sha256")}), flush=True)


def verify():
    meta = json.loads((BASE / "prepared.json").read_text())
    for n, digest in meta["output_sha256"].items():
        assert S.sha(BASE / n) == digest, n
    for n, digest in meta["code_sha256"].items():
        assert S.sha(ROOT / "scripts" / n) == digest, f"code changed after prep: {n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["h", "r", "clamp"])
    ap.add_argument("--phase", required=True, choices=["prep", "gen", "judge", "score"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase == "prep":
        prepare()
        return
    verify()
    if a.phase == "gen":
        assert torch.cuda.is_available(), "CUDA unavailable; run on the GPU host outside sandbox"
        C.phase_gen(a.rank, a.world, a.smoke) if a.exp == "clamp" else S.phase_gen(a.exp, a.rank, a.world, a.smoke)
    elif a.phase == "judge":
        C.phase_judge(a.rank, a.smoke) if a.exp == "clamp" else S.phase_judge(a.exp, a.rank, a.smoke)
    else:
        C.phase_score(a.world, a.smoke) if a.exp == "clamp" else S.phase_score(a.exp, a.world, a.smoke)


if __name__ == "__main__":
    main()
