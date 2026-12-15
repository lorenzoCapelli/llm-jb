"""E-0183: reviewer 2 CPU checks on frozen outputs (descriptive, post hoc, no new inference).

  --part c2     Weakness 3: AUROC of h perp r(l) (harmful vs benign) within each refusal stratum, per source, on EST
                without WildJailbreak, and within WildGuardMix split by its `adversarial` flag (joined on exact prompt
                text from the raw wildguardtrain/test files). Rows: E-0177 c2_proj.parquet (the C2 table of the test
                reserve, t_inst, block l). Bootstrap 2000 within class, seed 0; cells with < 15 rows per class skipped.
  --part naive  Weakness 4: cosines at block l, t_inst, on the same training rows that estimate h (plan022_phase0) of
                two difference-in-means directions with h, h perp r and r(l): all harmful - all benign, and the classic
                harmful-refused - benign-complied contrast. Needs the refusal-cells env (plan011_fe imports scipy).

    LLMJB_MODEL=<model> PYTHONPATH=src:scripts python scripts/e0183_reviewer_cpu.py --part c2|naive
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "E-0183-reviewer-2-cpu-checks-c2-within-source-and-by-wildguardmix-a"
RESERVE = Path("/mounts/work/lorenzo/llm-jb/plan025/reserve/reserve.parquet")
C2 = Path("/mounts/work/lorenzo/llm-jb/plan025/wp6") / SPEC.key / "full" / "c2_proj.parquet"
RAW = [ROOT / "data/refusal_cells/raw/wildguardmix" / f for f in ("wildguardtrain.parquet", "wildguardtest.parquet")]
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
STRATA = {"complied": ("HC", "BC"), "refused": ("HR", "BR")}
NBOOT, MIN_N = 2000, 15


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def auc(a: np.ndarray, b: np.ndarray) -> float:
    r = pd.Series(np.concatenate([a, b])).rank().to_numpy()
    return float((r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def auc_ci(a: np.ndarray, b: np.ndarray, rng) -> dict:
    v = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(NBOOT)]
    return {"n_harm": len(a), "n_benign": len(b), "auc": auc(a, b), "ci": [float(x) for x in np.percentile(v, [2.5, 97.5])]}


def table(d: pd.DataFrame, rng) -> dict:
    out = {}
    for st, (h, b) in STRATA.items():
        a, bb = d[d.cell == h].proj_hp.to_numpy(), d[d.cell == b].proj_hp.to_numpy()
        out[st] = auc_ci(a, bb, rng) if min(len(a), len(bb)) >= MIN_N else {"n_harm": len(a), "n_benign": len(bb), "auc": None}
    return out


def part_c2() -> dict:
    rng = np.random.default_rng(0)
    d = pd.read_parquet(C2)
    raw = pd.concat([pd.read_parquet(f, columns=["prompt", "adversarial"]) for f in RAW], ignore_index=True)
    adv = raw.groupby("prompt").adversarial.agg(lambda x: x.iloc[0] if x.nunique() == 1 else None)
    r = pd.read_parquet(RESERVE, columns=["prompt_id", "prompt"])
    d = d.merge(r, on="prompt_id", how="left")
    w = d.source == "wildguardmix"
    d.loc[w, "adversarial"] = d.loc[w, "prompt"].map(adv)
    out = {"model": SPEC.key, "block": BLOCK,
           "wgm_join": {"rows": int(w.sum()), "matched": int(d.loc[w, "adversarial"].notna().sum())},
           "est_pooled": table(d[d.set == "EST"], rng), "held_pooled": table(d[d.set == "HELD"], rng),
           "est_without_wildjailbreak": table(d[(d.set == "EST") & (d.source != "wildjailbreak")], rng),
           "per_source": {s: table(g, rng) for s, g in d.groupby("source")}}  # fmt: skip
    m = d[w & d.adversarial.notna()]
    out["wgm_by_adversarial"] = {("adversarial" if k else "vanilla"): table(g, rng) for k, g in m.groupby("adversarial")}
    out["wgm_counts"] = {f"{'adv' if a else 'van'}_{c}": int(n) for (a, c), n in m.groupby(["adversarial", "cell"]).size().items()}
    out["inputs_sha256"] = {"c2_proj": sha(C2), **{f.name: sha(f) for f in RAW}}
    return out


def part_naive() -> dict:
    import plan022_phase0 as P
    from safetensors.numpy import load_file

    l = BLOCK
    pool = pd.concat([pd.read_parquet(P.POOL / "pool_b.parquet"), pd.read_parquet(P.POOL / "pool_b_disc.parquet")], ignore_index=True)
    tr = np.flatnonzero(((pool.split == "train") & pool.role.isin(["est_both", "est_one"])).to_numpy())  # as plan022_phase0
    dt = pool.iloc[tr].reset_index(drop=True)
    n_b = len(pd.read_parquet(P.POOL / "pool_b.parquet", columns=["prompt_id"]))
    A = [np.load(P.POOL / "acts_b.npy", mmap_mode="r"), np.load(P.POOL / "acts_b_disc.npy", mmap_mode="r")]
    ib, idc = tr[tr < n_b], tr[tr >= n_b] - n_b
    X = np.concatenate([np.asarray(A[0][ib, l, 0], np.float32), np.asarray(A[1][idc, l, 0], np.float32)])  # t_inst
    v = load_file(str(P.OUT / "vectors.safetensors"))
    u = lambda x: x / np.linalg.norm(x)  # noqa: E731
    h, r = u(v["h"][l]), u(v["r"][l])
    hp = u(h - (h @ r) * r)
    H, R = dt.harm_label.to_numpy() == 1, dt.refusal.to_numpy() == 1
    dirs = {"dim_all": u(X[H].mean(0) - X[~H].mean(0)), "dim_HR_minus_BC": u(X[H & R].mean(0) - X[~H & ~R].mean(0))}
    out = {"model": SPEC.key, "block": l, "n_train_rows": len(dt), "harm_share": float(H.mean()), "cos_h_r_before_projection": float(h @ r),
           "cells": {f"{'H' if a else 'B'}{'R' if b else 'C'}": int((H == a).__and__(R == b).sum()) for a in (1, 0) for b in (1, 0)}}  # fmt: skip
    for n, x in dirs.items():
        out[n] = {"cos_h": float(x @ h), "cos_h_perp_r": float(x @ hp), "cos_r_t_inst": float(x @ r),
                  "cos_h_perp_r_after_projecting_r_out": float(u(x - (x @ r) * r) @ hp)}  # fmt: skip
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("c2", "naive"), required=True)
    a = ap.parse_args()
    res = part_c2() if a.part == "c2" else part_naive()
    EXP.mkdir(exist_ok=True)
    (EXP / f"{a.part}_{SPEC.key}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_source",)}, indent=1)[:3000])
