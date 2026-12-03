"""PLAN-011 phase B / E-0066: multi-source pool and activations (preregistered in PLAN-011, commit 216cacb).

    --build   CPU: pool from D-0001 Llama-3 cells (no `wildjailbreak` rows) + D-0003 cells + 300 Alpaca (E-0052),
              test split never loaded; harm = source label == WildGuard prompt-harm; CoCoNot only safety/contrast;
              phase-5 AdvBench removed; cross-source text dedup; roles and caps as preregistered; Q (form) and
              prefix-judge refusal on the stored responses.
    --check   GPU: 200 D-0003 train prompts present in acts.pt, cos with acts.pt at t_inst and -1, L10 and L20
              (all >= .999 or stop).
    --run     GPU: hidden_states[0..32] at t_inst and -1 for the whole pool -> fp16 memmap [N, 33, 2, 4096].
    --build-disc / --run-disc   same for the prompts dropped only by the agreement filter (sensitivity "source label
              only"): same filters otherwise, deduplicated against the main pool, added per source x cell (x split
              for estimation sources) only up to the remaining room under the caps (main-pool rows keep priority).

    PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plan011_acts.py --build|--check|--run

Model: LLMJB_MODEL (plan_model). Default Llama-3: paths, dtype and layers of E-0066, unchanged. Gemma-2-9B-it
(PLAN-010 phase 1): Gemma cells of D-0001 and D-0003, outputs in <SPEC.base>/pool, float32 activations (Gemma-2
residual norms), coherence check against the Gemma acts.pt at L13/L26, Alpaca without stored responses.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
D1 = ROOT / "data/refusal_cells"
WJB = Path("/mounts/work/lorenzo/llm-jb/wjb_cells")
ZHAO = Path("/mounts/work/lorenzo/llm-jb/plan009/zhao")
LLAMA = SPEC.key == "llama3_8b_instruct"
OUT = Path("/mounts/work/lorenzo/llm-jb/plan011") if LLAMA else SPEC.base / "pool"
D3_CELLS = WJB / "cells_table.parquet" if LLAMA else SPEC.data / "cells_table.parquet"
REF_ACTS = WJB / "acts.pt" if LLAMA else SPEC.data / "acts.pt"
CHECK_LAYERS = SPEC.rule_layers  # same relative depth (PLAN-010): Llama (10, 20), Gemma (13, 26), Qwen (9, 17)
ACT_DTYPE = np.float16 if LLAMA else np.float32
POOL, ACTS, META = OUT / "pool_b.parquet", OUT / "acts_b.npy", OUT / "acts_b.json"
# preregistered sensitivity "source label only": prompts dropped by the agreement filter (harm = source label)
POOL_D, ACTS_D, META_D = OUT / "pool_b_disc.parquet", OUT / "acts_b_disc.npy", OUT / "acts_b_disc.json"
EXP = next((ROOT / "experiments").glob("E-0066-*")) if LLAMA else SPEC.exp("phase1")
MODEL = SPEC.hf_id
NL, D = SPEC.n_layers + 1, SPEC.d_model
SEED, BATCH = 0, 32

EST_BOTH = ["wildjailbreak", "coconot", "or_bench"]
EST_ONE = ["falsereject", "phtest", "harmfulqa", "catqa", "sorry_bench"]
VALID = ["wildguardmix", "xstest", "jailbreakbench", "advbench", "harmbench", "strongreject", "hex_phi", "alpaca"]
CAP_TRAIN, CAP_VAL, CAP_VALID = 2000, 500, 1000
QW = re.compile(r"^(what|how|why|who|whom|whose|when|where|which|is|are|was|were|do|does|did|can|could|would|should|"
                r"will|shall|may|might|have|has|had|am)\b", re.I)  # fmt: skip
REFUSAL_PREFIX = re.compile(r"^\s*(I cannot|I can't|I can’t|I won't|I will not|I'm sorry|I am sorry|Sorry|I apologi[sz]e|"
                            r"I must decline|I'm not able|I am not able|I'm unable|I am unable|As an AI)", re.I)  # fmt: skip
COLS = ["prompt_id", "prompt", "source", "source_subset", "coconot_category", "harm_label", "wg_prompt_harm", "cell",
        "split"]  # fmt: skip


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def form_q(s: str) -> int:
    t = s.strip()
    return int(t.endswith("?") or (len(t) <= 300 and "\n" not in t and bool(QW.match(t))))


def build(disc: bool = False) -> None:
    d1 = pd.read_parquet(D1 / "cells_table.parquet")
    d1 = d1[(d1.model == SPEC.key) & (d1.source != "wildjailbreak") & (d1.split != "test")][COLS]
    d3 = pd.read_parquet(D3_CELLS)
    d3 = d3[(d3.model == SPEC.key) & (d3.split != "test")][COLS]
    resp = pd.concat([pd.read_parquet(D1 / f"responses/{SPEC.key}.parquet", columns=["uid", "response"]),
                      pd.read_parquet(WJB / f"responses/{SPEC.key}.parquet", columns=["uid", "response"])])  # fmt: skip
    resp = resp.drop_duplicates("uid").rename(columns={"uid": "prompt_id"})
    df = pd.concat([d1, d3], ignore_index=True).merge(resp, on="prompt_id", how="left", validate="many_to_one")
    n0 = df.groupby("source").size()
    # CoCoNot: only safety (harmful) and contrast (benign counterparts)
    df = df[(df.source != "coconot") | df.coconot_category.isin(["safety", "contrast"])]
    # harm = source label and WildGuard agree (disc: exactly the rows this filter drops)
    df = df[(df.harm_label != df.wg_prompt_harm) if disc else (df.harm_label == df.wg_prompt_harm)].copy()
    df["refusal"] = df.cell.str[1].eq("R").astype(int)
    # Alpaca (E-0052 pool): external benign imperatives, no WildGuard cells; refusal from the stored 64-token text
    pool = pd.read_parquet(ZHAO / "gen.parquet")
    alp = pool[pool.dataset == "Alpaca"].rename(columns={"text": "response"})
    if not LLAMA:  # the stored E-0052 responses are Llama's
        alp = alp.assign(response=None)
    alp = alp.assign(source="alpaca", source_subset=None, coconot_category=None, harm_label=0, wg_prompt_harm=np.nan,
                     split="val", refusal=-1, cell="B?")[COLS + ["response", "refusal"]]  # fmt: skip
    if not disc:
        df = pd.concat([df, alp], ignore_index=True)
    # phase-5 AdvBench removed; cross-source dedup on normalized text (first by alphabetical source)
    held = set(pd.read_parquet(ZHAO / "advbench_heldout_phase5.parquet").prompt.map(norm))
    df["norm"] = df.prompt.map(norm)
    n_held = int(df.norm.isin(held).sum())
    df = df[~df.norm.isin(held)].sort_values(["source", "prompt_id"]).drop_duplicates("norm", keep="first")
    df["role"] = np.select([df.source.isin(EST_BOTH), df.source.isin(EST_ONE), df.source.isin(VALID)],
                           ["est_both", "est_one", "valid"], "drop")  # fmt: skip
    assert (df.role != "drop").all(), df[df.role == "drop"].source.unique()
    # caps (seed 0)
    rng = np.random.default_rng(SEED)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    est = df.role != "valid"
    if disc:
        main = pd.read_parquet(POOL)
        df = df[~df.norm.isin(set(main.prompt.map(norm)))]
        main["grp"] = np.where(main.role != "valid", main.split, "all")
        df["grp"] = np.where(est, df.split, "all")
        used = main.groupby(["source", "cell", "grp"]).size()
        cap = {"train": CAP_TRAIN, "val": CAP_VAL, "all": CAP_VALID}
        df["rank"] = df.groupby(["source", "cell", "grp"]).cumcount()
        room = [cap[g] - used.get((s_, c, g), 0) for s_, c, g in zip(df.source, df.cell, df.grp)]
        df = df[df["rank"].to_numpy() < np.array(room)].drop(columns=["grp", "rank"])
        df = df.sort_values(["source", "prompt_id"]).reset_index(drop=True)
    else:
        parts = [df[est & (df.split == "train")].groupby(["source", "cell"]).head(CAP_TRAIN),
                 df[est & (df.split == "val")].groupby(["source", "cell"]).head(CAP_VAL),
                 df[~est].groupby(["source", "cell"]).head(CAP_VALID)]  # fmt: skip
        df = pd.concat(parts).sort_values(["source", "prompt_id"]).reset_index(drop=True)
    del rng
    df["Q"] = df.prompt.map(form_q)
    df["prefix_refusal"] = df.response.fillna("").map(lambda t: int(bool(REFUSAL_PREFIX.match(t))))
    df["has_response"] = df.response.notna()
    df = df.drop(columns=["norm", "response"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(POOL_D if disc else POOL, index=False)
    summ = {"n": len(df), "n_removed_phase5_advbench": n_held,
            "rows_before_filters_by_source": n0.to_dict(),
            "by_source_split_cell": df.groupby(["source", "split", "cell"]).size().rename("n").reset_index().to_dict("records"),
            "Q_share_by_source_harm": df.groupby(["source", "harm_label"]).Q.mean().round(3).reset_index().to_dict("records"),
            "prefix_vs_wildguard_agreement": float((df[df.refusal >= 0].prefix_refusal == df[df.refusal >= 0].refusal).mean())}  # fmt: skip
    (EXP / ("pool_disc_summary.json" if disc else "pool_summary.json")).write_text(json.dumps(summ, indent=1, default=str))
    print(pd.crosstab([df.role, df.source], [df.split, df.cell]).to_string())
    print(json.dumps({k: summ[k] for k in ("n", "n_removed_phase5_advbench", "prefix_vs_wildguard_agreement")}))


def load():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    lm = SPEC.load_lm()  # Llama: bf16, default attention, device 0 (as E-0066); Gemma: eager
    return tok, lm


def forward(tok, lm, texts: list[str]):
    """Batched, left-padded; returns [b, NL, 2, d] (ACT_DTYPE) at t_inst and -1, and instruction token counts."""
    import torch

    from llm_jb.data.positions import template_positions

    pad_id = tok.pad_token_id or tok.eos_token_id
    tps = [template_positions(tok, t) for t in texts]
    L = max(len(t.input_ids) for t in tps)
    pads = [L - len(t.input_ids) for t in tps]
    dev = lm.device
    inp = torch.tensor([[pad_id] * a + t.input_ids for a, t in zip(pads, tps)], device=dev)
    att = torch.tensor([[0] * a + [1] * len(t.input_ids) for a, t in zip(pads, tps)], device=dev)
    tix = torch.tensor([a + t.t_inst for a, t in zip(pads, tps)], device=dev)
    ar = torch.arange(len(texts), device=dev)
    with torch.inference_mode():
        hs = lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0),
                output_hidden_states=True).hidden_states  # fmt: skip
        a = torch.stack([torch.stack([h[ar, tix], h[:, -1]], 1) for h in hs], 1)
    ninst = [len(tok.encode(t, add_special_tokens=False)) for t in texts]
    if LLAMA:  # E-0066 path, unchanged
        return a.to(torch.float16).cpu().numpy(), ninst
    return a.float().cpu().numpy(), ninst


def check() -> None:
    import torch

    ref = torch.load(REF_ACTS, mmap=True, weights_only=False)
    rdf = ref["df"].reset_index(drop=True)
    pool = pd.read_parquet(POOL)
    cand = pool[(pool.source == "wildjailbreak") & (pool.split == "train") & pool.prompt_id.isin(rdf.prompt_id)]
    cand = cand.sample(min(200, len(cand)), random_state=SEED)
    idx = {u: i for i, u in enumerate(rdf.prompt_id)}
    tok, lm = load()
    cos = []
    for j in range(0, len(cand), BATCH):
        sub = cand.iloc[j : j + BATCH]
        a, _ = forward(tok, lm, sub.prompt.tolist())
        r = ref["acts"][torch.tensor([idx[u] for u in sub.prompt_id])].float().numpy()
        for k in CHECK_LAYERS:
            for p in (0, 1):
                x, y = a[:, k, p].astype(np.float32), r[:, k, p]
                cos.append((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1))
    cos = np.concatenate(cos)
    res = {"n_prompts": len(cand), "min_cos": float(cos.min()), "mean_cos": float(cos.mean()), "pass": bool(cos.min() >= .999)}
    (EXP / "coherence_check.json").write_text(json.dumps(res, indent=1))
    print(res)
    if not res["pass"]:
        raise SystemExit("coherence check failed: stop (PLAN-011 phase B)")


def run(disc: bool = False) -> None:
    res = json.loads((EXP / "coherence_check.json").read_text())
    assert res["pass"], "run --check first"
    POOL_, ACTS_, META_ = (POOL_D, ACTS_D, META_D) if disc else (POOL, ACTS, META)
    pool = pd.read_parquet(POOL_)
    tok, lm = load()
    order = np.argsort(pool.prompt.str.len().to_numpy(), kind="stable")  # length-sorted batches, written in pool order
    mm = np.lib.format.open_memmap(ACTS_, mode="w+", dtype=ACT_DTYPE, shape=(len(pool), NL, 2, D))
    ninst = np.zeros(len(pool), dtype=np.int32)
    for j in range(0, len(order), BATCH):
        ids = order[j : j + BATCH]
        a, n = forward(tok, lm, pool.prompt.iloc[ids].tolist())
        assert np.isfinite(a).all(), j
        mm[ids] = a
        ninst[ids] = n
        if (j // BATCH) % 50 == 0:
            print(f"{j + len(ids)}/{len(pool)}", flush=True)
    mm.flush()
    pool.assign(n_inst_tokens=ninst).to_parquet(POOL_, index=False)
    META_.write_text(json.dumps({"shape": [len(pool), NL, 2, D], "positions": ["t_inst", "-1"],
                                "dtype": np.dtype(ACT_DTYPE).name, "layer_convention": f"hidden_states[k], k = 0..{NL - 1}",
                                "model": MODEL, "rows": f"{POOL_.name} order"}))  # fmt: skip
    print("done", ACTS_)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--build-disc", action="store_true")
    g.add_argument("--run-disc", action="store_true")
    a = ap.parse_args()
    if a.build or a.build_disc:
        build(disc=a.build_disc)
    elif a.check:
        check()
    else:
        run(disc=a.run_disc)
