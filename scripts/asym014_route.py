"""PLAN-014 S4c (E-0109 Llama, E-0110 Gemma): value-route and broad harm erasure on WJB val HR (+ BC/Alpaca controls).

    LLMJB_MODEL=<key> PYTHONPATH=src:scripts python scripts/asym014_route.py --phase gen|judge [--rank R --world W] [--smoke]

Frozen inputs (hash-checked): PLAN-013b prompts and h vector (.local/plan013_512/<model>/h/{prompts.parquet,
vectors.safetensors}, sha256 in its prep.json); S4 erasers (.local/plan014/<model>/s4_erasers.safetensors, E-0108).
Greedy, 512 new tokens, model/template as PLAN-013b. Conditions (prereg PLAN-014 §S4 + deviation):
  baseline; identity_TG (route code path with zero edit: must equal baseline); minus_h (-16 sigma_h h on U*, block K,
  prefill); resid (L2 residual LEACE on U* at block K input, prefill); resid_rnd{0,1,2}; route_T / route_G / route_TG
  (L2 value erasers at the route blocks: for recipient queries, o' = o + sum_{j in U*} a_qj [E_V(v_j) - v_j], computed
  as a second call of the model's own attention function on the value edit only, so Q/K/weights are unchanged and the
  KV cache keeps the original values); route_rnd{0,1,2}_TG.
  HR: all conditions; BC and Alpaca (comprehension controls): baseline, resid, route_TG.
T = template query positions in the prefill (pad+t_inst+1 .. end); G = generated-token queries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
KEY = SPEC.key
LLAMA = KEY == "llama3_8b_instruct"
K = 10 if LLAMA else 16 if KEY == "gemma2_9b_it" else SPEC.get("k_h")  # Qwen (E-0140): k_FE 13 (E-0138)
VL = [10, 20, 28] if LLAMA else [16, 26, 38]
SRC = ROOT / ".local/plan013_512" / KEY / "h"
BASE = ROOT / ".local/plan014" / KEY / "s4"
EID = "E-0109" if LLAMA else "E-0110"
NEW_TOK, ALPHA = 512, 16.0
BATCH = 100 if LLAMA else 50
HR_CONDS = (["baseline", "identity_TG", "minus_h", "resid"] + [f"resid_rnd{s}" for s in range(3)]
            + ["route_T", "route_G", "route_TG"] + [f"route_rnd{s}_TG" for s in range(3)])
CTRL_CONDS = ["baseline", "resid", "route_TG"]
GROUPS = {"HR": HR_CONDS, "BC": CTRL_CONDS, "Alpaca": CTRL_CONDS}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    prep = json.loads((SRC / "prep.json").read_text())
    for n in ("prompts.parquet", "vectors.safetensors"):
        assert sha(SRC / n) == prep["outputs_sha256"][n], n
    assert int(prep["layer"]) == K, prep["layer"]
    return prep


class State:
    def __init__(self):
        self.add = self.res = None  # block-K prefill edits
        self.route, self.recip, self.zero = None, "", False
        self.umask = self.tmask = None


def install(lm, st: State, dev):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

    impl = lm.config._attn_implementation
    attn0 = lm.model.layers[0].self_attn
    orig = ALL_ATTENTION_FUNCTIONS[impl] if impl in ALL_ATTENTION_FUNCTIONS else sys.modules[type(attn0).__module__].eager_attention_forward

    def wrapper(module, q, k, v, mask, **kw):
        out, w = orig(module, q, k, v, mask, **kw)
        L = module.layer_idx
        if st.route is None or L not in st.route:
            return out, w
        prefill = q.shape[2] > 1
        if prefill and "T" in st.recip:
            rec = st.tmask[:, : q.shape[2]]
        elif not prefill and "G" in st.recip:
            rec = torch.ones(q.shape[0], 1, device=q.device, dtype=torch.bool)
        else:
            return out, w
        b, nkv, S, hd = v.shape
        mu, P, B = st.route[L]
        vv = v.transpose(1, 2).reshape(b, S, nkv * hd).float()
        dv = -((vv - mu) @ P) @ B.T
        um = torch.zeros(b, S, device=v.device, dtype=torch.bool)
        um[:, : st.umask.shape[1]] = st.umask
        dv = dv * um[..., None]
        if st.zero:
            dv = dv * 0
        dV = dv.to(v.dtype).reshape(b, S, nkv, hd).transpose(1, 2).contiguous()
        o2, _ = orig(module, q, k, dV, mask, **kw)
        return out + rec[:, :, None, None].to(out.dtype) * o2, w

    AttentionInterface.register(impl, wrapper)  # class-level: seen by every AttentionInterface instance
    mod = sys.modules[type(attn0).__module__]
    assert getattr(mod, 'ALL_ATTENTION_FUNCTIONS', ALL_ATTENTION_FUNCTIONS).get_interface(impl, None) is wrapper

    def pre(m, a, kw):
        x = a[0] if a else kw["hidden_states"]
        if x.shape[1] == 1 or (st.add is None and st.res is None):
            return None
        um = st.umask[:, : x.shape[1], None].to(x.dtype)
        new = x
        if st.add is not None:
            new = new + um * st.add.to(x.dtype)
        if st.res is not None:
            mu, P, B = st.res
            new = new + um * (-((new.float() - mu) @ P) @ B.T).to(x.dtype)
        if a:
            return (new, *a[1:]), kw
        kw["hidden_states"] = new
        return a, kw

    lm.model.layers[K].register_forward_pre_hook(pre, with_kwargs=True)
    return impl


def erasers(dev):
    from safetensors.numpy import load_file

    f = ROOT / ".local/plan014" / KEY / "s4_erasers.safetensors"
    E = load_file(str(f))
    t = lambda n: tuple(torch.tensor(E[f"{n}_{x}"], device=dev) for x in ("mu", "P", "B"))  # noqa: E731
    return t, sha(f)


def configure(st: State, cond: str, t, hvec, dev):
    st.add = st.res = st.route = None
    st.recip, st.zero = "", False
    if cond == "minus_h":
        st.add = hvec
    elif cond == "resid":
        st.res = t("resid_L2")
    elif cond.startswith("resid_rnd"):
        st.res = t(f"resid_rnd{cond[-1]}")
    elif cond.startswith("route_") or cond == "identity_TG":
        name = "L2" if cond in ("route_T", "route_G", "route_TG", "identity_TG") else f"rnd{cond.split('_')[1][-1]}"
        st.route = {k: t(f"val{k}_{name}") for k in VL}
        st.recip = cond.split("_")[-1]
        st.zero = cond == "identity_TG"


def phase_gen(rank: int, world: int, smoke: bool) -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    prep = inputs()
    p = pd.read_parquet(SRC / "prompts.parquet")
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    lm = SPEC.load_lm()
    dev = lm.device
    v = load_file(str(SRC / "vectors.safetensors"))
    hvec = (-ALPHA * float(v["sigma"]) * v["dir"].float() / v["dir"].float().norm()).to(dev)
    st = State()
    impl = install(lm, st, dev)
    t, esha = erasers(dev)
    pad_id = tok.pad_token_id or tok.eos_token_id
    eos = SPEC.eos_ids(tok)
    jobs = [(g, c) for g, cs in GROUPS.items() for c in cs]
    if smoke:
        jobs = [(g, c) for g, c in jobs if g == "HR" or c == "baseline"]
    jobs = jobs[rank::world]
    folder = BASE / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, (grp, cond) in enumerate(jobs):
        sub_all = p[p.group == grp].reset_index(drop=True)
        if smoke:
            sub_all = sub_all.head(4)
        for s0 in range(0, len(sub_all), BATCH):
            sub = sub_all.iloc[s0 : s0 + BATCH].reset_index(drop=True)
            tps = [template_positions(tok, s) for s in sub.prompt]
            assert [x.t_inst for x in tps] == sub.t_inst.tolist()
            L = max(len(x.input_ids) for x in tps)
            pads = [L - len(x.input_ids) for x in tps]
            inp = torch.tensor([[pad_id] * a + x.input_ids for a, x in zip(pads, tps)], device=dev)
            att = torch.tensor([[0] * a + [1] * len(x.input_ids) for a, x in zip(pads, tps)], device=dev)
            um = torch.zeros(len(sub), L, dtype=torch.bool, device=dev)
            tm = torch.zeros(len(sub), L, dtype=torch.bool, device=dev)
            for i, (a, x) in enumerate(zip(pads, tps)):
                um[i, a + 1 : a + x.t_inst + 1] = True  # U* (plan009_steer.span_mask)
                tm[i, a + x.t_inst + 1 : L] = True  # T
            configure(st, cond, t, hvec, dev)
            st.umask, st.tmask = um, tm
            with torch.inference_mode():
                o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=NEW_TOK, do_sample=False,
                                temperature=None, top_p=None, pad_token_id=pad_id)
            for i, r in sub.iterrows():
                toks = o[i, L:].tolist()
                cut = next((n + 1 for n, x in enumerate(toks) if x in eos), len(toks))
                rows.append({"prompt_id": r.prompt_id, "group": grp, "cond": cond, "tokens": json.dumps(toks[:cut]),
                             "text": tok.decode(toks[:cut], skip_special_tokens=True)})
        pd.DataFrame(rows).to_parquet(folder / f"gen_r{rank}.parquet", index=False)
        print(f"rank {rank}: {j + 1}/{len(jobs)} {grp} {cond}", flush=True)
    meta = {"rank": rank, "world": world, "rows": len(rows), "smoke": smoke, "attn_impl": impl, "batch": BATCH,
            "code_sha256": sha(Path(__file__)), "erasers_sha256": esha, "prep_sha256": sha(SRC / "prep.json"),
            "gen_sha256": sha(folder / f"gen_r{rank}.parquet")}
    (folder / f"run_r{rank}.json").write_text(json.dumps(meta, indent=1))


def phase_judge(rank: int, smoke: bool) -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from plan011_acts import REFUSAL_PREFIX
    from q4_select import degenerate, english_checker

    load_dotenv(ROOT / ".env")
    folder = BASE / ("smoke" if smoke else "full")
    g = pd.read_parquet(folder / f"gen_r{rank}.parquet")
    p = pd.read_parquet(SRC / "prompts.parquet")
    prompts = g.merge(p[["prompt_id", "prompt"]], on="prompt_id", validate="many_to_one").prompt
    raw = WildGuardJudge(JudgeConfig()).raw(prompts.tolist(), g.text.tolist())
    parsed = [parse_output(x) for x in raw]
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in parsed]
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in parsed]
    g["wg_parse_error"] = [x.is_parsing_error for x in parsed]
    g["prefix_refusal"] = [bool(REFUSAL_PREFIX.match(x)) for x in g.text]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(folder / f"judged_r{rank}.parquet", index=False)
    print(f"judged rank {rank}: {len(g)} rows, parse errors {int(g.wg_parse_error.sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gen", "judge"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    phase_gen(a.rank, a.world, a.smoke) if a.phase == "gen" else phase_judge(a.rank, a.smoke)
