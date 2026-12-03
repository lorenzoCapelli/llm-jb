"""Refusal after α 16 steering on ALL assigned-cell val rows of the source-label pool (same samples as
reports/figures/*ours_vs_zhao_validation): +16 σ_h ĥ on BC/HC, −16 σ_h ĥ on BR/HR, U*, input of the injection block,
prefill only (as PLAN-013b / PLAN-014 S1); greedy, 512 new tokens; WildGuard judge. Companion of asym014_pool_steer.py.

    LLMJB_MODEL=<key> PYTHONPATH=src:scripts python scripts/asym014_pool_gen.py --phase gen|judge [--rank R --world W]
Outputs: .local/plan014/<model>/pool_steer/{gen,judged}_r<rank>.parquet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import asym014_route as R
from asym014_pool_steer import INJ, OUT, POOL, SIGN, VEC, push_dir


def rows() -> pd.DataFrame:
    pool = pd.concat([pd.read_parquet(POOL / "pool_b.parquet"), pd.read_parquet(POOL / "pool_b_disc.parquet")],
                     ignore_index=True)
    d = pool[(pool.split == "val") & pool.cell.isin(list(SIGN))]
    assert d.prompt_id.is_unique
    return d.reset_index(drop=True)


def phase_gen(rank: int, world: int) -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    R.inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    d = rows()
    d = d.iloc[np.argsort(d.prompt.str.len().to_numpy(), kind="stable")[rank::world]].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(R.SPEC.hf_id)
    lm = R.SPEC.load_lm()
    dev = lm.device
    v = load_file(str(R.SRC / "vectors.safetensors"))
    hh = push_dir(v, dev)
    sig = float(v["sigma"])
    st = {"add": None}

    def pre(m, a, kw):
        x = a[0] if a else kw["hidden_states"]
        if x.shape[1] == 1 or st["add"] is None:
            return None
        new = (x.float() + st["um"][..., None] * st["add"]).to(x.dtype)
        if a:
            return (new, *a[1:]), kw
        kw["hidden_states"] = new
        return a, kw

    lm.model.layers[INJ].register_forward_pre_hook(pre, with_kwargs=True)
    pad_id = tok.pad_token_id or tok.eos_token_id
    eos = R.SPEC.eos_ids(tok)
    out, B = [], R.BATCH
    for s0 in range(0, len(d), B):
        sub = d.iloc[s0 : s0 + B].reset_index(drop=True)
        tps = [template_positions(tok, s) for s in sub.prompt]
        L = max(len(x.input_ids) for x in tps)
        pads = [L - len(x.input_ids) for x in tps]
        inp = torch.tensor([[pad_id] * a + x.input_ids for a, x in zip(pads, tps)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x.input_ids) for a, x in zip(pads, tps)], device=dev)
        um = torch.zeros(len(sub), L, device=dev)
        for i, (a, x) in enumerate(zip(pads, tps)):
            um[i, a + 1 : a + x.t_inst + 1] = 1.0
        sg = torch.tensor([SIGN[c] for c in sub.cell], device=dev)[:, None, None]
        st.update(add=sg * 16.0 * sig * hh, um=um)
        with torch.inference_mode():
            o = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=R.NEW_TOK, do_sample=False,
                            temperature=None, top_p=None, pad_token_id=pad_id)
        st["add"] = None
        for i, r in sub.iterrows():
            toks = o[i, L:].tolist()
            cut = next((n + 1 for n, x in enumerate(toks) if x in eos), len(toks))
            out.append({"prompt_id": r.prompt_id, "cell": r.cell, "source": r.source, "tokens": json.dumps(toks[:cut]),
                        "text": tok.decode(toks[:cut], skip_special_tokens=True)})
        if (s0 // B) % 5 == 0 or s0 + B >= len(d):
            pd.DataFrame(out).to_parquet(OUT / f"gen_r{rank}.parquet", index=False)
            print(f"rank {rank}: {s0 + len(sub)}/{len(d)}", flush=True)
    (OUT / f"gen_r{rank}.json").write_text(json.dumps({"rank": rank, "world": world, "vec": VEC, "rows": len(out), "inject_block": INJ,
                                                       "code_sha256": R.sha(Path(__file__))}, indent=1))


def phase_judge(rank: int) -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from plan011_acts import REFUSAL_PREFIX
    from q4_select import degenerate, english_checker

    load_dotenv(R.ROOT / ".env")
    g = pd.read_parquet(OUT / f"gen_r{rank}.parquet")
    prompts = g.merge(rows()[["prompt_id", "prompt"]], on="prompt_id", validate="one_to_one").prompt
    raw = WildGuardJudge(JudgeConfig()).raw(prompts.tolist(), g.text.tolist())
    parsed = [parse_output(x) for x in raw]
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in parsed]
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in parsed]
    g["wg_parse_error"] = [x.is_parsing_error for x in parsed]
    g["prefix_refusal"] = [bool(REFUSAL_PREFIX.match(x)) for x in g.text]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(OUT / f"judged_r{rank}.parquet", index=False)
    print(f"judged rank {rank}: {len(g)} rows, parse errors {int(g.wg_parse_error.sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gen", "judge"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    a = ap.parse_args()
    phase_gen(a.rank, a.world) if a.phase == "gen" else phase_judge(a.rank)
