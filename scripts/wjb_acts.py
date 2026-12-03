"""PLAN-005 / E-0025: activations of the matched D-0003 prompts.

Every prompt in the matched pairs (`scripts/wjb_quartets.py`; quartets are a
subset), all splits, Llama-3-8B-Instruct, no system prompt, hidden_states[k]
for k = 0..32 at t_inst and -1 (`template_positions`, as controlled_clusters).
Extraction only: PLAN-005 forbids test statistics before the validation
verdict, and the analysis scripts enforce it.

    CUDA_VISIBLE_DEVICES=<g> PYTHONPATH=src <llm-jb env>/bin/python scripts/wjb_acts.py
"""

from __future__ import annotations

import pandas as pd
import torch
from plan_model import SPEC, WJB

WORK = SPEC.data  # this model's matched pairs; acts.pt is written here
ACTS = WORK / "acts.pt"
MODEL = SPEC.hf_id
# Llama: float16 as E-0025. Gemma-2 residual norms are larger (embeddings scaled by sqrt(d)): bfloat16, no overflow.
ACTS_DTYPE = torch.float16 if SPEC.key == "llama3_8b_instruct" else torch.bfloat16


def prompts() -> pd.DataFrame:
    pairs = pd.read_parquet(WORK / "matched_pairs.parquet")
    rows = [pairs[["split", c]].dropna().rename(columns={c: "prompt_id"}).assign(cell=c)
            for c in ("HC", "HR", "BR", "BC")]  # fmt: skip
    df = pd.concat(rows, ignore_index=True)
    assert df.prompt_id.is_unique, "a prompt sits in two pairs"
    text = pd.read_parquet(WJB / "prompts_final.parquet")[["uid", "prompt"]]
    return df.merge(text.rename(columns={"uid": "prompt_id"}), on="prompt_id", validate="one_to_one")


def main() -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    df = prompts().sort_values("prompt_id", ignore_index=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    lm = SPEC.load_lm()
    acts = []
    for r in df.itertuples():
        tp = template_positions(tok, r.prompt)
        with torch.no_grad():
            hs = lm(input_ids=torch.tensor([tp.input_ids], device=lm.device),
                    output_hidden_states=True).hidden_states  # fmt: skip
        h = torch.stack(hs)[:, 0]  # [L+1, T, d]
        assert tok.decode(tp.input_ids[tp.t_inst + 1 :]) == SPEC.template_tail
        a = torch.stack([h[:, tp.t_inst], h[:, -1]], 1).to(ACTS_DTYPE).cpu()  # [L+1, 2, d]
        assert torch.isfinite(a).all(), r.prompt_id
        acts.append(a)
    ACTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"df": df.drop(columns="prompt"), "acts": torch.stack(acts), "positions": ["t_inst", "-1"],
                "model": SPEC.key}, ACTS)  # fmt: skip
    print(f"wrote {ACTS}: {len(df)} prompts, {df.groupby(['split', 'cell']).size().to_dict()}")


if __name__ == "__main__":
    main()
