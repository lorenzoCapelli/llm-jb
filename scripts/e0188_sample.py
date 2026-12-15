"""E-0188 confirmation sample (CPU, LLMJB_MODEL): 100 prompts per cell, one per family, from plan027/<model>/index/
eligible.parquet (E-0171 reserve EST rows minus E-0177 families of all three models and any ID/text hit in earlier
prompt tables; built by plan027_component.py --phase index), minus every family of the E-0178 Qwen confirmation sample.
Seed 188, round robin over sources, template check (as plan027_component.phase_sample)."""
from __future__ import annotations

import hashlib
import json

import pandas as pd
from transformers import AutoTokenizer

from llm_jb.data.positions import template_positions
from plan_model import SPEC

W = "/mounts/work/lorenzo/llm-jb/plan027/"
N, SEED = 100, 188
el = pd.read_parquet(W + f"{SPEC.key}/index/eligible.parquet")
used = pd.read_parquet(W + "qwen25_7b_instruct_nosys/conf/prompts.parquet")
dev = pd.read_parquet(f"/mounts/work/lorenzo/llm-jb/plan022/confirm/{SPEC.key}/prompts.parquet")
el = el[~el.family.isin(used.family) & ~el.prompt_id.isin(used.prompt_id) & ~el.prompt_id.isin(dev.prompt_id)]
tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
rows = []
for cell, d in el.groupby("cell"):
    d = d.sample(frac=1.0, random_state=SEED).drop_duplicates("family")
    d = d.assign(rank=d.groupby("source").cumcount()).sort_values(["rank", "source"], kind="stable")
    got = 0
    for x in d.itertuples():
        if got == N:
            break
        try:
            tp = template_positions(tok, x.prompt)
        except ValueError:
            continue
        assert tok.decode(tp.input_ids[tp.t_inst + 1 :]) == SPEC.template_tail
        rows.append({"prompt_id": x.prompt_id, "prompt": x.prompt, "source": x.source, "family": x.family, "cell": cell, "set": "EST",
                     "t_inst": tp.t_inst, "n_tokens": len(tp.input_ids)})  # fmt: skip
        got += 1
    assert got == N, (cell, got)
p = pd.DataFrame(rows)
assert p.prompt_id.is_unique and p.family.is_unique and not set(p.family) & set(used.family)
out = W + f"{SPEC.key}/e0188/conf_prompts.parquet"
import os

os.makedirs(os.path.dirname(out), exist_ok=True)
assert not os.path.exists(out), "sample is frozen"
p.to_parquet(out, index=False)
print(json.dumps({"sha256": hashlib.sha256(open(out, "rb").read()).hexdigest(), "n": p.groupby("cell").size().to_dict(),
                  "sources": pd.crosstab(p.cell, p.source).to_dict("index"), "max_tokens": int(p.n_tokens.max())}, default=int))  # fmt: skip
