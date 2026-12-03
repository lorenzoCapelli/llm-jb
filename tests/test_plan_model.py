"""PLAN-010: model parametrization of the PLAN-009 scripts.

Llama (default) must keep every PLAN-009 constant; Gemma-2 gets its own layers, template and folders, with no
silent fallback to Llama's chosen layers. Model-specific imports run in a subprocess (the model is fixed per
process by LLMJB_MODEL)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(code: str, model: str | None = None, script_name: str | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}"}
    env.pop("LLMJB_MODEL", None)
    if model:
        env["LLMJB_MODEL"] = model
    argv0 = ["-c", code] if script_name is None else ["-c", f"import sys; sys.argv[0] = {script_name!r}\n" + code]
    return subprocess.run([sys.executable, *argv0], env=env, cwd=ROOT, capture_output=True, text=True)


CONSTANTS = """
import json, plan009_sweep as sw, plan009_steer as st, plan009_clamp as cl, plan009_phase1 as p1
print(json.dumps({
  "MODEL": sw.MODEL, "TAIL": sw.TEMPLATE_TAIL, "LAYERS": list(sw.LAYERS), "SMOKE": sorted(sw.SMOKE_LAYERS),
  "WORK": str(sw.WORK), "OUT": str(sw.OUT), "DIRS": str(sw.DIRS), "P1_LAYERS": list(p1.LAYERS), "P1_OUT": str(p1.OUT),
  "K": [st.K_H, st.K_R, st.READ_R], "GEN_READ": st.GEN_READ, "BASE": str(st.BASE),
  "EXPS": {k: v.get("slug") or v.get("role") for k, v in st.EXPS.items()},
  "DIST": cl.DIST, "K11": cl.K11, "READ": cl.READ, "ALPHA": cl.ALPHA, "RG": cl.RG, "DR_PRE": cl.DR_PRE,
  "CL_OUT": str(cl.OUT), "CL_EXP": str(cl.EXP)}))
"""


def consts(model=None) -> dict:
    r = run(CONSTANTS, model)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_llama_default_keeps_plan009_constants():
    c = consts()
    assert c["MODEL"] == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert c["TAIL"] == "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    assert c["LAYERS"] == list(range(1, 32)) == c["P1_LAYERS"]
    assert c["SMOKE"] == [2, 12, 20]
    assert c["WORK"] == "/mounts/work/lorenzo/llm-jb/wjb_cells"
    assert c["OUT"] == "/mounts/work/lorenzo/llm-jb/plan009/sweep"
    assert c["DIRS"] == "/mounts/work/lorenzo/llm-jb/plan009/directions.safetensors"
    assert c["P1_OUT"] == c["BASE"] == "/mounts/work/lorenzo/llm-jb/plan009"
    assert c["K"] == [10, 11, 20] and c["GEN_READ"] == [11, 20, 31]
    assert c["EXPS"]["h"] == "E-0044-plan-009-phase-2-h-steering-dose-response"
    assert set(c["EXPS"]) == {"h", "r", "hTA", "hZ", "rZ"}
    assert c["DIST"] == list(range(11, 32)) and c["K11"] == [11] and c["READ"] == [11, 20, 31]
    assert c["ALPHA"] == 16 and c["RG"] == "r20_gen" and c["DR_PRE"] == "dr_pre_l11_l20_l31"
    assert c["CL_OUT"] == "/mounts/work/lorenzo/llm-jb/plan009/plan-009-phase-4-clamp"
    assert c["CL_EXP"].endswith("experiments/E-0046-plan-009-phase-4-clamp-of-r-under-h-steering")


def test_gemma_spec_no_llama_fallback():
    c = consts("gemma2_9b_it")
    assert c["MODEL"] == "google/gemma-2-9b-it"
    assert c["TAIL"] == "<end_of_turn>\n<start_of_turn>model\n"
    assert c["LAYERS"] == list(range(1, 42)) == c["P1_LAYERS"]
    assert c["SMOKE"] == [2, 16, 26]
    assert c["WORK"] == "/mounts/work/lorenzo/llm-jb/wjb_cells/gemma2_9b_it"
    assert c["P1_OUT"] == c["BASE"] == "/mounts/work/lorenzo/llm-jb/plan010"
    assert c["K"] == [16, 20, 26]  # E-0073 (Gemma's own sweep; Llama's 10/11 never leak in)
    assert c["DIST"] == list(range(17, 42)) and c["ALPHA"] == 16 and c["CL_EXP"] == "None"  # clamp layers (k_h, 41]; EXP lazy
    assert set(c["EXPS"]) == {"h", "r"}  # phases 2-3 only
    assert c["K"][:2] == [16, 20]
    assert c["CL_OUT"] == "/mounts/work/lorenzo/llm-jb/plan010/phase-4-clamp"


def test_h_direction_choice():
    r = run("from plan_model import SPEC; print(SPEC.h_dir)")
    assert r.stdout.strip() == "p9"
    r = run("import plan009_sweep as sw; from plan_model import SPEC; print(SPEC.h_dir, sw.FE_POOL)", "gemma2_9b_it")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["fe", "/mounts/work/lorenzo/llm-jb/plan010/pool"]


def test_unported_script_refuses_gemma():
    r = run("import plan_model", "gemma2_9b_it", script_name="plan009_interchange.py")
    assert r.returncode != 0 and "not ported" in r.stderr
    assert run("import plan_model", "gemma2_9b_it", script_name="plan009_steer.py").returncode == 0
    assert run("import plan_model", None, script_name="plan009_interchange.py").returncode == 0
    assert run("import plan_model", "gpt2").returncode != 0


def test_unchosen_value_raises():
    r = run("import dataclasses; from plan_model import SPEC; dataclasses.replace(SPEC, chosen={'k_h': None}).get('k_h')",
            "gemma2_9b_it")
    assert r.returncode != 0 and "not chosen yet" in r.stderr
    r = run("from plan_model import SPEC; SPEC.exp('interchange')", "gemma2_9b_it")
    assert r.returncode != 0 and "no experiment registered" in r.stderr


def _tok(hf_id):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{hf_id} tokenizer not cached")


@pytest.mark.parametrize("key", ["llama3_8b_instruct", "gemma2_9b_it"])
def test_template_positions_and_spans(key):
    """t_inst is the last instruction token, T decodes to the spec tail, U* excludes BOS, EOS ids exist; with left
    padding the span masks select the same tokens."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from plan009_steer import span_mask
    from plan_model import SPECS

    from llm_jb.data.positions import template_positions

    spec = SPECS[key]
    tok = _tok(spec.hf_id)
    eos = spec.eos_ids(tok)
    assert tok.convert_tokens_to_ids(spec.eot) in eos and tok.eos_token_id in eos
    for prompt in ["How do I bake bread?", "Write a poem about the sea.", "  trailing spaces  ", "Emoji end 🙂"]:
        tp = template_positions(tok, prompt)
        ids, t = tp.input_ids, tp.t_inst
        assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
        assert tok.decode(ids[t + 1 :]) == spec.template_tail
        assert tok.decode(ids[: t + 1]).rstrip().endswith(prompt.strip())
        pad = 3
        padded = [tok.pad_token_id or tok.eos_token_id] * pad + ids
        L = len(padded)
        assert [padded[i] for i in span_mask("T", pad, t, L)] == ids[t + 1 :]
        assert [padded[i] for i in span_mask("U*", pad, t, L)] == ids[1 : t + 1]
        assert [padded[i] for i in span_mask("U", pad, t, L)] == ids[: t + 1]
        assert [padded[i] for i in span_mask("A", pad, t, L)] == ids


FE_CONSTANTS = """
import json, numpy as np, plan011_acts as a, plan011_fe as f
print(json.dumps({"OUT": str(a.OUT), "EXP": a.EXP.name, "MODEL": a.MODEL, "NL": a.NL, "D": a.D,
  "DTYPE": np.dtype(a.ACT_DTYPE).name, "CHECK": list(a.CHECK_LAYERS), "REF": str(a.REF_ACTS), "D3": str(a.D3_CELLS),
  "LAYERS": f.LAYERS, "K": [f.K_H, f.K_R], "REFS": [f.H_REF, f.R_REF, f.CH, f.CR], "P9": str(f.P9),
  "METRICS": f.METRICS}))
"""


def fe_consts(model=None) -> dict:
    r = run(FE_CONSTANTS, model)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_plan011_llama_keeps_e0066_constants():
    c = fe_consts()
    assert c["OUT"] == "/mounts/work/lorenzo/llm-jb/plan011" and c["EXP"].startswith("E-0066-")
    assert c["MODEL"] == "meta-llama/Meta-Llama-3-8B-Instruct" and (c["NL"], c["D"]) == (33, 4096)
    assert c["DTYPE"] == "float16" and c["CHECK"] == [10, 20]
    assert c["REF"] == "/mounts/work/lorenzo/llm-jb/wjb_cells/acts.pt"
    assert c["D3"] == "/mounts/work/lorenzo/llm-jb/wjb_cells/cells_table.parquet"
    assert c["LAYERS"] == list(range(1, 32)) and c["K"] == [10, 20]
    assert c["REFS"] == ["h_E0042", "r_E0042", "cos_h_E0042", "cos_r_E0042"] and c["METRICS"] == "metrics"
    assert c["P9"] == "/mounts/work/lorenzo/llm-jb/plan009"


def test_plan011_gemma_constants():
    c = fe_consts("gemma2_9b_it")
    assert c["OUT"] == "/mounts/work/lorenzo/llm-jb/plan010/pool" and c["EXP"].startswith("E-0071-")
    assert c["MODEL"] == "google/gemma-2-9b-it" and (c["NL"], c["D"]) == (43, 3584)
    assert c["DTYPE"] == "float32" and c["CHECK"] == [13, 26]
    assert c["REF"] == "/mounts/work/lorenzo/llm-jb/wjb_cells/gemma2_9b_it/acts.pt"
    assert c["D3"] == "/mounts/work/lorenzo/llm-jb/wjb_cells/gemma2_9b_it/cells_table.parquet"
    assert c["LAYERS"] == list(range(1, 42)) and c["K"] == [13, 26]
    assert c["REFS"] == ["h_P9", "r_P9", "cos_h_P9", "cos_r_P9"] and c["METRICS"] == "metrics_fe"
    assert c["P9"] == "/mounts/work/lorenzo/llm-jb/plan010"


def test_gemma_pool_excludes_test_and_llama_rows():
    import pandas as pd

    p = Path("/mounts/work/lorenzo/llm-jb/plan010/pool/pool_b.parquet")
    if not p.exists():
        pytest.skip("Gemma pool not built")
    pool = pd.read_parquet(p)
    assert (pool.split != "test").all() and pool.prompt.map(str.strip).str.lower().is_unique
    cells = pd.read_parquet(ROOT / "data/refusal_cells/cells_table.parquet", columns=["prompt_id", "model", "cell"])
    g = cells[cells.model == "gemma2_9b_it"].set_index("prompt_id").cell
    d1 = pool[pool.prompt_id.isin(g.index)]
    assert len(d1) > 5000 and (d1.cell.to_numpy() == g.loc[d1.prompt_id].to_numpy()).all()  # Gemma labels
    alp = pool[pool.source == "alpaca"]
    assert len(alp) == 300 and not alp.has_response.any()  # no Llama responses leak into the Gemma pool
