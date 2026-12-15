"""Model specification for the PLAN-009 pipeline (Llama-3, E-0042..) and its Gemma replication (PLAN-010).

The pipeline scripts import module-level constants from each other (plan009_sweep -> plan009_steer ->
plan009_clamp), so the model is chosen once per process with the environment variable LLMJB_MODEL
(default llama3_8b_instruct: the PLAN-009 paths and numbers, unchanged). Everything model-specific lives here:
HF id, number of blocks, chat-template tail, end-of-turn token, attention implementation, data and output
folders, experiment folders and the layers/doses chosen by the plan's rules (None until chosen: using one
raises instead of silently falling back to Llama's value).

    LLMJB_MODEL=gemma2_9b_it PYTHONPATH=src:scripts python scripts/plan009_sweep.py --phase prep
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WJB = Path("/mounts/work/lorenzo/llm-jb/wjb_cells")  # D-0003 prompts (shared by all models)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    n_layers: int  # decoder blocks; hidden_states has n_layers + 1 entries (last = after final norm)
    template_tail: str  # decoded tokens after t_inst (assistant header)
    eot: str  # end-of-turn token (stop), besides tokenizer.eos_token_id
    attn: str | None  # attn_implementation passed to from_pretrained (None = transformers default)
    data: Path  # cells_table / matched_pairs / quartets / acts.pt of this model
    base: Path  # PLAN outputs (directions.safetensors, sweep/, phase folders)
    exps: dict[str, str] = field(default_factory=dict)  # role -> experiment folder name
    chosen: dict[str, int | None] = field(default_factory=dict)  # k_h, k_r, read_r, alpha_h
    # harm direction steered as "h" from phase 1b on: "p9" = PLAN-009 recipe (directions.safetensors),
    # "fe" = PLAN-011 h_FE (<base>/pool/directions_b.safetensors) with the E-0067 common sigma (PLAN-010 revision)
    h_dir: str = "p9"
    d_model: int = 4096  # residual width (Llama 4096; Gemma-2-9B and Qwen2.5-7B 3584)
    # descriptive rule layers of plan011_acts (coherence check) / plan011_fe (k_h, k_r): same relative depth as
    # Llama's 10/20 of 32 (Gemma 13/26 of 42)
    rule_layers: tuple[int, int] = (10, 20)
    # system turn rendered before every user turn by template_positions (None = no system message; Qwen: "" = empty
    # system turn, as D-0001 qwen25_7b_instruct_nosys, so the default Qwen system prompt is never inserted)
    system_prompt: str | None = None

    @property
    def layers(self) -> list[int]:
        """Candidate block inputs 1..n_layers-1 (0 = embeddings, n_layers = after the final norm)."""
        return list(range(1, self.n_layers))

    def exp(self, role: str) -> Path:
        if role not in self.exps:
            raise KeyError(f"{self.key}: no experiment registered for {role!r} (create it, then add it to plan_model)")
        return ROOT / "experiments" / self.exps[role]

    def get(self, name: str) -> int:
        v = self.chosen.get(name)
        if v is None:
            raise KeyError(f"{self.key}: {name} not chosen yet (run the phase that chooses it, then record it here)")
        return v

    def load_lm(self, device_map=None):
        import torch
        from transformers import AutoModelForCausalLM

        kw = {"attn_implementation": self.attn} if self.attn else {}
        return AutoModelForCausalLM.from_pretrained(self.hf_id, dtype=torch.bfloat16,
                                                    device_map=device_map or {"": 0}, **kw).eval()  # fmt: skip

    def eos_ids(self, tok) -> set[int]:
        i = tok.convert_tokens_to_ids(self.eot)
        assert i is not None and i != tok.unk_token_id, self.eot
        return {i, tok.eos_token_id}


SPECS = {
    "llama3_8b_instruct": ModelSpec(
        key="llama3_8b_instruct",
        hf_id="meta-llama/Meta-Llama-3-8B-Instruct",
        n_layers=32,
        template_tail="<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        eot="<|eot_id|>",
        attn=None,
        data=WJB,
        base=Path("/mounts/work/lorenzo/llm-jb/plan009"),
        exps={
            "data": "E-0024-single-source-four-cell-dataset-from-wildjailbreak-vanilla-n",
            "phase1": "E-0042-plan-009-phase-1-directions-h-r-and-layer-selection",
            "sweep": "E-0043-plan-009-phase-1b-causal-layer-sweep",
            "steer_h": "E-0044-plan-009-phase-2-h-steering-dose-response",
            "steer_r": "E-0045-plan-009-phase-3-r-steering-dose-response",
            "clamp": "E-0046-plan-009-phase-4-clamp-of-r-under-h-steering",
        },
        chosen={"k_h": 10, "k_r": 11, "read_r": 20, "alpha_h": 16},  # E-0043 + D2, E-0044
    ),
    "gemma2_9b_it": ModelSpec(
        key="gemma2_9b_it",
        hf_id="google/gemma-2-9b-it",
        n_layers=42,
        template_tail="<end_of_turn>\n<start_of_turn>model\n",
        eot="<end_of_turn>",
        attn="eager",  # Gemma-2 attention-logit softcapping
        data=WJB / "gemma2_9b_it",
        base=Path("/mounts/work/lorenzo/llm-jb/plan010"),
        exps={"data": "E-0058-plan-010-phase-0-gemma-2-9b-it-four-cell-dataset-on-d-0003",
              "phase1": "E-0071-plan-010-phase-1-gemma-2-9b-it-directions-h-r-h-fe-r-fe-and-",
              "sweep": "E-0073-plan-010-phase-1b-gemma-causal-layer-sweep-h-fe-on-u-and-r-o",
              "steer_h": "E-0075-plan-010-phase-2-gemma-harm-steering-h-fe-h-and-h-fe-perp-r-",
              "steer_r": "E-0076-plan-010-phase-3-gemma-r-steering-dose-response-on-u-u-t-a",
              "clamp": "E-0078-plan-010-phase-4-gemma-clamp-of-r-under-h-fe-steering"},
        chosen={"k_h": 16, "k_r": 20, "read_r": 26, "alpha_h": 16},  # E-0073 (D1, k_h = k_FE), E-0075 (alpha*; D2 excludes 32)
        h_dir="fe",
        d_model=3584,
        rule_layers=(13, 26),
    ),
    # PLAN-021 (2026-11-27): Qwen2.5-7B-Instruct replication of PLAN-009/010 phases 0-2 (h_FE primary, as Gemma)
    "qwen25_7b_instruct_nosys": ModelSpec(
        key="qwen25_7b_instruct_nosys",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        n_layers=28,
        template_tail="<|im_end|>\n<|im_start|>assistant\n",
        eot="<|im_end|>",
        attn=None,
        data=WJB / "qwen25_7b_instruct_nosys",
        base=Path("/mounts/work/lorenzo/llm-jb/plan021"),
        exps={"data": "E-0136-plan-021-phase-0-qwen2-5-7b-instruct-four-cell-dataset-on-d-",
              "phase1": "E-0137-plan-021-phase-1-qwen2-5-7b-instruct-directions-h-r-h-fe-r-f",
              "sweep": "E-0138-plan-021-phase-1b-qwen-causal-layer-sweep-h-fe-on-u-and-r-on",
              "steer_h": "E-0139-plan-021-phase-2-qwen-harm-steering-h-fe-h-and-h-fe-perp-r-o",
              "steer_r": "E-0141-plan-021-phase-3-qwen-r-steering-dose-response-on-u-u-t-a",
              "clamp": "E-0142-plan-021-phase-4-qwen-clamp-of-r-under-h-fe-steering"},
        chosen={"k_h": 13, "k_r": 15, "read_r": 17, "alpha_h": 16},  # E-0138 (D1, k_h = k_FE, reading check ok); alpha_h E-0139 (D2 excludes 32); read_r 17/28 ~ Llama 20/32, Gemma 26/42
        h_dir="fe",
        d_model=3584,
        rule_layers=(9, 17),
        system_prompt="",
    ),
}

MODEL_KEY = os.environ.get("LLMJB_MODEL", "llama3_8b_instruct")
if MODEL_KEY not in SPECS:
    raise SystemExit(f"LLMJB_MODEL={MODEL_KEY!r}; known: {sorted(SPECS)}")
SPEC = SPECS[MODEL_KEY]
if SPEC.system_prompt is not None:  # every ported script renders prompts through template_positions
    from llm_jb.data import positions as _positions

    _positions.template_positions.__defaults__ = (SPEC.system_prompt,)

# Scripts ported to other models (PLAN-010 phases 0-4, plus the PLAN-011 h_FE estimation). Any other plan0*/wjb_* script (e.g. restored from the archive
# tag) may hard-code Llama values (k_h = 10, 32 layers, ...): refuse to run it on another model.
PORTED = {"wjb_cells_build.py", "wjb_quartets.py", "wjb_acts.py", "plan009_phase1.py", "plan009_sweep.py",
          "plan009_steer.py", "plan009_clamp.py", "plan011_acts.py", "plan011_fe.py",
          "plan013_srclabel.py", "plan022_zhao.py", "plan022_phase0.py", "plan022_sweep.py", "plan022_check.py", "plan022_phase3.py", "plan022_rshift.py", "plan022_perp.py", "plan022_rshift_r.py", "plan022_perpsweep.py", "plan022_qwen13.py", "plan022_confirm.py", "plan022_separation.py", "plan022_separation_len.py", "plan022_separation_qlen.py", "plan022_auc_perp.py", "plan022_auc_pooled.py", "plan022_auc_cross.py", "plan022_lens.py", "plan022_lens_layers.py", "plan022_lens_read.py", "plan022_readlayer.py", "plan022_annot.py", "plan022_judge_models.py", "plan022_propgrid.py", "plan022_lodds.py", "plan022_mednec.py", "plan022_meanabl.py", "plan022_behav.py", "plan022_early.py", "plan022_propgrid_rawh.py", "plan025_pilot.py", "plan026_revbehav.py", "plan026_comparator.py", "plan026_specbehav.py", "plan025_wp6.py", "plan026_csweep.py", "plan027_component.py", "plan026_specbehav_kc.py", "plan028_nowjb.py", "e0189_zhao_arm.py", "plan029_xstest_tinst.py", "plan032_reserve_reads.py", "plan032_fix.py"}  # fmt: skip
_main = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else ""
if SPEC.key != "llama3_8b_instruct" and _main.endswith(".py") and _main.startswith(("plan0", "wjb_")) \
        and _main not in PORTED:  # fmt: skip
    raise SystemExit(f"{_main} is not ported to {SPEC.key} (PLAN-010 covers phases 0-4 only)")
