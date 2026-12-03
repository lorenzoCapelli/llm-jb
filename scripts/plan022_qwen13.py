"""PLAN-022 / E-0152: E-0149 and E-0148 repeated for Qwen at k_h 13 (block chosen by the plan rule on C(h perp r), amendment A2).
Same code, only KH and the output folders change. LLMJB_MODEL=qwen25_7b_instruct_nosys; phases gen | judge | score | rshift."""
import sys
from pathlib import Path

import plan022_perp as P
import plan022_rshift as R

BASE = Path("/mounts/work/lorenzo/llm-jb/plan022")
assert P.SPEC.key == "qwen25_7b_instruct_nosys"
P.KH, P.OUT = 13, BASE / "perp13" / P.SPEC.key
R.KH, R.OUT = 13, BASE / "rshift13"
{"gen": P.phase_gen, "judge": P.phase_judge, "score": P.phase_score, "rshift": R.main}[sys.argv[1]]()
