# E-0215 Gemma judge rerun: same judge, gpu_memory_utilization 0.55 (GPUs shared with another user). Then score.
# Used for Gemma only on 2026-12-17 (11:46): the original judge phase failed at vLLM start (other user on all GPUs).
# Usage: CUDA_VISIBLE_DEVICES=6 LLMJB_MODEL=gemma2_9b_it PYTHONPATH=src:scripts python scripts/e0215_judge_lowmem.py judge
import dataclasses, functools, runpy, sys
import llm_jb.refusal_cells.config as C
C.JudgeConfig = functools.partial(C.JudgeConfig, gpu_memory_utilization=0.55)
sys.argv = ["e0215_tail_reverse.py", "--phase", sys.argv[1]]
runpy.run_path("scripts/e0215_tail_reverse.py", run_name="__main__")
