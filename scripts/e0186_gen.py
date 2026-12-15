"""E-0186 gen wrapper: runs the frozen E-0175 generation (plan026_specbehav.phase_gen, unchanged) for models whose
validated refusal log-odds endpoint is two-token (Llama, E-0165). The frozen code asserts a first-token endpoint and uses
it only for the secondary first-token log-odds lo1; here the keys are replaced by placeholders and lo1 is set to NaN in
the saved generations. Generation, hooks, r readout and everything used by E-0186 rules are untouched.
usage: e0186_gen.py [--cell X] [--smoke]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import plan025_pilot as P
import plan026_specbehav as SB

smoke, cell = "--smoke" in sys.argv, (sys.argv[sys.argv.index("--cell") + 1] if "--cell" in sys.argv else None)
ref, cmp_ = P.keys()
two_token = not all(b < 0 for _, b in ref + cmp_)
if two_token:
    P.keys = lambda: ([(0, -1)], [(1, -1)])  # placeholders; lo1 discarded below
SB.phase_gen(smoke, cell)
if two_token:
    for f in SB.folder(smoke).glob(f"gen_{cell or ''}*.parquet"):
        g = pd.read_parquet(f)
        if g.lo1.notna().any():
            g["lo1"] = np.nan
            g.to_parquet(f, index=False)
    print("lo1 set to NaN (two-token endpoint)", flush=True)
