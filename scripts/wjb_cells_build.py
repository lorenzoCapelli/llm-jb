"""PLAN-010 phase 0 / E-0058 (and E-0024 for Llama): the D-0003 cells table of one model.

Same call as E-0024 (`llm_jb.data.cells.build` on the WJB pipeline folder, D-0004 split file, which must already
exist: the split is never re-drawn). Output: <SPEC.data>/cells_table.parquet; for Llama that is the existing
E-0024 table, so the script refuses to overwrite it.

    LLMJB_MODEL=gemma2_9b_it PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/wjb_cells_build.py
"""

from __future__ import annotations

import json

from plan_model import ROOT, SPEC, WJB

SPLITS = ROOT / "data" / "cells_wjb" / "splits.parquet"


def main() -> None:
    from llm_jb.data import cells as C

    out = SPEC.data / "cells_table.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it explicitly to rebuild")
    assert SPLITS.exists(), "D-0004 split file missing: refusing to draw a new split"
    df = C.build(rc_dir=WJB, models=(SPEC.key,), out=out, splits_path=SPLITS)
    counts = df.groupby(["split", "cell"]).size().unstack(fill_value=0)
    print(counts)
    exp = SPEC.exp("data")
    (exp / "cells_counts.json").write_text(json.dumps(counts.to_dict(), indent=1))


if __name__ == "__main__":
    main()
