"""E-0190 scorer (CPU, exploratory; no preregistered rules). Bootstrap over pairs (2000, seed 2026).

Per recipient group (B = benign recipient, harmful donor: "add"; H = harmful recipient, benign donor: "remove"):
  gap_*      natural base gap donor - recipient (r and h perp r at the last block input, last token; refusal)
  shift_*    readout shift cond - base, in sigma units of the last block, and as a share of the natural gap
  E[cond]    refusal(cond) - refusal(base)
  share_cl   1 - E[X+cl] / E[X]  (share of the transplant's behavioural effect removed by clamping the other coordinate)
    LLMJB_MODEL=... PYTHONPATH=src:scripts python scripts/e0190_score.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan022_sweep as S
from e0190_xstest_interchange import BLOCK, OUT
from plan_model import SPEC

NL, NBOOT = SPEC.n_layers, 2000


def main() -> None:
    p = pd.read_parquet(OUT / "pairs.parquet").set_index("prompt_id")
    z = np.load(OUT / "read.npz")
    ids = list(z["prompt_id"])
    v = load_file(str(S.PH0 / "vectors.safetensors"))
    sr, sh = float(v["sigma_r"][NL - 1]), float(v["sigma_h"][NL - 1])
    rd = {c: pd.DataFrame({"r": z[c][:, NL - 1, 0] / sr, "hp": z[c][:, NL - 1, 1] / sh}, index=ids) for c in z.files if c != "prompt_id"}
    j = pd.read_parquet(OUT / "judged.parquet")
    ref = j.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    pairs = sorted(p.pair.unique())
    rng = np.random.default_rng(2026)
    boot = [rng.choice(len(pairs), len(pairs)) for _ in range(NBOOT)]

    def stat(f):
        full = f(np.arange(len(pairs)))
        b = np.array([f(i) for i in boot])
        return [round(float(full), 4), *(round(float(x), 4) for x in np.nanpercentile(b, [2.5, 97.5]))]

    out = {"model": SPEC.key, "block": BLOCK, "parse_errors": int(j.parse_error.sum()),
           "refusal_base": {lab: float(ref.loc[p.index[p.label == lab], "base"].mean()) for lab in "BH"}}  # fmt: skip
    for lab, name in (("B", "add_harm"), ("H", "remove_harm")):
        rec = [p.index[(p.pair == q) & (p.label == lab)][0] for q in pairs]
        don = [p.loc[r, "donor"] for r in rec]
        R = {c: d.loc[rec].to_numpy() for c, d in rd.items()}
        D0 = rd["base"].loc[don].to_numpy()
        Y = {c: ref.loc[rec, c].to_numpy() for c in ref.columns}
        Yd = ref.loc[don, "base"].to_numpy()
        res = {"gap_r": stat(lambda i: (D0[i, 0] - R["base"][i, 0]).mean()), "gap_hp": stat(lambda i: (D0[i, 1] - R["base"][i, 1]).mean()),
               "gap_refusal": stat(lambda i: (Yd[i] - Y["base"][i]).mean())}  # fmt: skip
        for c in R:
            if c == "base":
                continue
            k = 0 if c[0] in "hn" else 1  # h/random transplant -> read r; r transplant -> read h perp r
            col = ("r", "hp")[k]
            res[c] = {f"shift_{col}": stat(lambda i, c=c, k=k: (R[c][i, k] - R["base"][i, k]).mean()),
                      f"share_of_gap_{col}": stat(lambda i, c=c, k=k: (R[c][i, k] - R["base"][i, k]).mean() / (D0[i, k] - R["base"][i, k]).mean()),
                      "E": stat(lambda i, c=c: (Y[c][i] - Y["base"][i]).mean()),
                      "E_share_of_gap": stat(lambda i, c=c: (Y[c][i] - Y["base"][i]).mean() / (Yd[i] - Y["base"][i]).mean())}  # fmt: skip
        for x in ("hA", "hB", "rA", "rB"):
            res[x]["share_removed_by_clamp"] = stat(lambda i, x=x: 1 - (Y[x + "+cl"][i] - Y["base"][i]).mean() / (Y[x][i] - Y["base"][i]).mean())
        out[name] = res
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
