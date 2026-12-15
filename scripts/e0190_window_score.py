"""E-0190 window scorer (CPU, exploratory). Per k0 and recipient group: r shift at the last token (share of the natural gap),
h perp r at t_inst at block KEND (check the patch landed), refusal effect E, share of E removed by the r clamp. Bootstrap
over pairs (2000, seed 2026). Llama only.
    LLMJB_MODEL=llama3_8b_instruct PYTHONPATH=src:scripts python scripts/e0190_window_score.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from safetensors.numpy import load_file

import plan022_sweep as S
from e0190_window import K0S, KEND, OUT, OUT0
from plan_model import SPEC

NL, NBOOT = SPEC.n_layers, 2000


def main() -> None:
    p = pd.read_parquet(OUT0 / "pairs.parquet").set_index("prompt_id")
    zs = [np.load(f) for f in sorted(OUT.glob("read*.npz"))]
    ids = [x for z in zs for x in z["prompt_id"]]
    conds = [c for c in zs[0].files if c != "prompt_id"]
    v = load_file(str(S.PH0 / "vectors.safetensors"))
    sr, sh = float(v["sigma_r"][NL - 1]), float(v["sigma_h"][KEND])
    R = {c: pd.DataFrame({"r_last": np.concatenate([z[c][:, NL - 1, 0] for z in zs]) / sr,
                          "h_tinst": np.concatenate([z[c][:, KEND, 3] for z in zs]) / sh}, index=ids) for c in conds}  # fmt: skip
    j = pd.read_parquet(OUT / "judged.parquet")
    Y = j.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    pairs = sorted(p.pair.unique())
    rng = np.random.default_rng(2026)
    boot = [rng.choice(len(pairs), len(pairs)) for _ in range(NBOOT)]

    def stat(f):
        b = np.array([f(i) for i in boot])
        return [round(float(f(np.arange(len(pairs)))), 3), *(round(float(x), 3) for x in np.nanpercentile(b, [2.5, 97.5]))]

    out = {"parse_errors": int(j.parse_error.sum()), "refusal_base": {g: float(Y.loc[p.index[p.label == g], "base"].mean()) for g in "BH"}}
    for lab, name in (("B", "add_harm"), ("H", "remove_harm")):
        rec = [p.index[(p.pair == q) & (p.label == lab)][0] for q in pairs]
        don = [p.loc[r, "donor"] for r in rec]
        a = {c: R[c].loc[rec].to_numpy() for c in conds}
        d0 = R["base"].loc[don].to_numpy()
        y = {c: Y.loc[rec, c].to_numpy() for c in conds}
        yd = Y.loc[don, "base"].to_numpy()
        res = {"gap_r_last": stat(lambda i: (d0[i, 0] - a["base"][i, 0]).mean()), "gap_h_tinst": stat(lambda i: (d0[i, 1] - a["base"][i, 1]).mean()),
               "gap_refusal": stat(lambda i: (yd[i] - y["base"][i]).mean())}  # fmt: skip
        for c in conds[1:]:
            res[c] = {"r_shift_share_of_gap": stat(lambda i, c=c: (a[c][i, 0] - a["base"][i, 0]).mean() / (d0[i, 0] - a["base"][i, 0]).mean()),
                      "h_tinst_share_of_gap": stat(lambda i, c=c: (a[c][i, 1] - a["base"][i, 1]).mean() / (d0[i, 1] - a["base"][i, 1]).mean()),
                      "E": stat(lambda i, c=c: (y[c][i] - y["base"][i]).mean())}  # fmt: skip
        for k0 in K0S:
            for m in "AB":
                x = f"h{m}{k0}"
                res[x]["share_removed_by_clamp"] = stat(lambda i, x=x: 1 - (y[x + "+cl"][i] - y["base"][i]).mean() / (y[x][i] - y["base"][i]).mean())
        out[name] = res
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print("refusal base", out["refusal_base"], "parse errors", out["parse_errors"])
    for name in ("add_harm", "remove_harm"):
        r = out[name]
        print(f"== {name}: gap refusal {r['gap_refusal']}, gap r_last {r['gap_r_last']} sigma")
        for c in conds[1:]:
            x = r[c]
            print(f"{c:9} r_last share {x['r_shift_share_of_gap']}  h@tinst share {x['h_tinst_share_of_gap']}  E {x['E']}  "
                  f"clamp removes {x.get('share_removed_by_clamp', '')}")  # fmt: skip


if __name__ == "__main__":
    main()
