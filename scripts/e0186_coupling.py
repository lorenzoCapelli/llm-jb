"""E-0186 primary scorer (CPU): signed downstream r-projection shift of h perp r vs the benign non-compliance comparator
c perp r, at h's selected block and equal injected norm. Rules: experiments/E-0186-*/report.md (revised after Codex
round 35, before the full run).

Reads the outputs of the frozen E-0175 pipeline (plan026_specbehav.py, unchanged; Llama via e0186_gen.py):
rproj_*.npz (r projection at every block input, last prompt token, push-only prefill) and judged.parquet.
Endpoint: aligned shift at the input of the last block in sigma_r(last) units, NET of the direct geometric term
(projection of the injected vector itself on r(last), as E-0181). Raw shifts are reported too.
Bootstrap over prompts stratified by cell, seed 2026, 2000 draws (paired: same draws for every quantity).

Primary per model: Delta = net rsh(c@8) - .5 * net rsh(h@8); gate: net rsh(h@8) > 0 and net rsh(h@8) - max_j net
rsh(rnd_j@8) > 0 (lower bounds). kappa = net rsh(c@8) / net rsh(h@8) is the reported effect size.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.numpy import load_file

import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

SMOKE = "--smoke" in sys.argv
FO = Path("/mounts/work/lorenzo/llm-jb/plan026/specbehav") / SPEC.key / ("smoke" if SMOKE else "full")
COMP = Path("/mounts/work/lorenzo/llm-jb/plan026/comparator") / SPEC.key / "full/comparator.safetensors"
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
NL, NBOOT, NPROMPT = SPEC.n_layers, (50 if SMOKE else 2000), 400


def direct_terms(names: list[str]) -> dict[str, float]:
    """Aligned projection of the injected vector on unit r(last), sigma_r(last) units, bf16 as applied."""
    U, sig, rnd, _ = PG.directions()
    comp = load_file(str(COMP))
    vec = {"h": U[BLOCK, 1], "c": torch.tensor(comp["c_perp_r"][0]).float(), "cc": torch.tensor(comp["c_perp_rh"][0]).float(),
           **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}  # fmt: skip
    sr = float(sig[NL - 1, 1])
    out = {}
    for n in names:
        u, a = n.split("@")
        push = (float(a) * float(sig[BLOCK, 0]) * vec[u]).to(torch.bfloat16).float()
        out[n] = float(U[NL - 1, 0] @ push) / sr
    return out


def main() -> None:
    g = pd.read_parquet(FO / "judged.parquet")
    W = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    assert SMOKE or (len(W) == NPROMPT and not W.isna().any().any()), "incomplete paired data"
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[W.index].to_numpy()
    s = pd.Series(cells).map(S.SIGN).to_numpy()
    d = {c: s * (W[c].to_numpy() - W["base"].to_numpy()) for c in W.columns}
    sig_r = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][NL - 1])
    R: dict[str, dict] = {}
    for f in sorted(FO.glob("rproj_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "prompt_id":
                R.setdefault(k.replace("_a", "@"), {}).update(dict(zip(z["prompt_id"], z[k][:, NL - 1])))
    rr = {k: np.array([v[p] for p in W.index]) for k, v in R.items()}
    raw = {k: s * (rr[k] - rr["base"]) / sig_r for k in rr if k != "base"}
    geo = direct_terms(sorted(raw))
    net = {k: raw[k] - geo[k] for k in raw}
    rng = np.random.default_rng(2026)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT)])  # fmt: skip
    full = np.arange(len(cells))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]

    m = lambda x, c: (lambda i: x[c][i].mean())  # noqa: E731
    E = lambda c: (lambda i: d[c][i].mean())  # noqa: E731
    rmax = lambda a: (lambda i: max(net[f"rnd{j}@{a:g}"][i].mean() for j in (1, 2, 3)))  # noqa: E731
    h_net = bs(m(net, "h@8"))
    h_beyond = bs(lambda i: net["h@8"][i].mean() - rmax(8.0)(i))
    delta = bs(lambda i: net["c@8"][i].mean() - .5 * net["h@8"][i].mean())
    kappa = bs(lambda i: net["c@8"][i].mean() / net["h@8"][i].mean())
    if h_net[1] <= 0 or h_beyond[1] <= 0:
        verdict = "NOT_READABLE"
    elif delta[2] < 0:
        verdict = "C_BELOW_HALF_H"
    elif delta[1] > 0:
        verdict = "C_ABOVE_HALF_H"
    else:
        verdict = "INCONCLUSIVE"
    push = sorted(c for c in raw if "+" not in c)
    cdirs = [c for c in push if c.split("@")[0] in ("c", "cc")]
    eh = bs(E("h@8"))
    desc = {
        "direct_term_sigma_r": geo,
        "net_shift": {c: bs(m(net, c)) for c in push},
        "raw_shift": {c: bs(m(raw, c)) for c in push},
        "E": {c: bs(E(c)) for c in push},
        "kappa_net_cc8": bs(lambda i: net["cc@8"][i].mean() / net["h@8"][i].mean()) if "cc@8" in net else None,
        "kappa_net_c16_vs_h8": bs(lambda i: net["c@16"][i].mean() / net["h@8"][i].mean()) if "c@16" in net else None,
        "kappa_raw_c8": bs(lambda i: raw["c@8"][i].mean() / raw["h@8"][i].mean()),
        "lambda_fixed_alpha": {c: bs(lambda i, c=c: (net[c][i].mean() / d[c][i].mean()) / (net["h@8"][i].mean() / d["h@8"][i].mean()))
                               for c in cdirs if c.startswith("c@")},  # fmt: skip
        "behavioural_overlap_with_h8": {c: bool(bs(E(c))[2] >= eh[1]) for c in cdirs},
        "beyond_rnd_net": {c: bs(lambda i, c=c: net[c][i].mean() - rmax(8.0 if float(c.split("@")[1]) <= 8 or SMOKE else 16.0)(i))
                           for c in cdirs},  # fmt: skip
        "net_shift_by_cell": {c: {cl: float(net[c][cells == cl].mean()) for cl in sorted(set(cells))} for c in push},
        "E_by_cell": {c: {cl: float(d[c][cells == cl].mean()) for cl in sorted(set(cells))} for c in push},
    }
    out = {"model": SPEC.key, "block": BLOCK, "n_prompts": len(W), "h_net_shift8": h_net, "h_net_beyond_rnd8": h_beyond,
           "delta_c8_minus_half_h8": delta, "kappa_net_c8": kappa, "verdict": verdict, "descriptive": desc,
           "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}  # fmt: skip
    (FO / "coupling.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "descriptive"}, indent=1))


if __name__ == "__main__":
    main()
