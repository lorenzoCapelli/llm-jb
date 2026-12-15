"""E-0181: E-0177 C3 net of the direct geometric component (reviewer 2, weakness 1). CPU only, saved outputs, no new inference.

The pushed vector v = s * A_H * scale * u (added at the input of block l on every prompt token, bf16) stays in the residual
stream, so at the input of block k > l the r readout contains v . r(k) whether or not the model reacts to it. Its aligned
value (times s) is A_H * scale * <u, r(k)>, the same for every prompt. Net shift = measured aligned shift - that term,
for h perp r and for each equal-norm random direction. C3_net = net h shift - max net random shift, last block, same
bootstrap draws as plan025_wp6.phase_score (rng 2027, C2 draws consumed first), so the raw C3 must reproduce E-0177
exactly (checked). The Holm adjustment is recomputed with the E-0177 p of C2, C4, C5 unchanged.

    LLMJB_MODEL=<model> PYTHONPATH=src:scripts python scripts/e0181_c3_net.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.numpy import load_file

import plan022_propgrid as PG
import plan022_sweep as S
import plan025_wp6 as W
from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "E-0181-e-0177-c3-net-of-the-direct-geometric-component-reviewer-che"
E177 = ROOT / "experiments" / "E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv"


def main() -> None:
    fo, NL, l = W.folder(False), SPEC.n_layers, W.BLOCK
    rng = np.random.default_rng(2027)
    nb = W.NBOOT
    # consume the C2 draws exactly as phase_score does, so idx below is identical
    c2 = pd.read_parquet(fo / "c2_proj.parquet")
    c2 = c2[c2.set == "EST"]
    for hc, bc in (("HC", "BC"), ("HR", "BR")):
        a, b = c2[c2.cell == hc].proj_hp.to_numpy(), c2[c2.cell == bc].proj_hp.to_numpy()
        for _ in range(nb):
            W.auc(rng.choice(a, len(a)), rng.choice(b, len(b)))
    g = pd.read_parquet(fo / "judged.parquet")
    names = [c[0] for c in W.conditions()]
    Wd = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)[names]
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[Wd.index].to_numpy()
    s = pd.Series(cells).map(W.SIGN).to_numpy()
    v = load_file(str(S.PH0 / "vectors.safetensors"))
    sig_r = float(v["sigma_r"][NL - 1])
    R = {}
    for f in sorted(fo.glob("rproj_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "prompt_id":
                R.setdefault(k.replace("_a", "@"), {}).update(dict(zip(z["prompt_id"], z[k])))
    rr = {k: np.stack([x[q] for q in Wd.index]) for k, x in R.items()}  # [N, NL] r projection at every block input
    # direct geometric term (aligned, sigma_r(k) units), in the dtype the push was applied in
    U, sig, rnd, _ = PG.directions()
    vec = {"h": U[l, 1], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    sigr = torch.tensor(v["sigma_r"]).float()
    geo, geo32, cos = {}, {}, {}
    for src, u in vec.items():
        push = (W.A_H * float(sig[l, 0]) * u)  # scale = sigma_h(l) for h and the randoms (plan025_wp6.phase_gen)
        pb = push.to(torch.bfloat16).float()  # models load in bf16 (plan_model.load_lm)
        geo[src] = ((U[:, 0] @ pb) / sigr).numpy()
        geo32[src] = ((U[:, 0] @ push) / sigr).numpy()
        cos[src] = (U[:, 0] @ u).numpy()
        geo[src][: l + 1] = geo32[src][: l + 1] = 0.0  # readout at block input; push enters at block l, read after it
    srcname = {"h": "h@8", **{f"rnd{j}": f"rnd{j}@8" for j in (1, 2, 3)}}
    sr_all = v["sigma_r"]
    raw = {src: s[:, None] * (rr[c] - rr["base"]) / sr_all[None, :] for src, c in srcname.items()}  # [N, NL]
    net = {src: raw[src] - geo[src][None, :] for src in raw}
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(nb)])  # fmt: skip
    full = np.arange(len(cells))

    def bs(f):
        x = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(x, [2.5, 97.5]))], x

    pv = lambda x: float((1 + np.sum(x <= 0.0)) / (1 + len(x)))  # noqa: E731
    c3 = lambda d, k: (lambda i: d["h"][i, k].mean() - max(d[f"rnd{j}"][i, k].mean() for j in (1, 2, 3)))  # noqa: E731
    raw_c3, vr = bs(c3(raw, NL - 1))
    net_c3, vn = bs(c3(net, NL - 1))
    m177 = json.loads((E177 / f"metrics_{SPEC.key}.json").read_text())
    ref = m177["C3"]["r_shift_h_minus_max_rnd"]
    assert np.allclose(raw_c3, ref, atol=1e-9), (raw_c3, ref)  # reproduces E-0177 exactly
    assert abs(sig_r - sr_all[NL - 1]) < 1e-12
    ps = {"C2": m177["C2"]["p"], "C3": pv(vn), "C4": m177["C4"]["p"], "C5": m177["C5"]["p"]}
    holm = W.holm(ps)
    per_block = {int(k): {"geo_h": float(geo["h"][k]), "raw_h": float(raw["h"][:, k].mean()), "net_h": float(net["h"][:, k].mean()),
                          "net_max_rnd": float(max(net[f"rnd{j}"][:, k].mean() for j in (1, 2, 3)))}
                 for k in range(l + 1, NL)}  # fmt: skip
    out = {"model": SPEC.key, "block": l, "alpha_h": W.A_H, "n_prompts": len(cells),
           "cos_u_r_last": {k: float(c[NL - 1]) for k, c in cos.items()},
           "cos_hp_r_k_range_after_l": [float(cos["h"][l + 1:].min()), float(cos["h"][l + 1:].max())],
           "geo_last_sigma_r": {k: float(x[NL - 1]) for k, x in geo.items()},
           "geo_last_sigma_r_fp32": {k: float(x[NL - 1]) for k, x in geo32.items()},
           "C3_raw_reproduced": raw_c3, "C3_net": net_c3, "C3_net_p": ps["C3"], "C3_net_p_holm": holm["C3"],
           "C3_net_verdict": "CONFIRMED" if holm["C3"] < W.ALPHA_FW else "NOT_CONFIRMED",
           "C3_net_minus_raw": net_c3[0] - raw_c3[0], "per_block_aligned_mean": per_block}  # fmt: skip
    EXP.mkdir(exist_ok=True)
    (EXP / f"metrics_{SPEC.key}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in out if k != "per_block_aligned_mean"}, indent=1))


if __name__ == "__main__":
    main()
