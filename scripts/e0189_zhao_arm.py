"""E-0189: Zhao-recipe harm direction (h_Z, AdvBench vs Alpaca at t_inst; E-0143) in the frozen E-0177 pipeline.

Arm zhao: vectors.safetensors with h := h_Z (unit, E-0143 directions_zhao22 index 0), r, sigma_h, sigma_r copied from E-0144.
The pipeline takes h perp r per block itself (plan022_propgrid.directions), so the push is h_Z perp r at equal injected
norm alpha * sigma_h(l) (E-0144 sigma_h). Randoms are independent of h (same vectors as E-0177); D vectors are orthogonal
to r and h_Z perp r. Generation, judging, C2 and the E-0177 scorer are the frozen plan025_wp6 functions with OUT and
plan022_sweep.PH0 redirected (pattern of plan028_nowjb.py, E-0184).
Arm orig = the E-0177 outputs (plan025/wp6/<model>/full), not regenerated. Sample = the E-0177 test sample (copied, hash asserted).

    LLMJB_MODEL=<model> python e0189_zhao_arm.py --phase vec|sample|c2|gen|judge|score|z1 [--cell X] [--smoke]
Rules: experiments/E-0189-*/report.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import plan022_sweep as S
import plan025_wp6 as W
from plan_model import SPEC

BASE = Path("/mounts/work/lorenzo/llm-jb/plan029/zhao")
PH0_ORIG = S.PH0
ZDIR = Path("/mounts/work/lorenzo/llm-jb/plan022/zhao") / SPEC.key / "directions_zhao22.safetensors"
ORIG_OUT = W.OUT  # plan025/wp6/<model>
ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / "experiments").glob("E-0189-*"))
KAPPA_THR = 0.5
AGREE_MIN = 0.97


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def ph0() -> Path:
    return BASE / "phase0" / SPEC.key


def redirect() -> None:
    W.OUT = BASE / "zhao" / SPEC.key
    S.PH0 = ph0()


def orig_folder(smoke: bool) -> Path:
    return ORIG_OUT / ("smoke" if smoke else "full")


# ------------------------------------------------------------ vectors (CPU)
def phase_vec() -> None:
    from safetensors.numpy import load_file, save_file

    v0 = load_file(str(PH0_ORIG / "vectors.safetensors"))
    zf = load_file(str(ZDIR))["U"]  # [2, NL + 1, d]; index k = input of block k (same acts_b arrays as E-0144)
    assert zf.shape[1] == v0["h"].shape[0] + 1
    z = zf[0, : v0["h"].shape[0]].astype(v0["h"].dtype)  # as E-0185 (U[0, :NL])
    nz = np.linalg.norm(z, axis=1)
    H = v0["h"].copy()
    ok = nz > 0
    H[ok] = z[ok] / nz[ok, None]  # blocks with no Zhao vector (index 0) keep the orig h; never used (push at l >= 11)
    l = W.BLOCK
    assert ok[l:].all()
    out = ph0()
    out.mkdir(parents=True, exist_ok=True)
    save_file({"h": H, "r": v0["r"], "sigma_h": v0["sigma_h"], "sigma_r": v0["sigma_r"]}, str(out / "vectors.safetensors"))
    u = lambda x: x / np.linalg.norm(x)  # noqa: E731
    r, h = u(v0["r"][l]), u(v0["h"][l])
    hz = u(H[l])
    hp, hzp = u(h - (h @ r) * r), u(hz - (hz @ r) * r)
    info = {"model": SPEC.key, "block": l, "vectors_sha256": sha(out / "vectors.safetensors"), "zhao_sha256": sha(ZDIR),
            "orig_vectors_sha256": sha(PH0_ORIG / "vectors.safetensors"), "blocks_without_zhao": np.flatnonzero(~ok).tolist(),
            "cos_hZperp_hperp": float(hzp @ hp), "cos_hZ_r": float(hz @ r), "cos_hZ_h": float(hz @ h),
            "code_sha256": sha(Path(__file__))}  # fmt: skip
    (out / "phase0.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


# ------------------------------------------------------------ sample (CPU): the E-0177 prompts, copied
def phase_sample(smoke: bool) -> None:
    src, fo = orig_folder(smoke), W.folder(smoke)
    for f in ("prompts.parquet", "c2_rows.parquet", "sample.json"):
        if (src / f).exists():
            shutil.copy(src / f, fo / f)
    if not smoke:
        ref = json.loads((src / "sample.json").read_text())["prompts_sha256"]
        assert sha(fo / "prompts.parquet") == ref == sha(src / "prompts.parquet"), "E-0177 sample changed"
    p = pd.read_parquet(fo / "prompts.parquet")
    print(fo, len(p), sha(fo / "prompts.parquet"), p.groupby("cell").size().to_dict())


# ------------------------------------------------------------ Z1 (CPU): equal-norm coupling ratio, paired across arms
def readouts(fo: Path, ids: pd.Index) -> dict:
    R = {}
    for f in sorted(fo.glob("rproj_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "prompt_id":
                R.setdefault(k.replace("_a", "@"), {}).update(dict(zip(z["prompt_id"], z[k])))
    return {k: np.stack([x[q] for q in ids]) for k, x in R.items()}


def geo_terms(NL: int, l: int) -> dict:
    """Direct geometric term of each injected vector on r(k), aligned, sigma_r(k) units, bf16 as applied (E-0181)."""
    import torch
    from safetensors.numpy import load_file

    import plan022_propgrid as PG

    U, sig, rnd, _ = PG.directions()
    sigr = torch.tensor(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"]).float()
    out = {}
    for src, u in {"h": U[l, 1], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}.items():
        pb = (W.A_H * float(sig[l, 0]) * u).to(torch.bfloat16).float()
        g = ((U[:, 0] @ pb) / sigr).numpy()
        g[: l + 1] = 0.0
        out[src] = g
    return out


def phase_z1(smoke: bool) -> None:
    from safetensors.numpy import load_file

    NL, l = SPEC.n_layers, W.BLOCK
    nb = 200 if smoke else W.NBOOT
    fz, fo = W.folder(smoke), orig_folder(smoke)
    gz, go = pd.read_parquet(fz / "judged.parquet"), pd.read_parquet(fo / "judged.parquet")
    names = [c[0] for c in W.conditions()]
    piv = lambda g: g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)[names]  # noqa: E731
    Wz, Wo = piv(gz), piv(go)
    ids = Wo.index
    assert set(ids) == set(Wz.index) and len(ids) == (400 if not smoke else len(ids)), "incomplete paired data"
    Wz = Wz.loc[ids]
    assert not Wz.isna().any().any() and not Wo.isna().any().any()
    cells = go.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[ids].to_numpy()
    s = pd.Series(cells).map(W.SIGN).to_numpy()
    sr = load_file(str(PH0_ORIG / "vectors.safetensors"))["sigma_r"]
    # net aligned r shift at every block, per arm (geo terms with the arm's own U)
    net = {}
    for arm, f in (("orig", fo), ("zhao", fz)):
        S.PH0 = PH0_ORIG if arm == "orig" else ph0()
        geo = geo_terms(NL, l)
        rr = readouts(f, ids)
        for src, c in {"h": "h@8", **{f"rnd{j}": f"rnd{j}@8" for j in (1, 2, 3)}}.items():
            net[(arm, src)] = s[:, None] * (rr[c] - rr["base"]) / sr[None, :] - geo[src][None, :]
        net[(arm, "geo_h_last")] = float(geo["h"][NL - 1])
    redirect()
    # randoms are the same vectors in both arms: their readouts must agree up to numerical noise
    rnd_diff = max(float(np.abs(net[("orig", f"rnd{j}")][:, NL - 1] - net[("zhao", f"rnd{j}")][:, NL - 1]).mean()) for j in (1, 2, 3))
    hz, ho = net[("zhao", "h")][:, NL - 1], net[("orig", "h")][:, NL - 1]
    mr = lambda i: max(net[("orig", f"rnd{j}")][i, NL - 1].mean() for j in (1, 2, 3))  # noqa: E731
    rng = np.random.default_rng(2189)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(nb)])  # fmt: skip
    full = np.arange(len(ids))

    def bs(f):
        x = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(x, [2.5, 97.5]))]

    gate = bs(lambda i: ho[i].mean() - mr(i))
    delta = bs(lambda i: hz[i].mean() - KAPPA_THR * ho[i].mean())
    kappa = bs(lambda i: hz[i].mean() / ho[i].mean())
    if gate[1] <= 0 or bs(lambda i: ho[i].mean())[1] <= 0:
        verdict = "NOT_READABLE"
    elif delta[2] < 0:
        verdict = "Z_BELOW_HALF_H"
    elif delta[1] > 0:
        verdict = "Z_ABOVE_HALF_H"
    else:
        verdict = "INCONCLUSIVE"
    # descriptive
    E = lambda Wd, c: lambda i: (s[i] * (Wd[c].to_numpy()[i] - Wd["base"].to_numpy()[i])).mean()  # noqa: E731
    ind, rem = np.flatnonzero(s > 0), np.flatnonzero(s < 0)
    desc = {
        "net_h_orig_last": bs(lambda i: ho[i].mean()), "net_hZ_last": bs(lambda i: hz[i].mean()),
        "net_hZ_minus_max_rnd": bs(lambda i: hz[i].mean() - mr(i)),
        "geo_last": {"orig": net[("orig", "geo_h_last")], "zhao": net[("zhao", "geo_h_last")]},
        "E_h8": {"orig": bs(E(Wo, "h@8")), "zhao": bs(E(Wz, "h@8"))},
        "E_h8_by_sign": {arm: {"induction_BC_HC": float(E(Wd, "h@8")(ind)), "removal_BR_HR": float(E(Wd, "h@8")(rem))}
                          for arm, Wd in (("orig", Wo), ("zhao", Wz))},
        "E_h8_by_cell": {arm: {c: float(E(Wd, "h@8")(np.flatnonzero(cells == c))) for c in sorted(set(cells))}
                         for arm, Wd in (("orig", Wo), ("zhao", Wz))},
        "net_last_by_cell": {arm: {c: float(x[cells == c].mean()) for c in sorted(set(cells))} for arm, x in (("orig", ho), ("zhao", hz))},
        "per_block_net_mean": {int(k): {"orig": float(net[("orig", "h")][:, k].mean()), "zhao": float(net[("zhao", "h")][:, k].mean())}
                               for k in range(l + 1, NL)},
        "base_refusal_agreement": float((Wz["base"] == Wo["base"]).mean()),
        "rnd_readout_mean_abs_diff_last": rnd_diff,
        "degeneration_zhao_h8": float(gz[gz.cond == "h@8"].degenerate.mean()),
        "parse_errors_zhao": int(gz.parse_error.sum()),
    }  # fmt: skip
    out = {"model": SPEC.key, "block": l, "n_prompts": len(ids), "Z1": {"verdict": verdict, "gate_h_minus_max_rnd": gate,
           "delta": delta, "kappa": kappa, "threshold": KAPPA_THR},
           "base_agreement_ok": desc["base_refusal_agreement"] >= AGREE_MIN, "descriptive": desc,
           "code_sha256": sha(Path(__file__)), "smoke": smoke}  # fmt: skip
    (fz / "z1.json").write_text(json.dumps(out, indent=1))
    if not smoke:
        shutil.copy(fz / "z1.json", EXP / f"z1_{SPEC.key}.json")
    print(json.dumps({k: out[k] for k in ("model", "Z1", "base_agreement_ok")}, indent=1))
    print(json.dumps({k: desc[k] for k in ("E_h8", "E_h8_by_sign", "base_refusal_agreement", "rnd_readout_mean_abs_diff_last")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("vec", "sample", "c2", "gen", "judge", "score", "z1"), required=True)
    ap.add_argument("--cell", choices=tuple(W.SIGN))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase == "vec":
        phase_vec()
    else:
        redirect()
        {"sample": lambda: phase_sample(a.smoke), "c2": lambda: W.phase_c2(a.smoke), "gen": lambda: W.phase_gen(a.smoke, a.cell),
         "judge": lambda: W.phase_judge(a.smoke), "score": lambda: W.phase_score(a.smoke), "z1": lambda: phase_z1(a.smoke)}[a.phase]()  # fmt: skip
        if a.phase == "score":
            dst = EXP if not a.smoke else W.folder(True)
            shutil.copy(W.folder(a.smoke) / "metrics.json", dst / f"metrics_zhao_{SPEC.key}.json")
