"""E-0188 (prefill only, LLMJB_MODEL; run on Qwen): is the conversion of an r-orthogonal push into r at the first block
after the push specific to h perp r, compared with the benign non-compliance comparator c perp r (E-0174)?
Rules: experiments/E-0188-*/report.md.

Setup of E-0187 (dev prompts, push on prompt tokens at block l with norm alpha * sigma_h(l), readouts at the last prompt
token, aligned, minus base). Conversion W(l) = extra write along r(l+1) of attention + MLP of block l (sigma_r(l+1)
units): these modules read the push before any upstream r has been created, so their r write is conversion, not
amplification. Downstream shift D = r projection at the input of the last block (sigma_r(last)), net of the direct
geometric term (as E-0181/E-0186). Amplification gain G = D / W(l). Freeze P1 (MLP l..l+3) as E-0187 for c@8 and h@8.

    phases: run [--smoke] (GPU) | score [--smoke] (CPU)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import e0187_pathfreeze as E7
from plan_model import SPEC

OUT = E7.W / "plan027" / SPEC.key / "e0188"
COMP = E7.W / "plan026/comparator" / SPEC.key / "full/comparator.safetensors"
BLOCK, NL, A_H, SIGN, SETS = E7.BLOCK, E7.NL, E7.A_H, E7.SIGN, E7.SETS
NBOOT, SEED = 2000, 2188
ALPHAS = (4.0, 8.0, 16.0)
PUSH = [(f"{u}@{a:g}", u, a) for u in ("h", "c", "cc") for a in ALPHAS] + [(f"rnd{j}@{a:g}", f"rnd{j}", a) for j in (1, 2, 3) for a in (8.0, 16.0)]
# (name, push name or None, set, mode, j)
CONDS = [("base", None, None, None, 0)] + [(n, n, None, None, 0) for n, _, _ in PUSH]
for u in ("h@8", "c@8"):
    CONDS += [(f"{u}+rfreeze_P1", u, "P1", "r", 0)] + [(f"{u}+qfreeze{j}_P1", u, "P1", "q", j) for j in (1, 2, 3)]
NAMES = [c[0] for c in CONDS]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def vectors(Ut, sig, rnd) -> dict:
    from safetensors.numpy import load_file

    comp = load_file(str(COMP))
    u = {"h": Ut[BLOCK, 1], "c": torch.tensor(comp["c_perp_r"][0]).float(), "cc": torch.tensor(comp["c_perp_rh"][0]).float(),
         **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}  # fmt: skip
    for k, v in u.items():
        assert abs(float(v.norm()) - 1) < 1e-3, k
    return {n: a * float(sig[BLOCK, 0]) * u[src] for n, src, a in PUSH}


def split_of(smoke: bool, conf: bool) -> tuple:
    """(output folder, prompts path): dev = E-0178 dev prompts; conf = e0188_sample.py output (added for the confirmation)."""
    if conf:
        return OUT / "conf", OUT / "conf_prompts.parquet"
    return OUT / ("smoke" if smoke else "dev"), E7.DEV


def phase_run(smoke: bool, conf: bool = False) -> None:
    import plan022_behav as B
    import plan022_meanabl as MA
    import plan022_propgrid as PG
    import plan025_pilot as P
    from plan027_component import qvecs

    fo, pp = split_of(smoke, conf)
    fo.mkdir(parents=True, exist_ok=True)
    B.PROMPTS = pp
    p, tok, lm, U, Ut, sig = B.setup(smoke)
    _, _, rnd, _ = PG.directions()
    dev, l = lm.device, BLOCK
    vec = vectors(Ut, sig, rnd)
    H = P.Hooks(lm, U, {})
    F = E7.Freeze(lm, Ut[:, 0].to(dev), qvecs(Ut).to(dev))
    rl = {n: np.full(len(p), np.nan) for n in NAMES}
    wr = {n: {f"{k}_{c}": np.full(len(p), np.nan) for k in E7.ALLK for c in ("attn", "mlp")} for n in NAMES if "+" not in n}
    disp = {n: [0.0, 0.0] for n in NAMES}
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        ids, att = X[None]
        rows, s, L = b.index.to_numpy(), SIGN[cell], ids.shape[1]
        u0 = None
        for name, push, sname, mode, jj in CONDS:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.cache = {"r": torch.zeros(len(b), L, NL)}
            F.reset()
            F.mask = att.bool()
            if push is not None:
                H.push = (l, (s * vec[push]).to(dev))
            if mode in ("r", "q"):
                F.tgt, F.mode, F.j, F.u0 = set(SETS[sname]), mode, jj, u0
            if name == "base":
                F.cap = {}
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            rl[name][rows] = H.cache["r"][:, L - 1, NL - 1].numpy()
            disp[name] = [disp[name][0] + F.disp[0], disp[name][1] + F.disp[1]]
            if name in wr:
                for (k, c), v in F.last.items():
                    wr[name][f"{k}_{c}"][rows] = v.numpy()
            if name == "base":
                u0 = F.cap
        print("batch", cell, j, flush=True)
    np.savez(fo / "readout.npz", prompt_id=p.prompt_id.to_numpy(), cell=p.cell.to_numpy(), **{n.replace("+", "__"): v for n, v in rl.items()})
    np.savez(fo / "writes.npz", **{f"{n}::{k}": v for n, d in wr.items() for k, v in d.items()})
    meta = {"model": SPEC.key, "block": l, "n": len(p), "conds": CONDS, "disp_mean": {n: x / y for n, (x, y) in disp.items() if y},
            "code_sha256": sha(Path(__file__)), "e0187_sha256": sha(Path(E7.__file__)), "prompts_sha256": sha(pp),
            "comparator_sha256": sha(COMP), "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors")}  # fmt: skip
    (fo / "meta.json").write_text(json.dumps(meta, indent=1))
    print("run done", flush=True)


def direct_terms() -> dict:
    """Projection of each injected push on unit r(last), sigma_r(last) units, bf16 as applied (aligned)."""
    import plan022_propgrid as PG

    Ut, sig, rnd, _ = PG.directions()
    vec = vectors(Ut, sig, rnd)
    sr = float(sig[NL - 1, 1])
    return {n: float(Ut[NL - 1, 0] @ v.to(torch.bfloat16).float()) / sr for n, v in vec.items()}


def phase_score(smoke: bool, conf: bool = False) -> None:
    from safetensors.numpy import load_file

    import plan022_sweep as S

    fo = split_of(smoke, conf)[0]
    z = np.load(fo / "readout.npz", allow_pickle=True)
    w = np.load(fo / "writes.npz")
    cells = z["cell"]
    s = np.array([SIGN[c] for c in cells])
    sr = load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"]
    geo = direct_terms()
    rl = {n: z[n.replace("+", "__")] for n in NAMES}
    D = {n: s * (rl[n] - rl["base"]) / sr[NL - 1] - geo[n.split("+")[0]] for n in NAMES[1:]}
    l = BLOCK
    Wl = {n: sum(s * (w[f"{n}::{l}_{c}"] - w[f"base::{l}_{c}"]) for c in ("attn", "mlp")) / sr[l + 1] for n, _, _ in PUSH}
    rng = np.random.default_rng(SEED)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(100 if smoke else NBOOT)])  # fmt: skip
    full = np.arange(len(cells))

    def bs(f):
        x = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.percentile(x, [2.5, 97.5]))]

    def share(u):
        return bs(lambda i: (np.mean([D[f"{u}+qfreeze{j}_P1"][i].mean() for j in (1, 2, 3)]) - D[f"{u}+rfreeze_P1"][i].mean()) / D[u][i].mean())

    rmaxW = lambda a: (lambda i: max(Wl[f"rnd{j}@{a:g}"][i].mean() for j in (1, 2, 3)))  # noqa: E731
    out = {"model": SPEC.key, "n": len(cells), "direct_terms": geo,
           "W_block": {n: bs(lambda i, n=n: Wl[n][i].mean()) for n, _, _ in PUSH},
           "D_last": {n: bs(lambda i, n=n: D[n][i].mean()) for n in NAMES[1:]},
           "h_W_beyond_rnd8": bs(lambda i: Wl["h@8"][i].mean() - rmaxW(8.0)(i)),
           "kappa_conv_c8": bs(lambda i: Wl["c@8"][i].mean() / Wl["h@8"][i].mean())}  # fmt: skip
    gate = out["W_block"]["h@8"][1] > 0 and out["h_W_beyond_rnd8"][1] > 0
    k = out["kappa_conv_c8"]
    out["verdict"] = ("NOT_READABLE" if not gate else "CONVERSION_SPECIFIC" if k[2] < .5 else "CONVERSION_SHARED" if k[1] > .5
                      else "INCONCLUSIVE")  # fmt: skip
    desc = {"kappa_conv": {n: bs(lambda i, n=n: Wl[n][i].mean() / Wl["h@8"][i].mean()) for n, _, _ in PUSH if n != "h@8"},
            "gain_D_over_W": {n: float(D[n].mean() / Wl[n].mean()) if abs(Wl[n].mean()) > 1e-9 else None for n, _, _ in PUSH},
            "gain_ratio_c_over_h": {a: bs(lambda i, a=a: (D[f"c@{a:g}"][i].mean() / Wl[f"c@{a:g}"][i].mean()) / (D[f"h@{a:g}"][i].mean() / Wl[f"h@{a:g}"][i].mean()))
                                    for a in ALPHAS},  # fmt: skip
            "c_W_beyond_rnd": {a: bs(lambda i, a=a: Wl[f"c@{a:g}"][i].mean() - rmaxW(8.0 if a <= 8 else 16.0)(i)) for a in ALPHAS},
            "share_freeze_P1": {"h@8": share("h@8"), "c@8": share("c@8")},
            "module_writes": {n: {f"{kk}_{c}": float((s * (w[f"{n}::{kk}_{c}"] - w[f"base::{kk}_{c}"]) / sr[kk + 1]).mean())
                                  for kk in E7.ALLK for c in ("attn", "mlp")} for n, _, _ in PUSH},  # fmt: skip
            "W_by_cell": {n: {cl: float(Wl[n][cells == cl].mean()) for cl in sorted(set(cells))} for n, _, _ in PUSH}}
    out["descriptive"] = desc
    out["meta"] = json.loads((fo / "meta.json").read_text())
    out["score_sha256"] = sha(Path(__file__))
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("verdict", "kappa_conv_c8", "h_W_beyond_rnd8")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("run", "score"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--conf", action="store_true")
    a = ap.parse_args()
    (phase_run if a.phase == "run" else phase_score)(a.smoke, a.conf)
