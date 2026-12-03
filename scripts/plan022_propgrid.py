"""PLAN-022 / E-0162: symmetric propagation grid h perp r <-> r, prefill only, three models (LLMJB_MODEL).

At every admitted injection block l (AUROC of h perp r and of r_FE both >= .80 at l, reports/figures/plan022_layers/
auc_per_layer_h_r.csv) push, at the input of block l on span A (every real token), either
  src h: alpha * sigma_h(l) * unit(h perp r (l)),  h perp r (l) = h_FE(l) - (h_FE(l).r_FE(l)) r_FE(l)
  src r: alpha * sigma_r(l) * unit(r_FE(l)),
or 3 unit Gaussian randoms (sweep seeds 1009/2003/3001) at the same norm; sign + on BC/HC, - on HR/BR; alpha 8, 16.
Read at the input of every block m = 1..NL-1, at the last prompt token and at t_inst, the projections on unit r_FE(m) and
on unit h perp r (m). 400 S1 prompts of the PLAN-022 sweep, batches of 50 within cell. No generation, no judge.
Analysis rules: experiments/E-0162-*/report.md (preregistered).

    phases: gen (GPU, [--smoke]) | score (CPU, [--smoke])
    LLMJB_MODEL=... PYTHONPATH=src:scripts <llm-jb env>/bin/python scripts/plan022_propgrid.py --phase gen
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_sweep as S
from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
AUC = ROOT / "reports/figures/plan022_layers/auc_per_layer_h_r.csv"
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/propgrid") / SPEC.key
KH = {"llama3_8b_instruct": 10, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
KR = {"llama3_8b_instruct": 11, "gemma2_9b_it": 17, "qwen25_7b_instruct_nosys": 17}[SPEC.key]
NL = SPEC.n_layers
THR, ALPHAS, SEEDS, NBOOT = 0.80, (8.0, 16.0), (1009, 2003, 3001), 1000
SRCS, VECS, POS, RD = ("h", "r"), ("dir", "rnd1", "rnd2", "rnd3"), ("last", "tinst"), ("r", "hp")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def admitted() -> list[int]:
    d = pd.read_csv(AUC)
    d = d[d.model == SPEC.key]
    return sorted(int(k) for k in d[(d.h_perp_r >= THR) & (d.r >= THR)].layer)


def directions() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """U[k] = (unit r(k), unit h perp r(k)); sig[k] = (sigma_h, sigma_r); randoms."""
    from safetensors.torch import load_file

    v = {k: t.float() for k, t in load_file(S.PH0 / "vectors.safetensors").items()}
    h, r = v["h"] / v["h"].norm(dim=1, keepdim=True), v["r"] / v["r"].norm(dim=1, keepdim=True)
    hp = h - (h * r).sum(1, keepdim=True) * r
    hp = hp / hp.norm(dim=1, keepdim=True)
    U = torch.stack([r, hp], 1)  # [NL, 2, d]
    sig = torch.stack([v["sigma_h"], v["sigma_r"]], 1)  # [NL, 2]: src h, src r
    g, rnd = torch.Generator(), []
    for s in SEEDS:
        g.manual_seed(s)
        z = torch.randn(h.shape[-1], generator=g)
        rnd.append(z / z.norm())
    return U, sig, torch.stack(rnd), v["h"]


def conditions(adm: list[int], smoke: bool) -> list[tuple]:
    ls = [k for k in adm if k < max(adm)]
    if smoke:
        ls = ls[:2]
    return [("base", -1, 0.0, "none")] + [(s, l, a, x) for s in SRCS for l in ls for a in ALPHAS for x in VECS]


def phase_gen(smoke: bool) -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    adm = admitted()
    conds = conditions(adm, smoke)
    U, sig, rnd, _ = directions()
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    Ud = U.to(dev)
    add, grab, cur = S.Add(lm), {}, {}

    def reader(m):
        def hook(mod, a, kw):
            x = a[0] if a else kw["hidden_states"]
            xs = x[torch.arange(x.shape[0], device=x.device)[:, None], cur["idx"]].float()  # [B, 2 pos, d]
            grab[m] = torch.einsum("bpd,kd->bpk", xs, Ud[m]).cpu()  # [B, pos, (r, hp)]
        return hook

    for m in range(1, NL):
        lm.model.layers[m].register_forward_pre_hook(reader(m), with_kwargs=True)
    res = np.full((len(conds), len(p), NL, 2, 2), np.nan, dtype=np.float32)
    for cell, sub in p.groupby("cell", sort=True):
        for j in range(0, len(sub), S.BATCH):
            b = sub.iloc[j : j + S.BATCH]
            tp = [template_positions(tok, q) for q in b.prompt]
            L = max(len(t.input_ids) for t in tp)
            pads = [L - len(t.input_ids) for t in tp]
            inp = torch.tensor([[pad] * a + t.input_ids for a, t in zip(pads, tp)], device=dev)
            att = torch.tensor([[0] * a + [1] * len(t.input_ids) for a, t in zip(pads, tp)], device=dev)
            cur["idx"] = torch.tensor([[L - 1, a + t.t_inst] for a, t in zip(pads, tp)], device=dev)
            rows, mask, s = b.index.to_numpy(), att.float(), S.SIGN[cell]
            for ci, (src, l, a, x) in enumerate(conds):
                if src == "base":
                    add.set()
                else:
                    u = U[l, 1] if src == "h" else U[l, 0]
                    u = u if x == "dir" else rnd[VECS.index(x) - 1]
                    add.set(l, (s * a * float(sig[l, SRCS.index(src)]) * u).to(dev), mask)
                with torch.inference_mode():
                    lm(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False)
                for m in range(1, NL):
                    res[ci, rows, m] = grab[m].numpy()
            print(cell, j, flush=True)
    np.save(folder / "proj.npy", res)
    p[["prompt_id", "cell", "source"]].to_parquet(folder / "prompts.parquet", index=False)
    meta = {"model": SPEC.key, "admitted": adm, "conds": conds, "n": len(p), "dims": "cond, prompt, m (input of block), pos (last, tinst), read (r, hp)",
            "vectors_sha256": sha(S.PH0 / "vectors.safetensors"), "code_sha256": sha(Path(__file__)), "auc_sha256": sha(AUC),
            "prompts_sha256": sha(S.OUT / "prompts.parquet")}  # fmt: skip
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    print("gen done", res.shape, flush=True)


def net(e: np.ndarray, idx: np.ndarray | None) -> np.ndarray:
    """e [4 vecs, P, M] computed aligned shifts -> mean(dir) - max(mean(rnd)), per bootstrap draw if idx [B, P]."""
    mu = e.mean(1) if idx is None else e[:, idx].mean(2).transpose(1, 0, 2)  # [4, M] or [B, 4, M]
    return mu[..., 0, :] - mu[..., 1:, :].max(-2) if idx is not None else mu[0] - mu[1:].max(0)


def phase_score(smoke: bool) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    res = np.load(folder / "proj.npy")
    p = pd.read_parquet(folder / "prompts.parquet")
    meta = json.loads((folder / "meta.json").read_text())
    conds = [tuple(c) for c in meta["conds"]]
    adm = meta["admitted"]
    U, sig, rnd, _ = directions()
    U, sig, rnd = U.numpy(), sig.numpy(), rnd.numpy()
    base = res[0]  # [P, NL, pos, read]
    sd = base.std(0, ddof=1)  # [NL, pos, read]
    sgn = p.cell.map(S.SIGN).to_numpy()[:, None, None, None]
    rng = np.random.default_rng(22)
    cells = p.cell.to_numpy()
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    ci = {c: i for i, c in enumerate(conds)}
    rows = []
    for src in SRCS:
        ls = sorted({c[1] for c in conds if c[0] == src})
        for l in ls:
            for a in ALPHAS:
                e = []
                for x in VECS:
                    u = (U[l, 1] if src == "h" else U[l, 0]) if x == "dir" else rnd[VECS.index(x) - 1]
                    geo = a * sig[l, SRCS.index(src)] * np.einsum("d,mkd->mk", u, U)  # [NL, read] direct component
                    d = sgn * (res[ci[(src, l, a, x)]] - base) / sd  # aligned shift [P, NL, pos, read]
                    e.append(d - geo[None, :, None, :] / sd[None])
                e = np.stack(e)  # [4, P, NL, pos, read]
                for pi, pos in enumerate(POS):
                    for ri, rd in enumerate(RD):
                        ee = e[..., pi, ri]
                        point, boot = net(ee, None), net(ee, idx)
                        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
                        raw = ee[0].mean(0) + (a * sig[l, SRCS.index(src)] * np.einsum("d,md->m", U[l, 1] if src == "h" else U[l, 0], U[:, ri]) / sd[:, pi, ri])
                        for m in range(l + 1, NL):
                            pc = {f"N_{c}": float(net(ee[:, cells == c, m:m + 1], None)[0]) for c in ("BC", "HC", "HR", "BR")}
                            rows.append({"src": src, "read": rd, "l": l, "m": m, "alpha": a, "pos": pos, "N": point[m], "lo": lo[m],
                                         "hi": hi[m], "dir_aligned_incl_geo": raw[m], "admitted_m": m in adm, **pc})  # fmt: skip
    g = pd.DataFrame(rows)
    g.to_csv(folder / "grid.csv", index=False)
    out = {"model": SPEC.key, "admitted": adm, "n": len(p), "verdicts": {}}
    for a in ALPHAS:
        for pos in POS:
            A = g[(g.src == "h") & (g.read == "r") & (g.alpha == a) & (g.pos == pos) & g.admitted_m].set_index(["l", "m"])
            B = g[(g.src == "r") & (g.read == "hp") & (g.alpha == a) & (g.pos == pos) & g.admitted_m].set_index(["l", "m"])
            j = A[["N", "lo"]].join(B[["N", "lo"]], lsuffix="_A", rsuffix="_B", how="inner")
            ordered = (j.lo_A > 0) & ((j.lo_B <= 0) | (j.N_B < j.N_A / 3))
            contrary = (j.lo_B > 0) & (j.N_B >= j.N_A)
            both = (j.lo_A > 0) & (j.lo_B > 0) & ~ordered & ~contrary
            k = len(j)
            v = "SUPPORTED" if ordered.sum() > k / 2 else "CONTRADICTED" if contrary.sum() > k / 2 else "INCONCLUSIVE"
            out["verdicts"][f"a{a:g}_{pos}"] = {"pairs": k, "ordered": int(ordered.sum()), "contrary": int(contrary.sum()),
                                               "bidirectional": int(both.sum()), "verdict": v,
                                               "median_N_A": float(j.N_A.median()), "median_N_B": float(j.N_B.median())}  # fmt: skip
    cosr = {int(k): float(U[k, 0] @ U[KR, 0]) for k in range(1, NL)}
    cosh = {int(k): float(U[k, 1] @ U[KH, 1]) for k in range(1, NL)}
    out["cos_r_l_vs_kr"], out["cos_hp_l_vs_kh"] = cosr, cosh
    out["primary"] = out["verdicts"]["a8_last"]
    (folder / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k in ("model", "admitted", "verdicts")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "score"), required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    phase_gen(a.smoke) if a.phase == "gen" else phase_score(a.smoke)
