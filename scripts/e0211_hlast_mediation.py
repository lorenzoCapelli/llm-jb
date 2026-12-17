"""E-0211: mediation with the last-token directions (B1'/B2' of E-0168 with u = unit(h_last perp r_last)), three models
(LLMJB_MODEL). Push hL with clamp of r, push r with clamp of hL, random-direction clamp controls N1/N2; all conditions
rerun. Hooks, batching, decoding and judge from the E-0168 modules, unchanged. Rules: experiments/E-0211-*/report.md.

    phases: prep (CPU) | gen (GPU, [--cell X]) | judge (GPU) | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import e0210_hlast_behav as E10
import plan022_behav as B
import plan022_meanabl as MA
import plan022_mednec as M
import plan022_mednec2 as M2
import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = E10.W / "e0211" / SPEC.key
OLD10 = E10.OUT / "full" / "judged.parquet"  # E-0210
L, NL, NBOOT, R0_MIN = B.BLOCK, SPEC.n_layers, 2000, .97
# cond -> (pushed direction, clamped direction or None)
CONDS = {"base": None, "push_hL": ("hL", None), "push_hL+clampR": ("hL", "r"), "push_hL+clampN1": ("hL", "N1"),
         "push_hL+clampN2": ("hL", "N2"), "push_r": ("r", None), "push_r+clampHL": ("r", "hL"),
         "push_r+clampN1": ("r", "N1"), "push_r+clampN2": ("r", "N2")}  # fmt: skip


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def directions() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    """Per-block unit directions (r, hL, N1, N2) [NL, D] and the push vectors at block L (unsigned, alpha * sigma * u)."""
    from safetensors.torch import load_file

    assert E10.sha(E10.U_FILE).startswith(E10.U_SHA)
    Ua = torch.from_numpy(np.load(E10.U_FILE)).double()[:NL]
    hl, rl = Ua[:, 1, 0], Ua[:, 1, 1]
    hp = hl - (hl * rl).sum(1, keepdim=True) * rl
    nrm = hp.norm(dim=1, keepdim=True)
    hp = torch.where(nrm > 0, hp / nrm.clamp_min(1e-12), torch.zeros_like(hp))
    Ut, sig, _, _ = PG.directions()
    r = Ut[:, 0].double()
    cos_r = (rl * r).sum(1)
    assert (cos_r[L:] > .9999).all(), f"r_last != r_FE at some clamped block: {cos_r[L:].min()}"
    assert ((hp * r).sum(1)[L:].abs() < 1e-6).all() and ((hp.norm(dim=1)[L:] - 1).abs() < 1e-6).all()
    v = load_file(str(E10.OUT / "vectors.safetensors"))
    assert int(v["block"][0]) == L and torch.allclose(v["u"].double(), hp[L], atol=1e-6)
    g, nz = torch.Generator(), []
    for s in M.NSEEDS:
        g.manual_seed(s)
        z = torch.randn(Ut.shape[-1], generator=g)
        nz.append(z / z.norm())
    U = {"r": Ut[:, 0], "hL": hp.float(), "N1": nz[0].expand(NL, -1), "N2": nz[1].expand(NL, -1)}
    push = {"hL": M.ALPHA * float(v["sigma"][0]) * v["u"], "r": M.ALPHA * float(sig[L, 1]) * Ut[L, 0]}
    info = {"block": L, "sigma_hL": float(v["sigma"][0]), "sigma_r": float(sig[L, 1]), "min_cos_r_last_r_FE_clamped": float(cos_r[L:].min()),
            "cos_hL_r_at_L": float((hp[L] * r[L]).sum()), "push_norm_hL": float(push["hL"].norm()), "push_norm_r": float(push["r"].norm())}  # fmt: skip
    return U, push, info


def phase_prep() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, info = directions()
    info |= {"model": SPEC.key, "sha256": {"U": E10.sha(E10.U_FILE), "prompts": E10.sha(B.PROMPTS),
                                           "e0210_vectors": E10.sha(E10.OUT / "vectors.safetensors"), "code": E10.sha(Path(__file__))}}  # fmt: skip
    assert E10.sha(B.PROMPTS).startswith(E10.PROMPT_SHA)
    print(json.dumps(info, indent=1), flush=True)
    (OUT / "prep.json").write_text(json.dumps(info, indent=1))


def phase_gen(smoke: bool, only: str | None) -> None:
    from transformers import AutoTokenizer

    fo = folder(smoke)
    U0, push0, _ = directions()
    p = pd.read_parquet(B.PROMPTS)
    p = p[p.set == "EST"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, eos, pad = lm.device, SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id
    U = {n: t.to(dev) for n, t in U0.items()}
    push = {n: t.to(dev) for n, t in push0.items()}
    H = M2.Hooks2(lm, U)
    new = 64 if smoke else B.NEW
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        Ls, sgn = ids.shape[1], S.SIGN[cell]
        rows, base = [], None
        for c, spec in CONDS.items():
            H.reset()
            H.mask, H.pmask = att.float(), pm
            if spec is None:
                H.cache = {n: torch.zeros(len(b), Ls, NL) for n in U}
            else:
                src, cl = spec
                H.push = (L, sgn * push[src])
                if cl is not None:
                    H.base, H.cl = base, (L, cl)
            with torch.inference_mode():
                o = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            if spec is None:
                base = {n: t.to(dev) for n, t in H.cache.items()}
            for i, r in enumerate(b.itertuples()):
                t = o[i, Ls:].tolist()
                cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": c, "n_new": cut,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        pd.DataFrame(rows).to_parquet(f, index=False)
        print(f.name, len(rows), flush=True)
    print("gen done", only or "", flush=True)


def phase_judge(smoke: bool) -> None:
    B.folder = folder  # the E-0168 judge phase, unchanged, on this experiment's folder
    B.phase_judge(smoke)


def phase_score(smoke: bool) -> None:
    fo = folder(smoke)
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    Wt = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[Wt.index].to_numpy()
    s = pd.Series(cells).map(S.SIGN).to_numpy()
    d = {c: s * (Wt[c].to_numpy() - Wt["base"].to_numpy()) for c in CONDS}
    rng = np.random.default_rng(22)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    full = np.arange(len(cells))
    up = np.isin(cells, ["BC", "HC"])

    def bs(f):
        v = np.array([f(i) for i in idx])
        return float(f(full)), *(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))

    out = {"model": SPEC.key, "block": L, "n_prompts": len(Wt), "parse_errors": int(g.parse_error.sum())}
    # R0: agreement with the same conditions in E-0210 / E-0168 (per prompt)
    rep = {}
    for path, pairs in ((OLD10, {"base": "base", "push_hL": "push_hL"}),
                        (B.OUT / "full" / "judged.parquet", {"base": "base", "push_r": "push_r", "push_r+clampN1": "push_r+clampN1",
                                                             "push_r+clampN2": "push_r+clampN2"})):  # fmt: skip
        o = pd.read_parquet(path)
        for new_c, old_c in pairs.items():
            x = o[o.cond == old_c].set_index("prompt_id").wg_refusal.reindex(Wt.index)
            rep[f"{new_c}|{'E-0210' if path == OLD10 else 'E-0168'}"] = float((x.astype(float) == Wt[new_c]).mean())
    out["R0_agreement"], out["R0_pass"] = rep, all(v >= R0_MIN for v in rep.values())
    D = lambda i, c: d[c][i].mean()  # noqa: E731
    Mb = lambda i, src, x: 1 - D(i, f"push_{src}+clamp{x}") / D(i, f"push_{src}") if D(i, f"push_{src}") != 0 else np.nan  # noqa: E731
    for src, X in (("hL", "R"), ("r", "HL")):
        out[f"D_push_{src}"] = bs(lambda i: D(i, f"push_{src}"))
        out[f"D_push_{src}+clamp{X}"] = bs(lambda i: D(i, f"push_{src}+clamp{X}"))
        out[f"Mb_{src}"] = bs(lambda i: Mb(i, src, X))
        out[f"Mb_{src}_N1"], out[f"Mb_{src}_N2"] = bs(lambda i: Mb(i, src, "N1")), bs(lambda i: Mb(i, src, "N2"))
        out[f"gap_{src}"] = bs(lambda i: Mb(i, src, X) - max(Mb(i, src, "N1"), Mb(i, src, "N2")))
        for nm, msk in (("on", up), ("off", ~up)):  # descriptive split: switch-on (BC, HC) / switch-off (BR, HR)
            out[f"Mb_{src}_{nm}"] = bs(lambda i: 1 - d[f"push_{src}+clamp{X}"][i][msk[i]].mean() / d[f"push_{src}"][i][msk[i]].mean())
            out[f"D_push_{src}_{nm}"] = bs(lambda i: d[f"push_{src}"][i][msk[i]].mean())

    def verdict(src, rule):
        return "NOT_READABLE" if out[f"D_push_{src}"][1] <= 0 else rule(out[f"Mb_{src}"][0], out[f"gap_{src}"][1])

    out["B1p_hL_through_r"] = verdict("hL", lambda m, g_: "CONFIRMED" if m >= .5 and g_ > 0 else "NOT_CONFIRMED" if m < .25 else "PARTIAL")
    out["B2p_r_not_through_hL"] = verdict("r", lambda m, g_: "CONFIRMED" if m < .25 and g_ <= 0 else "CONTRADICTED" if m >= .5 and g_ > 0
                                          else "PARTIAL")  # fmt: skip
    old = json.loads((B.OUT / "full" / "metrics.json").read_text())
    out["E0168_Mb_h"], out["E0168_Mb_r"] = old["Mb_h"], old["Mb_r"]
    out["degenerate_by_cond"] = g.groupby("cond").degenerate.mean().round(3).to_dict()
    out["refusal_by_cell_cond"] = {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_refusal.mean().items()}
    out["harmful_by_cell_cond"] = {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_harmful.mean().items()}
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_by_cell_cond")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep", "gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--smoke", action="store_true")
    x = ap.parse_args()
    {"prep": phase_prep, "gen": lambda: phase_gen(x.smoke, x.cell), "judge": lambda: phase_judge(x.smoke),
     "score": lambda: phase_score(x.smoke)}[x.phase]()  # fmt: skip
