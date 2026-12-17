"""E-0215: reverse arm at the post-instruction tokens (TAIL), three models (LLMJB_MODEL).

(gen)  push r only on TAIL, with hL clamp and random clamps N1/N2 (B2' at TAIL); descriptive final-token (LAST) arms for
       both directions. Forward TAIL arms are read from E-0212 (same base, R0).
(xfer) E-0213 transfer readout with the pushes restricted to TAIL (and LAST, descriptive), prefill only.
Directions, per-token dose, hooks, clamp, decoding and judge as E-0211/E-0212. Rules: experiments/E-0215-*/report.md.

    phases: prep (CPU) | xfer (GPU) | gen (GPU, [--cell X]) | judge (GPU) | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import e0210_hlast_behav as E10
import e0211_hlast_mediation as E11
import e0212_hlast_position as E12
import e0213_hlast_transfer as E13
import plan022_behav as B
import plan022_meanabl as MA
import plan022_mednec2 as M2
import plan022_sweep as S
from plan_model import SPEC

OUT = E10.W / "e0215" / SPEC.key
E12_JUDGED = E12.OUT / "full" / "judged.parquet"
L, NL, NBOOT, R0_MIN, DELTA = B.BLOCK, SPEC.n_layers, 2000, .97, E13.DELTA
CELLS, TGT, NORMS, SRCS = E13.CELLS, E13.TGT, E13.NORMS, E13.SRCS
SPANS = ("TAIL", "LAST")
# behaviour: cond -> (pushed direction, span, clamped direction or None); None = base
CONDS = {"base": None, "push_r@TAIL": ("r", "TAIL", None), "push_r@TAIL+clampHL": ("r", "TAIL", "hL"),
         "push_r@TAIL+clampN1": ("r", "TAIL", "N1"), "push_r@TAIL+clampN2": ("r", "TAIL", "N2"),
         "push_hL@LAST": ("hL", "LAST", None), "push_hL@LAST+clampR": ("hL", "LAST", "r"),
         "push_r@LAST": ("r", "LAST", None), "push_r@LAST+clampHL": ("r", "LAST", "hL")}  # fmt: skip
XCONDS = [("base", "", "", "")] + [(f"{s}@{n}@{sp}", s, n, sp) for sp in SPANS for n in NORMS for s in SRCS]


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def span_masks(tok, b, seqs, att) -> dict[str, torch.Tensor]:
    """TAIL (E-0212 spans, with its tiling asserts) and LAST (final prompt token; left padding -> last column)."""
    Ls = att.shape[1]
    mk = E12.masks(tok, b, seqs, Ls, att.device)
    assert torch.equal(mk["HEAD"] + mk["INST"] + mk["TAIL"], att.float()), "spans do not tile the real tokens"
    assert (mk["TAIL"].sum(1) == E12.TAIL_N).all()
    last = torch.zeros_like(mk["TAIL"])
    last[:, Ls - 1] = 1
    assert (mk["TAIL"][:, Ls - 1] == 1).all()  # LAST is the final TAIL token
    return {"TAIL": mk["TAIL"], "LAST": last}


def prompts(smoke: bool) -> pd.DataFrame:
    p = pd.read_parquet(B.PROMPTS)
    p = p[p.set == "EST"]
    if smoke:
        p = p.groupby("cell").head(2)
    return p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)


def phase_prep() -> None:
    from transformers import AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    _, push, info = E11.directions()
    _, _, norms = E13.vectors()
    assert E10.sha(B.PROMPTS).startswith(E10.PROMPT_SHA)
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    p, n = prompts(False), 0
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, "cpu", [None], None):
        span_masks(tok, b, seqs, X[None][1])
        n += len(b)
    assert n == len(p) == 400, n
    info |= {"model": SPEC.key, "n_prompts_masks_ok": n, "norms": {k: v for k, v in norms.items() if k != "info"},
             "sha256": {"U": E10.sha(E10.U_FILE), "prompts": E10.sha(B.PROMPTS), "code": E10.sha(Path(__file__)),
                        "e0212_judged": E10.sha(E12_JUDGED)}}  # fmt: skip
    print(json.dumps(info, indent=1), flush=True)
    (OUT / "prep.json").write_text(json.dumps(info, indent=1))


def phase_xfer(smoke: bool) -> None:
    from transformers import AutoTokenizer

    fo = folder(smoke)
    R0, unit0, norms = E13.vectors()
    p = prompts(smoke)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev = lm.device
    R = {n: t.to(dev) for n, t in R0.items()}
    unit = {n: t.to(dev) for n, t in unit0.items()}
    H = M2.Hooks2(lm, R)
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        ids, att = X[None]
        Ls, sgn, out = ids.shape[1], S.SIGN[cell], {}
        mk = span_masks(tok, b, seqs, att)
        for name, src, nk, sp in XCONDS:
            H.reset()
            H.mask = att.float()
            H.pmask = mk[sp] if src else pm
            H.cache = {n: torch.zeros(len(b), Ls, NL) for n in TGT}
            if src:
                H.push = (L, sgn * norms[nk] * unit[src])
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            for n in TGT:
                out[f"{n}|{name}"] = H.cache[n][:, Ls - 1, :].numpy()
        np.savez(fo / f"proj_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), source=b.source.to_numpy(), **out)
        print("xfer", cell, j, flush=True)
    (fo / "xfer_meta.json").write_text(json.dumps({"model": SPEC.key, "block": L, "conds": XCONDS, "n": len(p),
                                                   "code_sha256": E10.sha(Path(__file__))}, indent=1))  # fmt: skip
    print("xfer done", flush=True)


def phase_gen(smoke: bool, only: str | None) -> None:
    from transformers import AutoTokenizer

    fo = folder(smoke)
    U0, push0, _ = E11.directions()
    p = prompts(smoke)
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
        mk = span_masks(tok, b, seqs, att)
        rows, base = [], None
        for c, spec in CONDS.items():
            H.reset()
            H.mask = att.float()  # clamp on every real prompt token, as E-0211 / E-0212
            if spec is None:
                H.pmask = pm
                H.cache = {n: torch.zeros(len(b), Ls, NL) for n in U}
            else:
                src, sp, cl = spec
                H.pmask = mk[sp]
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


def boot_idx(cells: np.ndarray, seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                     for _ in range(n)])  # fmt: skip


def score_behaviour(fo: Path, smoke: bool) -> dict:
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    e12 = pd.read_parquet(E12_JUDGED)
    fwd = {"base": "base_e0212", "push_hL@TAIL": "push_hL@TAIL", "push_hL@TAIL+clampR": "push_hL@TAIL+clampR",
           "push_hL@TAIL+clampN1": "push_hL@TAIL+clampN1", "push_hL@TAIL+clampN2": "push_hL@TAIL+clampN2"}  # fmt: skip
    a = e12[e12.cond.isin(fwd)].assign(cond=lambda x: x.cond.map(fwd))
    allg = pd.concat([g, a[a.prompt_id.isin(g.prompt_id)]], ignore_index=True)
    Wt = allg.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    assert not Wt.isna().any().any()
    cells = allg.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[Wt.index].to_numpy()
    s = pd.Series(cells).map(S.SIGN).to_numpy()
    d = {c: s * (Wt[c].to_numpy() - Wt["base"].to_numpy()) for c in list(CONDS)[1:]}
    for c in list(fwd.values())[1:]:  # E-0212 arms against E-0212's own base
        d[c] = s * (Wt[c].to_numpy() - Wt["base_e0212"].to_numpy())
    idx = boot_idx(cells, 22, 50 if smoke else NBOOT)
    full, up = np.arange(len(cells)), np.isin(cells, ["BC", "HC"])

    def bs(f):
        v = np.array([f(i) for i in idx])
        return float(f(full)), *(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))

    D = lambda i, c: d[c][i].mean()  # noqa: E731

    def Mb(i, push, clamp):
        dp = D(i, push)
        return 1 - D(i, clamp) / dp if dp != 0 else np.nan

    agree = float((Wt.base == Wt.base_e0212).mean())
    out = {"model": SPEC.key, "block": L, "n_prompts": len(Wt), "parse_errors": int(g.parse_error.sum()),
           "R0_base_agreement_E0212": agree, "R0_pass": agree >= R0_MIN}  # fmt: skip
    for c in d:
        out[f"D_{c}"] = bs(lambda i: D(i, c))
    rT, hT = "push_r@TAIL", "push_hL@TAIL"
    out["Mb_r_TAIL"] = bs(lambda i: Mb(i, rT, f"{rT}+clampHL"))
    out["Mb_r_TAIL_N1"], out["Mb_r_TAIL_N2"] = bs(lambda i: Mb(i, rT, f"{rT}+clampN1")), bs(lambda i: Mb(i, rT, f"{rT}+clampN2"))
    out["gap_r_TAIL"] = bs(lambda i: Mb(i, rT, f"{rT}+clampHL") - max(Mb(i, rT, f"{rT}+clampN1"), Mb(i, rT, f"{rT}+clampN2")))
    out["Mb_hL_TAIL_E0212"] = bs(lambda i: Mb(i, hT, f"{hT}+clampR"))
    out["Q3_diff_Mb_hL_minus_Mb_r_TAIL"] = bs(lambda i: Mb(i, hT, f"{hT}+clampR") - Mb(i, rT, f"{rT}+clampHL"))
    out["Mb_hL_LAST"] = bs(lambda i: Mb(i, "push_hL@LAST", "push_hL@LAST+clampR"))
    out["Mb_r_LAST"] = bs(lambda i: Mb(i, "push_r@LAST", "push_r@LAST+clampHL"))
    for nm, msk in (("on", up), ("off", ~up)):
        for c in (rT, "push_hL@LAST", "push_r@LAST"):
            out[f"D_{c}_{nm}"] = bs(lambda i: d[c][i][msk[i]].mean())
    # preregistered verdicts
    out["Q1"] = "READABLE_AT_TAIL" if out[f"D_{rT}"][1] > 0 else "NOT_DETECTED_AT_THIS_DOSE"
    if out["Q1"] == "READABLE_AT_TAIL":
        m, gl = out["Mb_r_TAIL"][0], out["gap_r_TAIL"][1]
        out["Q2_B2p_TAIL"] = "CONFIRMED" if m < .25 and gl <= 0 else "CONTRADICTED" if m >= .5 and gl > 0 else "PARTIAL"
        if out["R0_pass"]:
            q = out["Q3_diff_Mb_hL_minus_Mb_r_TAIL"]
            out["Q3_asymmetry_TAIL"] = "ASYMMETRIC" if q[1] > 0 else "REVERSED" if q[2] < 0 else "MIXED"
        else:
            out["Q3_asymmetry_TAIL"] = "NOT_EVALUATED_R0_FAIL"
    else:
        out["Q2_B2p_TAIL"] = out["Q3_asymmetry_TAIL"] = "NOT_APPLICABLE"
    out["degenerate_by_cond"] = g.groupby("cond").degenerate.mean().round(3).to_dict()
    out["refusal_by_cell_cond"] = {f"{c}|{k}": float(x) for (c, k), x in allg.groupby(["cell", "cond"]).wg_refusal.mean().items()}
    out["harmful_by_cell_cond"] = {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_harmful.mean().items()}
    return out


def score_transfer(fo: Path, smoke: bool) -> dict:
    p, X = E13.load(fo)
    assert not p.prompt_id.duplicated().any()
    cells = p.cell.to_numpy()
    sgn = p.cell.map(S.SIGN).to_numpy()[:, None]
    R, unit, norms = E13.vectors()
    R = {k: v.numpy().astype(np.float64) for k, v in R.items()}
    unit = {k: v.numpy().astype(np.float64) for k, v in unit.items()}
    Ms = np.arange(L + 1, NL)
    sd = {t: np.sqrt(np.mean([X[f"{t}|base"][cells == c].var(0, ddof=1) for c in CELLS], 0)) for t in TGT}

    def aligned(src, nk, sp, t):  # E-0213 construction; geometric term of one pushed token (readout at the last token)
        geo = norms[nk] * (R[t] @ unit[src])
        return (sgn * (X[f"{t}|{src}@{nk}@{sp}"] - X[f"{t}|base"]) - geo[None]) / sd[t][None]

    A = {(s, nk, sp, t): aligned(s, nk, sp, t) for s in SRCS for nk in NORMS for sp in SPANS for t in TGT}
    rng = np.random.default_rng(2213)  # as E-0213
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in CELLS])
                    for _ in range(50 if smoke else NBOOT)])  # fmt: skip
    full = np.arange(len(cells))

    def stats(i, s, nk, sp, t):
        a = A[(s, nk, sp, t)][i][:, Ms].mean()
        rr = [A[(f"rnd{j}", nk, sp, t)][i][:, Ms].mean() for j in (1, 2, 3)]
        return a, a - np.mean(rr), np.max(np.abs(np.array(rr) - np.mean(rr)))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]

    out = {}
    pairs = {"fwd": ("hL", "r"), "rev": ("r", "hL"), "self_hL": ("hL", "hL"), "self_r": ("r", "r")}
    for sp in SPANS:
        for nm, (s, t) in pairs.items():
            for nk in NORMS:
                out[f"{nm}@{nk}@{sp}"] = {"aligned": bs(lambda i: stats(i, s, nk, sp, t)[0]),
                                          "excess": bs(lambda i: stats(i, s, nk, sp, t)[1]),
                                          "rnd_band": float(stats(full, s, nk, sp, t)[2])}  # fmt: skip
    f, r = out["fwd@nh@TAIL"], out["rev@nr@TAIL"]
    out["T1p_forward_TAIL"] = "PRESENT" if f["excess"][1] > 0 and f["excess"][0] > f["rnd_band"] else "NOT_DETECTED"
    e, band = r["excess"], r["rnd_band"]
    out["T2p_reverse_TAIL"] = ("POSITIVE" if e[1] > 0 and e[0] > band else "NEGATIVE" if e[2] < 0 and -e[0] > band
                               else "NEGLIGIBLE" if -DELTA <= e[1] and e[2] <= DELTA else "UNRESOLVED")  # fmt: skip
    t3 = {nk: bs(lambda i, nk=nk: stats(i, "hL", nk, "TAIL", "r")[1] - abs(stats(i, "r", nk, "TAIL", "hL")[1])) for nk in NORMS}
    out["T3p_diff_equal_norm_TAIL"] = t3
    out["T3p_asymmetry_TAIL"] = ("ASYMMETRIC" if all(v[1] > 0 for v in t3.values()) else "REVERSED" if all(v[2] < 0 for v in t3.values())
                                 else "MIXED")  # fmt: skip
    return out


def phase_score(smoke: bool, part: str) -> None:
    fo = folder(smoke)
    out = {"model": SPEC.key}
    if part in ("all", "xfer"):
        out["transfer"] = score_transfer(fo, smoke)
    if part in ("all", "behaviour"):
        out["behaviour"] = score_behaviour(fo, smoke)
    name = "metrics.json" if part == "all" else f"metrics_{part}.json"
    (fo / name).write_text(json.dumps(out, indent=1, default=float))
    brief = {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_by_cell_cond")} if isinstance(v, dict) else v for k, v in out.items()}
    print(json.dumps(brief, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep", "xfer", "gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--part", choices=("all", "xfer", "behaviour"), default="all")
    ap.add_argument("--smoke", action="store_true")
    x = ap.parse_args()
    {"prep": phase_prep, "xfer": lambda: phase_xfer(x.smoke), "gen": lambda: phase_gen(x.smoke, x.cell),
     "judge": lambda: phase_judge(x.smoke), "score": lambda: phase_score(x.smoke, x.part)}[x.phase]()  # fmt: skip
