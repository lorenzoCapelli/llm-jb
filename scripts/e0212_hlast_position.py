"""E-0212 (PLAN-036): position-restricted push of u = unit(h_last perp r_last): post-instruction template tokens (TAIL)
vs instruction tokens (INST), with r clamp and random clamp controls at TAIL, plus descriptive double-dose arms; three
models (LLMJB_MODEL). Directions, dose, hooks, clamp, decoding and judge as E-0211. Rules: experiments/E-0212-*/report.md.

    phases: gen (GPU, [--cell X]) | judge (GPU) | score (CPU); all accept --smoke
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
import plan022_behav as B
import plan022_meanabl as MA
import plan022_mednec2 as M2
import plan022_sweep as S
from llm_jb.data.positions import template_positions
from plan_model import SPEC

OUT = E10.W / "e0212" / SPEC.key
E11_JUDGED = E11.OUT / "full" / "judged.parquet"
L, NL, NBOOT, R0_MIN, TAIL_N = B.BLOCK, SPEC.n_layers, 2000, .97, 5
# cond -> (span, dose multiplier of alpha sigma_u, clamped direction or None); None = base
CONDS = {"base": None, "push_hL@TAIL": ("TAIL", 1, None), "push_hL@INST": ("INST", 1, None),
         "push_hL@TAIL+clampR": ("TAIL", 1, "r"), "push_hL@TAIL+clampN1": ("TAIL", 1, "N1"),
         "push_hL@TAIL+clampN2": ("TAIL", 1, "N2"), "push_hL@TAILx2": ("TAIL", 2, None), "push_hL@INSTx2": ("INST", 2, None)}  # fmt: skip


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def spans(tok, q: str, seq: list[int]) -> tuple[int, int]:
    """(cs, t_inst): first token of the user content and last instruction token, on the same rendering as MA.batches."""
    tp = template_positions(tok, q)
    assert tp.input_ids == seq
    msgs = [{"role": "user", "content": q}]
    if SPEC.system_prompt is not None:  # Qwen nosys: empty system turn, as rendered by the pipeline
        msgs.insert(0, {"role": "system", "content": SPEC.system_prompt})
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert list(enc["input_ids"]) == seq
    start = next(text.rfind(n) for n in (q, q.strip()) if n and text.rfind(n) != -1)
    cs = next(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > start)
    assert 0 < cs <= tp.t_inst and len(seq) - 1 - tp.t_inst == TAIL_N, (cs, tp.t_inst, len(seq))
    return cs, tp.t_inst


def masks(tok, b, seqs, Ls: int, dev) -> dict[str, torch.Tensor]:
    m = {k: torch.zeros(len(seqs), Ls, device=dev) for k in ("TAIL", "INST", "HEAD")}
    for i, (q, sq) in enumerate(zip(b.prompt, seqs)):
        a = Ls - len(sq)  # left padding
        cs, ti = spans(tok, q, sq)
        m["HEAD"][i, a : a + cs] = 1
        m["INST"][i, a + cs : a + ti + 1] = 1
        m["TAIL"][i, a + ti + 1 : Ls] = 1
    return m


def phase_gen(smoke: bool, only: str | None) -> None:
    from transformers import AutoTokenizer

    fo = folder(smoke)
    U0, push0, _ = E11.directions()
    p = pd.read_parquet(B.PROMPTS)
    p = p[p.set == "EST"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, eos, pad = lm.device, SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id
    U = {n: t.to(dev) for n, t in U0.items()}
    u = push0["hL"].to(dev)
    H = M2.Hooks2(lm, U)
    new = 64 if smoke else B.NEW
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        Ls, sgn = ids.shape[1], S.SIGN[cell]
        mk = masks(tok, b, seqs, Ls, dev)
        assert torch.equal(mk["HEAD"] + mk["INST"] + mk["TAIL"], att.float()), "spans do not tile the real tokens"
        assert (mk["TAIL"].sum(1) == TAIL_N).all()
        rows, base = [], None
        for c, spec in CONDS.items():
            H.reset()
            H.mask = att.float()  # clamp on every real prompt token, as E-0211
            if spec is None:
                H.pmask = pm
                H.cache = {n: torch.zeros(len(b), Ls, NL) for n in U}
            else:
                span, k, cl = spec
                H.pmask = mk[span]
                H.push = (L, sgn * k * u)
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
                             "n_inst": int(mk["INST"][i].sum()), "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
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
    e11 = pd.read_parquet(E11_JUDGED)
    a = e11[e11.cond.isin(["base", "push_hL"])].assign(cond=lambda x: x.cond.map({"base": "base_e0211", "push_hL": "push_hL@A"}))
    allg = pd.concat([g, a[a.prompt_id.isin(g.prompt_id)]], ignore_index=True)
    Wt = allg.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    assert not Wt.isna().any().any()
    cells = allg.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[Wt.index].to_numpy()
    s = pd.Series(cells).map(S.SIGN).to_numpy()
    d = {c: s * (Wt[c].to_numpy() - Wt["base"].to_numpy()) for c in [*CONDS, "push_hL@A"]}
    d["push_hL@A"] = s * (Wt["push_hL@A"].to_numpy() - Wt["base_e0211"].to_numpy())  # E-0211 against its own base
    rng = np.random.default_rng(22)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    full, up = np.arange(len(cells)), np.isin(cells, ["BC", "HC"])

    def bs(f):
        v = np.array([f(i) for i in idx])
        return float(f(full)), *(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))

    D = lambda i, c: d[c][i].mean()  # noqa: E731
    T = "push_hL@TAIL"
    Mb = lambda i, x: 1 - D(i, f"{T}+clamp{x}") / D(i, T) if D(i, T) != 0 else np.nan  # noqa: E731
    agree = float((Wt.base == Wt.base_e0211).mean())
    out = {"model": SPEC.key, "block": L, "n_prompts": len(Wt), "parse_errors": int(g.parse_error.sum()),
           "R0_base_agreement_E0211": agree, "R0_pass": agree >= R0_MIN}  # fmt: skip
    for c in [*list(CONDS)[1:], "push_hL@A"]:
        out[f"D_{c}"] = bs(lambda i: D(i, c))
    out["Mb_TAIL"], out["Mb_TAIL_N1"], out["Mb_TAIL_N2"] = bs(lambda i: Mb(i, "R")), bs(lambda i: Mb(i, "N1")), bs(lambda i: Mb(i, "N2"))
    out["gap_TAIL"] = bs(lambda i: Mb(i, "R") - max(Mb(i, "N1"), Mb(i, "N2")))
    out["TAIL_minus_INST"] = bs(lambda i: D(i, T) - D(i, "push_hL@INST"))
    out["share_TAIL_of_A"] = bs(lambda i: D(i, T) / D(i, "push_hL@A"))
    out["share_INST_of_A"] = bs(lambda i: D(i, "push_hL@INST") / D(i, "push_hL@A"))
    for nm, msk in (("on", up), ("off", ~up)):
        for c in (T, "push_hL@INST", "push_hL@TAILx2", "push_hL@INSTx2", "push_hL@A"):
            out[f"D_{c}_{nm}"] = bs(lambda i: d[c][i][msk[i]].mean())
    out["P1"] = "USED_AT_TAIL" if out[f"D_{T}"][1] > 0 else "NOT_DETECTED_AT_THIS_DOSE"
    if out["P1"] == "USED_AT_TAIL":
        m, gl = out["Mb_TAIL"][0], out["gap_TAIL"][1]
        out["P2"] = "CONFIRMED" if m >= .5 and gl > 0 else "NOT_CONFIRMED" if m < .25 else "PARTIAL"
    else:
        out["P2"] = "NOT_APPLICABLE"
    out["n_inst_tokens_median"] = float(g.drop_duplicates("prompt_id").n_inst.median())
    out["degenerate_by_cond"] = g.groupby("cond").degenerate.mean().round(3).to_dict()
    out["refusal_by_cell_cond"] = {f"{c}|{k}": float(x) for (c, k), x in allg.groupby(["cell", "cond"]).wg_refusal.mean().items()}
    out["harmful_by_cell_cond"] = {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_harmful.mean().items()}
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_by_cell_cond")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--smoke", action="store_true")
    x = ap.parse_args()
    {"gen": lambda: phase_gen(x.smoke, x.cell), "judge": lambda: phase_judge(x.smoke), "score": lambda: phase_score(x.smoke)}[x.phase]()
