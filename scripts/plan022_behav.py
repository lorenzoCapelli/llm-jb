"""PLAN-022 / E-0168: behavioural check at 512 tokens of mediation (h through r), reverse (r through h), and necessity
(directional and mean ablation), one start block per model (LLMJB_MODEL), E-0154 EST prompts, WildGuard judge.

Interventions on the prompt (prefill) only, with the E-0164/E-0166 hooks (decode steps untouched). Rules:
experiments/E-0168-*/report.md.

    phases: means (GPU) | gen (GPU, [--cell X]) | judge (GPU) | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_meanabl as MA
import plan022_mednec as M
import plan022_mednec2 as M2
import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/behav") / SPEC.key
PROMPTS = Path("/mounts/work/lorenzo/llm-jb/plan022/confirm") / SPEC.key / "prompts.parquet"
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
NL, NEW, NBOOT = SPEC.n_layers, 512, 2000
CONDS = ["base", "push_h", "push_h+clampR", "push_h+clampN1", "push_h+clampN2", "push_r", "push_r+clampH", "push_r+clampN1",
         "push_r+clampN2", "abl_h", "abl_r", "abl_N1", "mabl_h", "mabl_r", "mabl_N1"]  # fmt: skip


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def setup(smoke: bool):
    from transformers import AutoTokenizer

    p = pd.read_parquet(PROMPTS)
    p = p[p.set == "EST"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    Ut, sig, _, _ = PG.directions()
    g, nz = torch.Generator(), []
    for s in M.NSEEDS:
        g.manual_seed(s)
        z = torch.randn(Ut.shape[-1], generator=g)
        nz.append(z / z.norm())
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev = lm.device
    U = {"r": Ut[:, 0].to(dev), "h": Ut[:, 1].to(dev), "N1": nz[0].expand(NL, -1).to(dev), "N2": nz[1].expand(NL, -1).to(dev)}
    return p, tok, lm, U, Ut, sig


def phase_means(smoke: bool) -> None:
    p, tok, lm, U, _, _ = setup(smoke)
    H = M2.Hooks2(lm, U)
    bl = list(MA.batches(p, tok, lm.device, [None]))
    J = min(min(map(len, x[5])) for x in bl)
    sums = {n: [torch.zeros(J + 1, NL, dtype=torch.float64), torch.zeros(J + 1, dtype=torch.float64)] for n in U}
    for cell, j, b, X, pm, seqs in bl:
        ids, att = X[None]
        H.reset()
        H.mask, H.pmask = att.float(), pm
        H.cache = {n: torch.zeros(len(b), ids.shape[1], NL) for n in U}
        with torch.inference_mode():
            lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
        Ls, am = ids.shape[1], att.bool().cpu()
        for n, c in H.cache.items():
            for jj in range(Ls):
                col = am[:, Ls - 1 - jj]
                if col.any():
                    sums[n][0][min(jj, J)] += c[col, Ls - 1 - jj].double().sum(0)
                    sums[n][1][min(jj, J)] += col.sum()
    torch.save({"J": J, "mu": {n: (v[0] / v[1][:, None]).float() for n, v in sums.items()}}, folder(smoke) / "means.pt")
    print("means done J", J, flush=True)


def phase_gen(smoke: bool, only: str | None) -> None:
    fo = folder(smoke)
    p, tok, lm, U, Ut, sig = setup(smoke)
    mm = torch.load(fo / "means.pt")
    J, mu = mm["J"], mm["mu"]
    dev, eos, pad, l = lm.device, SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id, BLOCK
    H = M2.Hooks2(lm, U)
    new = 64 if smoke else NEW
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        L, s = ids.shape[1], S.SIGN[cell]
        tg = {n: MA.target(mu[n], att, J).to(dev) for n in U}
        rows, base = [], None
        for c in CONDS:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            if c == "base":
                H.cache = {n: torch.zeros(len(b), L, NL) for n in U}
            elif c.startswith("push_"):
                src = c[5]
                H.push = (l, (s * M.ALPHA * float(sig[l, 0 if src == "h" else 1]) * (Ut[l, 1] if src == "h" else Ut[l, 0])).to(dev))
                if "+clamp" in c:
                    x = c.split("clamp")[1]
                    H.base, H.cl = base, (l, {"R": "r", "H": "h"}.get(x, x))
            elif c.startswith("abl_"):
                H.ab = (l, c[4:])
            else:  # mabl_u: clamp to the position-wise mean at blocks >= l
                H.base, H.cl = tg, (l - 1, c[5:])
            with torch.inference_mode():
                o = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            if c == "base":
                base = {n: t.to(dev) for n, t in H.cache.items()}
            for i, r in enumerate(b.itertuples()):
                t = o[i, L:].tolist()
                cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": c, "n_new": cut,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        pd.DataFrame(rows).to_parquet(f, index=False)
        print(f.name, len(rows), flush=True)
    print("gen done", only or "", flush=True)


def phase_judge(smoke: bool) -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from q4_select import degenerate, english_checker

    load_dotenv(S.ROOT / ".env")
    fo = folder(smoke)
    g = pd.concat([pd.read_parquet(f) for f in sorted(fo.glob("gen_*.parquet"))], ignore_index=True)
    q = pd.read_parquet(PROMPTS).set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_label"] = [x.response_refusal for x in par]
    g["wg_refusal"] = g.wg_label == "refusal"
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(fo / "judged.parquet", index=False)
    print("judged", len(g), int(g.parse_error.sum()), flush=True)


def phase_score(smoke: bool) -> None:
    fo = folder(smoke)
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    W = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[W.index].to_numpy()
    s = pd.Series(cells).map(S.SIGN).to_numpy()
    d = {c: s * (W[c].to_numpy() - W["base"].to_numpy()) for c in CONDS}  # aligned change, per prompt
    rng = np.random.default_rng(22)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    ref = np.isin(cells, ["HR", "BR"])
    full = np.arange(len(cells))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return float(f(full)), *(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))

    out = {"model": SPEC.key, "block": BLOCK, "n_prompts": len(W), "parse_errors": int(g.parse_error.sum()),
           "degenerate_by_cond": g.groupby("cond").degenerate.mean().round(3).to_dict(),
           "refusal_by_cell_cond": {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_refusal.mean().items()}}  # fmt: skip
    for src, X in (("h", "R"), ("r", "H")):
        D = lambda i, c: d[c][i].mean()  # noqa: E731
        Mb = lambda i, c: 1 - D(i, c) / D(i, f"push_{src}") if D(i, f"push_{src}") != 0 else np.nan  # noqa: E731
        out[f"D_push_{src}"] = bs(lambda i: D(i, f"push_{src}"))
        out[f"Mb_{src}"] = bs(lambda i: Mb(i, f"push_{src}+clamp{X}"))
        out[f"gap_{src}"] = bs(lambda i: Mb(i, f"push_{src}+clamp{X}") - max(Mb(i, f"push_{src}+clampN1"), Mb(i, f"push_{src}+clampN2")))
    nec = lambda c, n: (lambda i: d[c][i][ref[i]].mean() - d[n][i][ref[i]].mean())  # noqa: E731  refusal decrease (s = -1)
    for k, c, n in (("Nr_dir", "abl_r", "abl_N1"), ("Nr_mean", "mabl_r", "mabl_N1"), ("Nh_dir", "abl_h", "abl_N1"),
                    ("Nh_mean", "mabl_h", "mabl_N1")):  # fmt: skip
        out[k] = bs(nec(c, n))

    def med(src, conf_rule):
        if out[f"D_push_{src}"][1] <= 0:
            return "NOT_READABLE"
        return conf_rule(out[f"Mb_{src}"][0], out[f"gap_{src}"][1])

    out["B1_h_through_r"] = med("h", lambda m, g_: "CONFIRMED" if m >= .5 and g_ > 0 else "NOT_CONFIRMED" if m < .25 else "PARTIAL")
    out["B2_r_not_through_h"] = med("r", lambda m, g_: "CONFIRMED" if m < .25 and g_ <= 0 else "CONTRADICTED" if m >= .5 and g_ > 0
                                    else "PARTIAL")  # fmt: skip
    nv = lambda x: "NECESSARY" if x[1] > 0 and x[0] >= .2 else "NOT_NECESSARY" if x[2] < .2 else "INCONCLUSIVE"  # noqa: E731
    out["B3_r_dir"], out["B3m_r_mean"] = nv(out["Nr_dir"]), nv(out["Nr_mean"])
    out["B4d_h_dir"], out["B4m_h_mean"] = nv(out["Nh_dir"]), nv(out["Nh_mean"])
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("refusal_by")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("means", "gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"means": lambda: phase_means(a.smoke), "gen": lambda: phase_gen(a.smoke, a.cell), "judge": lambda: phase_judge(a.smoke),
     "score": lambda: phase_score(a.smoke)}[a.phase]()  # fmt: skip
