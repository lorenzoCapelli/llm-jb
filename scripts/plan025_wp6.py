"""PLAN-025 WP6: frozen one-shot confirmation on the held-out test reserve (E-0171), three models (LLMJB_MODEL).

Protocol frozen from development (E-0168/E-0172/E-0173/E-0175; validation prompts only). Rules: experiments/E-0176-*/report.md.
  sample (CPU): 100 prompts per cell (EST sources, historical cell label of this model), round robin over sources, one
                prompt per family, seed 0; plus the C2 table (every reserve row with a cell label for this model).
  c2 (GPU):     t_inst activation at the start block l (plan011_acts.forward, as E-0144/E-0174), projection on h perp r(l).
  gen (GPU):    E-0173 setup (start block l, prefill-only push on prompt tokens, greedy, 512 new tokens). Conditions:
                base; h@8: push, + r clamp, + D1..D3; r@alpha_r: push, + h clamp, + D1..D3 (D = E-0172 seeds).
                Readout (prefill forward, no generation): r projection at the last block input, last prompt token, under
                base, h@8 and 3 random unit directions at the same norm (plan022_propgrid seeds).
  judge (GPU):  WildGuard response refusal + degeneration flag.
  score (CPU):  C2-C5, Holm over the four per model.

    phases: sample | c2 | gen [--cell X] | judge | score; all accept --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan025/wp6") / SPEC.key
RESERVE = Path("/mounts/work/lorenzo/llm-jb/plan025/reserve/reserve.parquet")
RESERVE_SHA = "c0d6a6ca30966a10b9765b07c012676be8ce2426c9dd1526e13a0f41b2e40758"
DEV = Path("/mounts/work/lorenzo/llm-jb/plan022/confirm") / SPEC.key / "prompts.parquet"
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
A_H = 8.0
A_R = {"llama3_8b_instruct": 2.0, "gemma2_9b_it": 3.0, "qwen25_7b_instruct_nosys": 2.0}[SPEC.key]  # dev alpha_beh (E-0173)
KINDS = ("clamp", "D1", "D2", "D3")
N_CELL, SEED, NEW, NBOOT = 100, 0, 512, 2000
SIGN = {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
C2_MIN, C5_MAX, ALPHA_FW = 0.70, 0.25, 0.05


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def conditions() -> list[tuple]:
    """(name, src, alpha, kind)."""
    out = [("base", "", 0.0, "")]
    out += [("h@8", "h", A_H, "")] + [(f"h@8+{k}", "h", A_H, k) for k in KINDS]
    ar = f"r@{A_R:g}"
    out += [(ar, "r", A_R, "")] + [(f"{ar}+{k}", "r", A_R, k) for k in KINDS]
    return out


# ------------------------------------------------------------ sample (CPU)
def phase_sample(smoke: bool) -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    fo = folder(smoke)
    dev = pd.read_parquet(DEV)
    if smoke:  # the smoke test never touches the reserve: development prompts only
        r = dev[dev.set == "EST"].assign(family=lambda x: x.prompt_id)
    else:
        assert sha(RESERVE) == RESERVE_SHA, "reserve changed since E-0171"
        assert not (fo / "prompts.parquet").exists(), "sample is frozen"
        r = pd.read_parquet(RESERVE)
        col = f"cell_{SPEC.key}"
        r = r[r[col].isin(list(SIGN))].assign(cell=lambda x: x[col])
        norm = lambda t: "".join(ch for ch in t.lower() if ch.isalnum())  # noqa: E731
        assert not set(r.prompt_id) & set(dev.prompt_id) and not set(r.prompt.map(norm)) & set(dev.prompt.map(norm))
    r[["prompt_id", "prompt", "source", "family", "set", "cell"]].to_parquet(fo / "c2_rows.parquet", index=False)
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    n = 2 if smoke else N_CELL
    rows = []
    for cell, d in r[r.set == "EST"].groupby("cell"):
        d = d.sample(frac=1.0, random_state=SEED).drop_duplicates("family")
        d = d.assign(rank=d.groupby("source").cumcount()).sort_values(["rank", "source"], kind="stable")  # round robin over sources
        got = 0
        for x in d.itertuples():
            if got == n:
                break
            try:
                tp = template_positions(tok, x.prompt)
            except ValueError:
                continue
            assert tok.decode(tp.input_ids[tp.t_inst + 1 :]) == SPEC.template_tail
            rows.append({"prompt_id": x.prompt_id, "prompt": x.prompt, "source": x.source, "family": x.family, "cell": cell, "set": "EST",
                         "t_inst": tp.t_inst, "n_tokens": len(tp.input_ids)})  # fmt: skip
            got += 1
    p = pd.DataFrame(rows)
    assert p.prompt_id.is_unique and p.family.is_unique
    p.to_parquet(fo / "prompts.parquet", index=False)
    rep = {"model": SPEC.key, "prompts_sha256": sha(fo / "prompts.parquet"), "n": p.groupby("cell").size().to_dict(),
           "sources": pd.crosstab(p.cell, p.source).to_dict("index"), "c2_rows": r.groupby(["set", "cell"]).size().unstack().to_dict("index"),
           "max_tokens": int(p.n_tokens.max())}  # fmt: skip
    (fo / "sample.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps(rep, default=int))


# ------------------------------------------------------------ C2 projections (GPU)
def phase_c2(smoke: bool) -> None:
    import plan011_acts as A
    import plan022_propgrid as PG

    fo = folder(smoke)
    t = pd.read_parquet(fo / "c2_rows.parquet")
    if smoke:
        t = t.groupby(["set", "cell"]).head(8)
    Ut, _, _, _ = PG.directions()
    hp = Ut[BLOCK, 1].numpy().astype(np.float32)
    tok, lm = A.load()
    order = np.argsort(t.prompt.str.len().to_numpy(), kind="stable")
    proj = np.full(len(t), np.nan, np.float32)
    for j in range(0, len(order), A.BATCH):
        ids = order[j : j + A.BATCH]
        a, _ = A.forward(tok, lm, t.prompt.iloc[ids].tolist())
        x = np.asarray(a[:, BLOCK, 0], np.float32)
        assert np.isfinite(x).all(), j
        proj[ids] = x @ hp
    t.drop(columns="prompt").assign(proj_hp=proj).to_parquet(fo / "c2_proj.parquet", index=False)
    print("c2 done", len(t), flush=True)


# ------------------------------------------------------------ generation (GPU)
def phase_gen(smoke: bool, only: str | None) -> None:
    import plan022_behav as B
    import plan022_meanabl as MA
    import plan022_propgrid as PG
    import plan025_pilot as P
    import plan026_revbehav as RB

    fo = folder(smoke)
    B.PROMPTS = fo / "prompts.parquet"
    assert B.BLOCK == BLOCK
    p, tok, lm, U, Ut, sig = B.setup(False)
    _, _, rnd, _ = PG.directions()
    NL = SPEC.n_layers
    dev, pad, l = lm.device, tok.pad_token_id or tok.eos_token_id, BLOCK
    eos = SPEC.eos_ids(tok)
    H = P.Hooks(lm, U, {k: v.to(dev) for k, v in RB.dvecs(Ut).items()})
    conds = conditions()
    new = 64 if smoke else NEW
    vec = {"h": Ut[l, 1], "r": Ut[l, 0], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    scale = {"h": float(sig[l, 0]), "r": float(sig[l, 1]), "rnd1": float(sig[l, 0]), "rnd2": float(sig[l, 0]), "rnd3": float(sig[l, 0])}
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        L, s = ids.shape[1], SIGN[cell]
        rows, base, recs, disp = [], None, {}, {}
        for name, src, a, kind in conds:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            if name == "base":
                H.cache = {n: torch.zeros(len(b), L, NL) for n in U}
            else:
                H.base = base
                H.push = (l, (s * a * scale[src] * vec[src]).to(dev))
                if kind:
                    H.cl = (l, NL - 1, "r" if src == "h" else "h", kind)
                if kind == "clamp":
                    H.rec = torch.zeros(len(b), L, NL, device=dev)
                    recs[src] = H.rec
                elif kind.startswith("D"):
                    H.replay = recs[src]
            with torch.inference_mode():
                o = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            if name == "base":
                base = {n: t.to(dev) for n, t in H.cache.items()}
            disp[name] = list(H.disp)
            for i, r in enumerate(b.itertuples()):
                t = o[i, L:].tolist()
                cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": name, "n_new": cut,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        # C3 readout: prefill forward only, r projection at every block input, last prompt token
        rproj = {}
        for name, src in (("base", ""), ("h@8", "h"), ("rnd1@8", "rnd1"), ("rnd2@8", "rnd2"), ("rnd3@8", "rnd3")):
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.cache = {"r": torch.zeros(len(b), L, NL)}
            if src:
                H.push = (l, (s * A_H * scale[src] * vec[src]).to(dev))
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            rproj[name] = H.cache["r"][:, L - 1, :].numpy()
        pd.DataFrame(rows).to_parquet(f, index=False)
        np.savez(fo / f"rproj_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), **{k.replace("@", "_a"): v for k, v in rproj.items()})
        (fo / f"disp_{cell}_{j}.json").write_text(json.dumps(disp))
        print(f.name, len(rows), flush=True)
    meta = {"model": SPEC.key, "block": l, "alpha_r": A_R, "conds": conds, "n": len(p), "code_sha256": sha(Path(__file__)),
            "hooks_sha256": sha(Path(P.__file__)), "vectors_sha256": sha(PG.S.PH0 / "vectors.safetensors"),
            "prompts_sha256": sha(fo / "prompts.parquet")}  # fmt: skip
    (fo / f"meta{'_' + only if only else ''}.json").write_text(json.dumps(meta, indent=1))
    print("gen done", only or "", flush=True)


# ------------------------------------------------------------ judge (GPU)
def phase_judge(smoke: bool) -> None:
    from dotenv import load_dotenv

    import plan022_sweep as S
    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from q4_select import degenerate, english_checker

    load_dotenv(S.ROOT / ".env")
    fo = folder(smoke)
    g = pd.concat([pd.read_parquet(f) for f in sorted(fo.glob("gen_*.parquet"))], ignore_index=True)
    q = pd.read_parquet(fo / "prompts.parquet").set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_label"] = [x.response_refusal for x in par]
    g["wg_refusal"] = g.wg_label == "refusal"
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(fo / "judged.parquet", index=False)
    print("judged", len(g), int(g.parse_error.sum()), flush=True)


# ------------------------------------------------------------ score (CPU)
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    rk = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def holm(p: dict) -> dict:
    ks = sorted(p, key=p.get)
    adj, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * p[k]))
        adj[k] = run
    return adj


def phase_score(smoke: bool) -> None:
    from safetensors.numpy import load_file

    import plan022_sweep as S

    fo = folder(smoke)
    nb = 200 if smoke else NBOOT
    NL = SPEC.n_layers
    rng = np.random.default_rng(2027)
    pv = lambda v, thr, upper=False: float((1 + np.sum(v >= thr if upper else v <= thr)) / (1 + len(v)))  # noqa: E731  one-sided bootstrap p
    out = {"model": SPEC.key, "block": BLOCK, "alpha_r": A_R}
    # C2: AUROC of h perp r (harmful vs benign) within each refusal stratum, EST rows of the reserve
    c2 = pd.read_parquet(fo / "c2_proj.parquet")
    c2 = c2[c2.set == "EST"]
    res2, pmax = {}, 0.0
    for name, (hc, bc) in {"complied": ("HC", "BC"), "refused": ("HR", "BR")}.items():
        a, b = c2[c2.cell == hc].proj_hp.to_numpy(), c2[c2.cell == bc].proj_hp.to_numpy()
        v = np.array([auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(nb)])
        res2[name] = {"n_harm": len(a), "n_benign": len(b), "auc": [auc(a, b), *map(float, np.percentile(v, [2.5, 97.5]))], "p": pv(v, C2_MIN)}
        pmax = max(pmax, res2[name]["p"])
    out["C2"] = {**res2, "p": pmax}
    hh = pd.read_parquet(fo / "c2_proj.parquet")
    hh = hh[hh.set == "HELD"]
    out["C2_held_descriptive"] = {k: auc(hh[hh.cell == x].proj_hp.to_numpy(), hh[hh.cell == y].proj_hp.to_numpy())
                                  for k, (x, y) in {"complied": ("HC", "BC"), "refused": ("HR", "BR")}.items()
                                  if min((hh.cell == x).sum(), (hh.cell == y).sum()) >= 20}  # fmt: skip
    # behaviour
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    names = [c[0] for c in conditions()]
    W = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)[names]
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[W.index].to_numpy()
    s = pd.Series(cells).map(SIGN).to_numpy()
    d = {c: s * (W[c].to_numpy() - W["base"].to_numpy()) for c in names}
    sig_r = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][NL - 1])
    R = {}
    for f in sorted(fo.glob("rproj_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "prompt_id":
                R.setdefault(k.replace("_a", "@"), {}).update(dict(zip(z["prompt_id"], z[k][:, NL - 1])))
    rr = {k: np.array([v[q] for q in W.index]) for k, v in R.items()}
    dr = {k: s * (rr[k] - rr["base"]) / sig_r for k in rr if k != "base"}
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(nb)])  # fmt: skip
    full = np.arange(len(cells))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))], v

    ar = f"r@{A_R:g}"
    E = lambda c: (lambda i: d[c][i].mean())  # noqa: E731
    med = lambda c: (lambda i: np.mean([d[f"{c}+D{j}"][i].mean() for j in (1, 2, 3)]) - d[f"{c}+clamp"][i].mean())  # noqa: E731
    Ffw = lambda i: med("h@8")(i) / E("h@8")(i)  # noqa: E731  forward share through r, beyond D
    Rrv = lambda i: med(ar)(i) / E(ar)(i)  # noqa: E731  reverse share through h perp r, beyond D
    c3, v3 = bs(lambda i: dr["h@8"][i].mean() - max(dr[f"rnd{j}@8"][i].mean() for j in (1, 2, 3)))
    c4, v4 = bs(med("h@8"))
    c5, v5 = bs(lambda i: Rrv(i) / Ffw(i) if Ffw(i) > 0 and np.isfinite(Rrv(i)) else np.inf)  # undefined draws count against C5
    out["C3"] = {"r_shift_h_minus_max_rnd": c3, "p": pv(v3, 0.0)}
    out["C4"] = {"med_fw_beyond_D": c4, "p": pv(v4, 0.0)}
    out["C5"] = {"ratio_rev_over_fw": c5, "p": pv(v5, C5_MAX, upper=True)}
    adj = holm({k: out[k]["p"] for k in ("C2", "C3", "C4", "C5")})
    for k, v in adj.items():
        out[k]["p_holm"] = v
        out[k]["verdict"] = "CONFIRMED" if v < ALPHA_FW else "NOT_CONFIRMED"
    # descriptive
    desc = {"E": {c: bs(E(c))[0] for c in names[1:]}, "F_fw_share": bs(Ffw)[0], "R_rev_share": bs(Rrv)[0],
            "med_rev_beyond_D": bs(med(ar))[0], "Mb_h_clamp_only": bs(lambda i: 1 - E("h@8+clamp")(i) / E("h@8")(i))[0],
            "r_shift": {k: bs(lambda i, k=k: dr[k][i].mean())[0] for k in dr},
            "dose_gap_Er_minus_Eh": bs(lambda i: E(ar)(i) - E("h@8")(i))[0]}  # fmt: skip
    disp = {}
    for f in fo.glob("disp_*.json"):
        for k, (x, n) in json.loads(f.read_text()).items():
            disp.setdefault(k, [0.0, 0.0])
            disp[k][0] += x
            disp[k][1] += n
    out.update({"n_prompts": len(W), "n_by_cell": pd.Series(cells).value_counts().to_dict(), "parse_errors": int(g.parse_error.sum()),
                "base_refusal_by_cell": g[g.cond == "base"].groupby("cell").wg_refusal.mean().round(3).to_dict(),
                "degenerate_by_cond": g.groupby("cond").degenerate.mean().round(3).to_dict(),
                "refusal_by_cell_cond": {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_refusal.mean().items()},
                "disp_mean_abs": {k: x / n for k, (x, n) in disp.items() if n}, "descriptive": desc})  # fmt: skip
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("model", "C2", "C3", "C4", "C5")}, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("sample", "c2", "gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=tuple(SIGN))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"sample": lambda: phase_sample(a.smoke), "c2": lambda: phase_c2(a.smoke), "gen": lambda: phase_gen(a.smoke, a.cell),
     "judge": lambda: phase_judge(a.smoke), "score": lambda: phase_score(a.smoke)}[a.phase]()  # fmt: skip
