"""PLAN-022 / E-0167: necessity of h perp r and r by position-wise mean ablation, three models (LLMJB_MODEL).

Endpoint: Llama two-token keys (E-0165), Gemma/Qwen first-token sets (E-0163); exact, as E-0164/E-0166. For each start block
l and u in {h, r, N1, N2}: at the input of every block k >= l the projection on u(k) of every real token is set to its
mean over the 400 S1 prompts (per position from the end j < J, pooled for j >= J), via the E-0164/E-0166 clamp hook.
Means come from one unsteered pass (phase means). Rules: experiments/E-0167-*/report.md.

    phases: means (GPU) | gen (GPU, [--cell X]) | merge | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_mednec as M
import plan022_mednec2 as M2
import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/meanabl") / SPEC.key
NL, NBOOT, MIN_A, RUN = SPEC.n_layers, 2000, 0.5, 3
U_NAMES = ("h", "r", "N1", "N2")


def endpoint() -> tuple[list, list, Path]:
    """Refusal / compliance keys (t1, t2 or -1) and the metrics file they come from."""
    if SPEC.key.startswith("llama"):
        ref, comp = M2.keys()
        return ref, comp, M2.LODDS2
    lod = json.loads(M.LODDS.read_text())
    assert lod["PASS"], "E-0163 validation failed for this model"
    return [(int(t), -1) for t in lod["ref_tokens"]], [(int(t), -1) for t in lod["comp_tokens"]], M.LODDS


def conditions(adm: list[int], smoke: bool) -> list[tuple]:
    ls = [k for k in adm if k < max(adm)]
    ls = ls[:2] if smoke else ls
    return [("base", -1, "")] + [(f"mabl_{u}", l, "") for l in ls for u in U_NAMES]


def setup(smoke: bool):
    from transformers import AutoTokenizer

    ref, comp, src = endpoint()
    A2 = sorted({a for a, b in ref + comp if b >= 0})
    runs = A2 if A2 else [None]
    p = pd.read_parquet(S.OUT / "prompts.parquet")
    p = p[p.set == "S1"]
    if smoke:
        p = p.groupby("cell").head(2)
    p = p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    Ut, _, _, _ = PG.directions()
    g, nz = torch.Generator(), []
    for s in M.NSEEDS:
        g.manual_seed(s)
        z = torch.randn(Ut.shape[-1], generator=g)
        nz.append(z / z.norm())
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev = lm.device
    U = {"r": Ut[:, 0].to(dev), "h": Ut[:, 1].to(dev), "N1": nz[0].expand(NL, -1).to(dev), "N2": nz[1].expand(NL, -1).to(dev)}
    return ref, comp, src, runs, p, tok, lm, U


def batches(p, tok, dev, runs, only=None):
    from llm_jb.data.positions import template_positions

    pad = tok.pad_token_id or tok.eos_token_id
    for cell, sub in p.groupby("cell", sort=True):
        if only and cell != only:
            continue
        for j in range(0, len(sub), S.BATCH):
            b = sub.iloc[j : j + S.BATCH]
            seqs = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, seqs))
            pads = [L - len(x) for x in seqs]
            inp = torch.tensor([[pad] * a + x for a, x in zip(pads, seqs)], device=dev)
            att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, seqs)], device=dev)
            one = torch.ones_like(att[:, :1])
            X = {a: (torch.cat([inp, a * one], 1) if a is not None else inp, torch.cat([att, one], 1) if a is not None else att)
                 for a in runs}  # fmt: skip
            pm = torch.cat([att, 0 * one], 1).float() if runs[0] is not None else att.float()
            yield cell, j, b, X, pm, seqs


def phase_means(smoke: bool) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    _, _, _, runs, p, tok, lm, U = setup(smoke)
    H = M2.Hooks2(lm, U)
    J = None
    sums = {}
    for cell, j, b, X, pm, seqs in batches(p, tok, lm.device, runs):
        Jb = min(map(len, seqs)) + (1 if runs[0] is not None else 0)
        J = Jb if J is None else min(J, Jb)
    for cell, j, b, X, pm, seqs in batches(p, tok, lm.device, runs):
        for a in runs:
            ids, att = X[a]
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.cache = {n: torch.zeros(len(b), ids.shape[1], NL) for n in U}
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False,
                   logits_to_keep=1)  # fmt: skip
            Ls = ids.shape[1]
            am = att.bool().cpu()
            for n, c in H.cache.items():  # c [B, Ls, NL]; position from end j = Ls - 1 - pos (left padding)
                s = sums.setdefault((a, n), [torch.zeros(J + 1, NL, dtype=torch.float64), torch.zeros(J + 1, dtype=torch.float64)])
                for jj in range(Ls):
                    idx = min(jj, J)
                    col = am[:, Ls - 1 - jj]
                    if col.any():
                        s[0][idx] += c[col, Ls - 1 - jj].double().sum(0)
                        s[1][idx] += col.sum()
        print("means", cell, j, flush=True)
    mu = {f"{a}|{n}": (v[0] / v[1][:, None]).float() for (a, n), v in sums.items()}
    torch.save({"J": J, "mu": mu}, folder / "means.pt")
    print("means done J", J, flush=True)


def target(mu: torch.Tensor, att: torch.Tensor, J: int) -> torch.Tensor:
    """[B, Ls, NL] mean projection by position from the end (pads get the tail mean; masked anyway)."""
    Ls = att.shape[1]
    jj = torch.arange(Ls - 1, -1, -1).clamp_max(J)
    return mu[jj].unsqueeze(0).expand(att.shape[0], -1, -1)


def phase_gen(smoke: bool, only: str | None) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    ref, comp, src, runs, p, tok, lm, U = setup(smoke)
    mm = torch.load(folder / "means.pt")
    J, mu = mm["J"], mm["mu"]
    dev = lm.device
    H = M2.Hooks2(lm, U)
    conds = conditions(PG.admitted(), smoke)
    lo = np.full((len(conds), len(p)), np.nan)
    for cell, j, b, X, pm, seqs in batches(p, tok, dev, runs, only):
        tg = {a: {n: target(mu[f"{a}|{n}"], X[a][1], J).to(dev) for n in U} for a in runs}
        rows = b.index.to_numpy()
        for ci, (name, l, _) in enumerate(conds):
            lp1, lp2 = None, {}
            for a in runs:
                ids, att = X[a]
                H.reset()
                H.mask, H.pmask = att.float(), pm
                if name != "base":
                    u = name[5:]
                    H.base, H.cl = tg[a], (l - 1, u)  # clamp acts at blocks k > l - 1, i.e. k >= l
                with torch.inference_mode():
                    o = lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0),
                           use_cache=False, logits_to_keep=2 if a is not None else 1)  # fmt: skip
                lg = torch.log_softmax(o.logits.float(), -1)
                if lp1 is None:
                    lp1 = lg[:, 0] if a is not None else lg[:, -1]
                if a is not None:
                    lp2[a] = lg[:, 1]
            lo[ci, rows] = M2.lo_from(lp1, lp2, ref, comp).cpu().numpy()
        print(cell, j, flush=True)
    p[["prompt_id", "cell", "source"]].to_parquet(folder / "prompts.parquet", index=False)
    meta = {"model": SPEC.key, "admitted": PG.admitted(), "conds": conds, "n": len(p), "runs": runs, "J": J,
            "code_sha256": M.sha(Path(__file__)), "endpoint_metrics_sha256": M.sha(src),
            "vectors_sha256": M.sha(S.PH0 / "vectors.safetensors")}  # fmt: skip
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    np.save(folder / (f"lo_{only}.npy" if only else "lo.npy"), lo)
    print("gen done", only or "", flush=True)


def merge(smoke: bool) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    M2.OUT = OUT
    M2.merge(smoke)


def verdict(t: pd.DataFrame) -> str:
    ok = ((t.A_lo > 0) & (t.A >= MIN_A)).to_numpy()
    best = cur = 0
    for x in ok:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    if best >= RUN:
        return "NECESSARY"
    return "NOT_NECESSARY" if (t.A_hi < MIN_A).all() else "INCONCLUSIVE"


def phase_score(smoke: bool) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    lo = np.load(folder / "lo.npy")
    p = pd.read_parquet(folder / "prompts.parquet")
    conds = [tuple(c) for c in json.loads((folder / "meta.json").read_text())["conds"]]
    ci = {(c[0], c[1]): i for i, c in enumerate(conds)}
    cells = p.cell.to_numpy()
    d = p.cell.map(S.SIGN).to_numpy() * (lo - lo[0])
    rng = np.random.default_rng(22)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    refused = np.isin(cells, ["HR", "BR"])
    rows = []
    for l in sorted({c[1] for c in conds if c[1] >= 0}):
        n1, n2 = d[ci[("mabl_N1", l)]], d[ci[("mabl_N2", l)]]
        for u in ("h", "r"):
            a = d[ci[(f"mabl_{u}", l)]]
            f = lambda i: a[i][refused[i]].mean() - max(n1[i][refused[i]].mean(), n2[i][refused[i]].mean())  # noqa: E731
            v = np.array([f(i) for i in idx])
            r = {"src": u, "l": l, "A": f(np.arange(len(p))), "A_lo": np.percentile(v, 2.5), "A_hi": np.percentile(v, 97.5),
                 "dlo_complied": float(a[~refused].mean())}  # fmt: skip
            for c in ("BC", "HC", "HR", "BR"):
                r[f"raw_{c}"] = float((lo[ci[(f"mabl_{u}", l)]] - lo[0])[cells == c].mean())
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(folder / "table.csv", index=False)
    out = {"model": SPEC.key}
    for u in ("h", "r"):
        tu = t[t.src == u].sort_values("l")
        out[f"NEC_{u}"] = verdict(tu)
        ok = ((tu.A_lo > 0) & (tu.A >= MIN_A)).to_numpy()
        out[f"blocks_qualifying_{u}"] = tu.l[ok].tolist()
    (folder / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("means", "gen", "merge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"means": lambda: phase_means(a.smoke), "gen": lambda: phase_gen(a.smoke, a.cell), "merge": lambda: merge(a.smoke),
     "score": lambda: phase_score(a.smoke)}[a.phase]()  # fmt: skip
