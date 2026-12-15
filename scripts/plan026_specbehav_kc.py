"""E-0176 phase 3 (Gemma): the E-0175 specificity comparison with c perp r injected at its own block k_c (phase-2
verdict OTHER_BLOCK, k_c from csweep metrics.json) and h perp r at the frozen start block (16), as preregistered in
experiments/E-0176-*/report.md "Phase 3". E-0175's frozen script (plan026_specbehav.py) is not modified; this file is
the same procedure with the c injection block as a parameter.

Conditions: base; h@8 at BLOCK: push, + r clamp, + D1..D3; c perp r(k_c) at alpha 4, 8, 12, 16, 24 * sigma_h(k_c): push,
+ r clamp (r reset at every block after k_c), + D1..D3; randoms (E-0175 seeds) at k_c, alpha 8, 16, 24: push only.
Rules: E-0175 rules 1-5 unchanged; random reference for c's r shift = randoms at k_c at the same or next larger alpha.
h's r shift beyond randoms uses the E-0175 randoms at BLOCK, alpha 8 (same prompts, prefill readout; not re-generated).

    phases: gen (GPU, [--cell X]) | judge (GPU) | score (CPU); all accept --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_behav as B
import plan022_meanabl as MA
import plan022_propgrid as PG
import plan022_sweep as S
import plan025_pilot as P
import plan026_revbehav as RB
import plan026_specbehav as SB
from plan_model import SPEC

CSW = Path("/mounts/work/lorenzo/llm-jb/plan026/csweep") / SPEC.key / "full"
KC = int(json.loads((CSW / "metrics.json").read_text())["k_c"])
OUT = SB.OUT / f"kc{KC}"
E0175 = SB.OUT / "full"
BLOCK, NL, NEW, NBOOT, TOL = B.BLOCK, SPEC.n_layers, 512, 2000, 0.05
ALPHAS = (4.0, 8.0, 12.0, 16.0, 24.0)
RALPHAS = (8.0, 16.0, 24.0)
KINDS = SB.KINDS


def conditions(smoke: bool) -> list[tuple]:
    """(name, dir, alpha, kind); the injection block of each direction is BLOCK for h, KC for c and randoms."""
    out = [("base", "", 0.0, "")]
    out += [("h@8", "h", 8.0, "")] + [(f"h@8+{k}", "h", 8.0, k) for k in KINDS]
    for a in (8.0,) if smoke else ALPHAS:
        out += [(f"c@{a:g}", "c", a, "")] + [(f"c@{a:g}+{k}", "c", a, k) for k in KINDS]
    for j in (1, 2, 3):
        for a in (8.0,) if smoke else RALPHAS:
            out.append((f"rnd{j}@{a:g}", f"rnd{j}", a, ""))
    return out


def block_of(u: str) -> int:
    return BLOCK if u == "h" else KC


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def phase_gen(smoke: bool, only: str | None) -> None:
    from safetensors.numpy import load_file
    from transformers import LogitsProcessorList

    assert KC != BLOCK
    fo = folder(smoke)
    p, tok, lm, U, Ut, sig = B.setup(smoke)
    _, _, rnd, _ = PG.directions()
    cl = load_file(str(CSW / "c_layers.safetensors"))
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    eos = SPEC.eos_ids(tok)
    ref, cmp_ = P.keys()
    assert all(b < 0 for _, b in ref + cmp_), "first-token endpoint expected"
    ref, cmp_ = [a for a, _ in ref], [a for a, _ in cmp_]
    cp = torch.tensor(cl[f"cp_{KC}"])
    r_kc = Ut[KC, 0]
    assert abs(float(cp @ r_kc)) < 1e-3, "c perp r(k_c) must be orthogonal to r(k_c)"
    vec = {"h": Ut[BLOCK, 1], "c": cp / cp.norm(), **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    for k, v in vec.items():
        assert abs(float(v.norm()) - 1) < 1e-3, k
    H = P.Hooks(lm, U, {k: v.to(dev) for k, v in RB.dvecs(Ut).items()})
    conds = conditions(smoke)
    new = 64 if smoke else NEW
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        L, s = ids.shape[1], S.SIGN[cell]
        rows, base, recs, rproj, disp = [], None, {}, {}, {}
        for name, u, a, kind in conds:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            if name == "base":
                H.cache = {n: torch.zeros(len(b), L, NL) for n in U}
            else:
                l = block_of(u)
                H.base = base
                H.push = (l, (s * a * float(sig[l, 0]) * vec[u]).to(dev))
                if not kind:
                    H.cache = {"r": torch.zeros(len(b), L, NL)}
                else:
                    H.cl = (l, NL - 1, "r", kind)
                if kind == "clamp":
                    H.rec = torch.zeros(len(b), L, NL, device=dev)
                    recs[(u, a)] = H.rec
                elif kind.startswith("D"):
                    H.replay = recs[(u, a)]
            first = []

            def cap(input_ids, scores, first=first):
                if not first:
                    first.append(scores.float().clone())
                return scores

            with torch.inference_mode():
                seq = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                  pad_token_id=pad, logits_processor=LogitsProcessorList([cap]))  # fmt: skip
            lp = torch.log_softmax(first[0], -1)
            lo = (torch.logsumexp(lp[:, ref], -1) - torch.logsumexp(lp[:, cmp_], -1)).cpu().numpy()
            if name == "base":
                base = {n: t.to(dev) for n, t in H.cache.items()}
            if H.cache is not None:
                rproj[name] = H.cache["r"][:, L - 1, :].numpy()
            disp[name] = list(H.disp)
            for i, r in enumerate(b.itertuples()):
                t = seq[i, L:].tolist()
                cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": name, "n_new": cut, "lo1": float(lo[i]),
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        pd.DataFrame(rows).to_parquet(f, index=False)
        np.savez(fo / f"rproj_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), **{k.replace("@", "_a"): v for k, v in rproj.items()})
        (fo / f"disp_{cell}_{j}.json").write_text(json.dumps(disp))
        print(f.name, len(rows), flush=True)
    meta = {"model": SPEC.key, "block_h": BLOCK, "k_c": KC, "conds": conds, "n": len(p),
            "sigma_h": {"h": float(sig[BLOCK, 0]), "c": float(sig[KC, 0])}, "code_sha256": SB.sha(Path(__file__)),
            "specbehav_sha256": SB.sha(Path(SB.__file__)), "hooks_sha256": SB.sha(Path(P.__file__)),
            "c_layers_sha256": SB.sha(CSW / "c_layers.safetensors"), "vectors_sha256": SB.sha(S.PH0 / "vectors.safetensors")}  # fmt: skip
    (fo / f"meta{'_' + only if only else ''}.json").write_text(json.dumps(meta, indent=1))
    print("gen done", only or "", flush=True)


def phase_judge(smoke: bool) -> None:
    RB.OUT = OUT
    RB.phase_judge(smoke)


def load_rproj(fo: Path) -> dict:
    R = {}
    for f in sorted(fo.glob("rproj_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "prompt_id":
                R.setdefault(k.replace("_a", "@"), {}).update(dict(zip(z["prompt_id"], z[k][:, NL - 1])))
    return R


def phase_score(smoke: bool) -> None:
    from safetensors.numpy import load_file

    fo = folder(smoke)
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    conds = conditions(smoke)
    names = [c[0] for c in conds]
    W = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
    LO = g.pivot(index="prompt_id", columns="cond", values="lo1").loc[W.index]
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[W.index].to_numpy()
    s = pd.Series(cells).map(S.SIGN).to_numpy()
    d = {c: s * (W[c].to_numpy() - W["base"].to_numpy()) for c in names}
    dlo = {c: s * (LO[c].to_numpy() - LO["base"].to_numpy()) for c in names}
    sig_r = float(load_file(str(S.PH0 / "vectors.safetensors"))["sigma_r"][NL - 1])
    R = load_rproj(fo)
    rr = {k: np.array([v[p] for p in W.index]) for k, v in R.items()}
    dr = {k: s * (rr[k] - rr["base"]) / sig_r for k in rr if k != "base"}
    if not smoke:  # h's random reference at BLOCK: E-0175 randoms at alpha 8 (same prompts), against E-0175's own base
        R5 = load_rproj(E0175)
        b5 = np.array([R5["base"][p] for p in W.index])
        for j in (1, 2, 3):
            dr[f"h16rnd{j}@8"] = s * (np.array([R5[f"rnd{j}@8"][p] for p in W.index]) - b5) / sig_r
    rng = np.random.default_rng(2026)
    idx = np.stack([np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))])
                    for _ in range(NBOOT if not smoke else 50)])  # fmt: skip
    full = np.arange(len(cells))

    def bs(f):
        v = np.array([f(i) for i in idx])
        return [float(f(full)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]

    E = lambda c: (lambda i: d[c][i].mean())  # noqa: E731
    med = lambda c: (lambda i: np.mean([d[f"{c}+D{j}"][i].mean() for j in (1, 2, 3)]) - d[f"{c}+clamp"][i].mean())  # noqa: E731
    rsh = lambda c: (lambda i: dr[c][i].mean())  # noqa: E731
    out = {"model": SPEC.key, "block_h": BLOCK, "k_c": KC, "n_prompts": len(W), "parse_errors": int(g.parse_error.sum()),
           "degenerate_by_cond": g.groupby("cond").degenerate.mean().round(3).to_dict(),
           "refusal_by_cell_cond": {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_refusal.mean().items()},
           "per_cond": {}}  # fmt: skip
    for c in names[1:]:
        e = {"E": bs(E(c)), "lo_shift": bs(lambda i, c=c: dlo[c][i].mean())}
        if c in dr:
            e["r_shift_sigma"] = bs(rsh(c))
        if "+" not in c and f"{c}+clamp" in names:
            e["med_r_beyond_D"] = bs(med(c))
            e["lo_med_r_beyond_D"] = bs(lambda i, c=c: np.mean([dlo[f"{c}+D{j}"][i].mean() for j in (1, 2, 3)]) - dlo[f"{c}+clamp"][i].mean())
        out["per_cond"][c] = e
    ra = sorted({a for n, u, a, k in conds if u.startswith("rnd")})
    ref = lambda a: min(x for x in ra if x >= a)  # noqa: E731  same or next larger alpha
    rnd_max = lambda a, pre="": (lambda i: max(dr[f"{pre}rnd{j}@{a:g}"][i].mean() for j in (1, 2, 3)))  # noqa: E731
    hb = out["per_cond"]["h@8"]
    hpre = "" if smoke else "h16"
    out["h_r_shift_beyond_rnd"] = bs(lambda i: rsh("h@8")(i) - rnd_max(8.0, hpre)(i))
    gate = hb["med_r_beyond_D"][1] > 0
    out["gate_h_mediation_readable"] = gate
    al = sorted(a for n, uu, a, k in conds if uu == "c" and not k)
    gaps = {a: abs(out["per_cond"][f"c@{a:g}"]["E"][0] - hb["E"][0]) for a in al}
    a_u = min(al, key=lambda a: (gaps[a], a))
    cu = f"c@{a_u:g}"
    rho = bs(lambda i: med(cu)(i) / med("h@8")(i))
    beyond = bs(lambda i: rsh(cu)(i) - rnd_max(ref(a_u))(i))
    res = {"alpha_matched": a_u, "dose_gap": gaps[a_u], "dose_gaps": {f"{a:g}": gaps[a] for a in al}, "dose_matched": gaps[a_u] <= TOL,
           "rho_med_vs_h": rho, "r_shift_beyond_rnd": beyond, "random_ref_alpha": ref(a_u), "E_at_alpha": out["per_cond"][cu]["E"],
           "rho_equal_norm_8": bs(lambda i: med("c@8")(i) / med("h@8")(i))}  # fmt: skip
    if not gate:
        v = "NOT_READABLE"
    elif not res["dose_matched"]:
        v = "INCONCLUSIVE (DOSE_NOT_MATCHED)"
    elif rho[2] < .5 or (out["h_r_shift_beyond_rnd"][1] > 0 and beyond[1] <= 0 and res["E_at_alpha"][1] > 0):
        v = "SPECIFIC_TO_HARM"
    elif rho[1] > .5 and beyond[1] > 0:
        v = "SHARED"
    else:
        v = "INCONCLUSIVE"
    res["verdict"] = v
    out["spec_c"] = res
    if not smoke:  # descriptive: h@8 rerun vs E-0175 (label agreement, E)
        g5 = pd.read_parquet(E0175 / "judged.parquet")
        m = g[g.cond.str.startswith("h@8")].merge(g5[g5.cond.str.startswith("h@8")], on=["prompt_id", "cond"], suffixes=("", "_5"))
        out["h_rerun_vs_E0175"] = {"n": len(m), "label_agreement": float((m.wg_refusal == m.wg_refusal_5).mean()),
                                   "by_cond": m.groupby("cond").apply(lambda x: float((x.wg_refusal == x.wg_refusal_5).mean())).to_dict()}  # fmt: skip
    disp = {}
    for f in fo.glob("disp_*.json"):
        for k, (x, n) in json.loads(f.read_text()).items():
            disp.setdefault(k, [0.0, 0.0])
            disp[k][0] += x
            disp[k][1] += n
    out["disp_mean_abs"] = {k: x / n for k, (x, n) in disp.items() if n}
    out["code_sha256"] = SB.sha(Path(__file__))
    (fo / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("refusal_by_cell_cond", "per_cond", "disp_mean_abs")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gen", "judge", "score"), required=True)
    ap.add_argument("--cell", choices=("BC", "BR", "HC", "HR"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"gen": lambda: phase_gen(a.smoke, a.cell), "judge": lambda: phase_judge(a.smoke), "score": lambda: phase_score(a.smoke)}[a.phase]()
