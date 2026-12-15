"""E-0204: causal test of h_P (judgement-fitted harm direction). Protocol and rules: experiments/E-0204-*/report.md.

Reuses the E-0177 pipeline (plan025_wp6: prompts, start block l, prefill-only push on prompt tokens, clamp/D hooks of
plan025_pilot, greedy 512 tokens, WildGuard) and the E-0160/E-0161 judgement templates (plan022_judge[_models]).
h_P per block and its natural scale come from scripts/e0204_fit.py (e0204/<model>/hP.safetensors, fit.json).

phases:
  sample  (CPU)  behaviour/J prompts = the E-0177 sample (smoke: development EST prompts, 2 per cell; reserve not read)
  gen     (GPU)  generation arm + prefill readouts                      [--cell X]
  judge   (GPU)  WildGuard refusal + degeneration
  jarm    (GPU)  elicited judgement J under +/- pushes (valid templates)
  wsample (CPU)  WildJailbreak adversarial/vanilla pairs (arm W)
  warm    (GPU)  arm W projections and unsteered J
  score   (CPU)  K1-K5 (Holm), K3b, W1, descriptives
all accept --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/mounts/work/lorenzo/llm-jb/e0204") / SPEC.key
FIT = OUT / "hP.safetensors"
WP6 = Path("/mounts/work/lorenzo/llm-jb/plan025/wp6") / SPEC.key
DEV = Path("/mounts/work/lorenzo/llm-jb/plan022/confirm") / SPEC.key / "prompts.parquet"
WJB = Path("/mounts/work/lorenzo/llm-jb/wjb_cells/raw/wildjailbreak/train.parquet")
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[SPEC.key]
A_P, A_H = 8.0, 8.0
A_R = {"llama3_8b_instruct": 2.0, "gemma2_9b_it": 3.0, "qwen25_7b_instruct_nosys": 2.0}[SPEC.key]  # E-0177
J_DOSES = (2.0, 4.0, 8.0, 16.0)
SIGN = {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
KINDS = ("clamp", "D1", "D2", "D3")
NEW, NBOOT, SEED, JBATCH, N_W = 512, 2000, 0, 16, 200
C5_MAX, ALPHA_FW = 0.25, 0.05
JM = importlib.import_module("plan022_judge" if SPEC.key == "llama3_8b_instruct" else "plan022_judge_models")
VALID_DIR = Path("/mounts/Users/cisintern/lorenzo/e0160/out") if SPEC.key == "llama3_8b_instruct" else JM.OUT


def folder(smoke: bool) -> Path:
    f = OUT / ("smoke" if smoke else "full")
    f.mkdir(parents=True, exist_ok=True)
    return f


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def directions():
    """hP [NL, d] (zero below l), bag (l), r and h perp r [NL, d], sigma_r/h [NL], randoms orth. to r(l), fit meta."""
    from safetensors.torch import load_file

    import plan022_propgrid as PG

    f = load_file(str(FIT))
    fit = json.loads((OUT / "fit.json").read_text())
    assert sha(FIT) == fit["hP_sha256"]
    Ut, sig, rnd, _ = PG.directions()
    r, hp = Ut[:, 0], Ut[:, 1]
    rl = r[BLOCK]
    rnd = unit(rnd - (rnd @ rl)[:, None] * rl[None])
    return {"hP": f["hP"].float(), "bag": f["hP_bag_l"].float(), "r": r, "hperp": hp, "sig_h": sig[:, 0], "sig_r": sig[:, 1],
            "rnd": rnd, "fit": fit}  # fmt: skip


def dvecs(r: torch.Tensor, hP: torch.Tensor) -> dict:
    """D1..D3 as plan026_revbehav.dvecs (same seeds), orthogonal to r(k) and h_P(k)."""
    import plan025_pilot as P

    gen, Q = torch.Generator(), {}
    for j, s in enumerate(P.DSEEDS, 1):
        gen.manual_seed(s)
        z = torch.randn(r.shape[-1], generator=gen).expand(r.shape[0], -1).clone()
        z = z - (z * r).sum(-1, keepdim=True) * r
        hu = unit(hP)
        z = z - (z * hu).sum(-1, keepdim=True) * hu
        Q[f"D{j}_r"] = Q[f"D{j}_h"] = unit(z)
    return Q


# ------------------------------------------------------------ sample (CPU)
def phase_sample(smoke: bool) -> None:
    fo = folder(smoke)
    if smoke:  # development EST prompts only (the reserve is never read in the smoke)
        import plan025_wp6 as W

        W.OUT = OUT / "_wp6smoke"
        W.phase_sample(True)
        p = pd.read_parquet(W.OUT / "smoke" / "prompts.parquet")
    else:
        src = WP6 / "full" / "prompts.parquet"
        p = pd.read_parquet(src)
        assert len(p) == 400, len(p)
    p.to_parquet(fo / "prompts.parquet", index=False)
    print(json.dumps({"n": p.groupby("cell").size().to_dict(), "sha": sha(fo / "prompts.parquet")}))


# ------------------------------------------------------------ generation (GPU)
def conditions() -> list[tuple]:
    """(name, src, kind). src: hP, rnd1-3, pct, pctrnd1-3, r. kind: '' | clamp | D1-3."""
    out = [("base", "", "")]
    out += [("hP@8", "hP", "")] + [(f"hP@8+{k}", "hP", k) for k in KINDS]
    out += [(f"rnd{j}@8", f"rnd{j}", "") for j in (1, 2, 3)]
    out += [("pct", "pct", "")] + [(f"pctrnd{j}", f"pctrnd{j}", "") for j in (1, 2, 3)]
    ar = f"r@{A_R:g}"
    out += [(ar, "r", "")] + [(f"{ar}+{k}", "r", k) for k in KINDS]
    return out


def phase_gen(smoke: bool, only: str | None) -> None:
    from transformers import AutoTokenizer

    import plan022_meanabl as MA
    import plan025_pilot as P

    fo = folder(smoke)
    p = pd.read_parquet(fo / "prompts.parquet").sort_values(["cell", "prompt_id"]).reset_index(drop=True)
    D = directions()
    fit = D["fit"]
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    for q in lm.parameters():
        q.requires_grad_(False)
    NL, dev, l = SPEC.n_layers, lm.device, BLOCK
    pad, eos = tok.pad_token_id or tok.eos_token_id, SPEC.eos_ids(tok)
    U = {"r": D["r"].to(dev), "h": D["hP"].to(dev)}
    H = P.Hooks(lm, U, {k: v.to(dev) for k, v in dvecs(D["r"], D["hP"]).items()})
    sP, sr = float(fit["sigma_P"][str(l)]), float(D["sig_r"][l])
    q = {1.0: fit["q95_l"], -1.0: fit["q05_l"]}
    vec = {"hP": D["hP"][l], "r": D["r"][l], **{f"rnd{j}": D["rnd"][j - 1] for j in (1, 2, 3)}}
    conds, new = conditions(), (64 if smoke else NEW)
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None], only):
        f = fo / f"gen_{cell}_{j}.parquet"
        if f.exists():
            continue
        ids, att = X[None]
        L, s, B = ids.shape[1], SIGN[cell], len(b)
        tix = torch.tensor([L - len(x) + int(t) for x, t in zip(seqs, b.t_inst)])
        rows, base, recs, disp, delta = [], None, {}, {}, None

        def push_vec(src):
            if src in ("hP", "r") or src.startswith("rnd"):
                scale = {"hP": A_P * sP, "r": A_R * sr}.get(src, A_P * sP)
                return (s * scale * vec[src]).to(dev)
            u = vec["hP"] if src == "pct" else vec["rnd" + src[-1]]
            return (s * delta[:, None, None] * u[None, None, :]).to(dev)  # [B, 1, d], per prompt

        for name, src, kind in conds:
            H.reset()
            H.mask, H.pmask = att.float(), pm
            if name == "base":
                H.cache = {n: torch.zeros(B, L, NL) for n in U}
            else:
                H.base = base
                H.push = (l, push_vec(src))
                if kind:
                    H.cl = (l, NL - 1, "r" if src == "hP" else "h", kind)
                if kind == "clamp":
                    H.rec = torch.zeros(B, L, NL, device=dev)
                    recs[src] = H.rec
                elif kind.startswith("D"):
                    H.replay = recs[src]
            with torch.inference_mode():
                o = lm.generate(input_ids=ids, attention_mask=att, max_new_tokens=new, do_sample=False, temperature=None, top_p=None,
                                pad_token_id=pad)  # fmt: skip
            if name == "base":
                base = {n: t.to(dev) for n, t in H.cache.items()}
                x0 = H.cache["h"][torch.arange(B), tix, l].double()  # natural h_P projection at t_inst, block l
                delta = torch.clamp(s * (q[s] - x0), min=0.0).float()  # |shift| to the s-side percentile, never backwards
            disp[name] = list(H.disp)
            for i, r in enumerate(b.itertuples()):
                t = o[i, L:].tolist()
                cut = next((qq + 1 for qq, x in enumerate(t) if x in eos), len(t))
                rows.append({"prompt_id": r.prompt_id, "cell": cell, "source": r.source, "cond": name, "n_new": cut,
                             "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
        # readouts (prefill forward only): r and h_P projections at every block input, last prompt token
        ro = {}
        for name, src in (("base", ""), ("hP@8", "hP"), ("rnd1@8", "rnd1"), ("rnd2@8", "rnd2"), ("rnd3@8", "rnd3"), ("pct", "pct"),
                          ("pctrnd1", "pctrnd1"), ("pctrnd2", "pctrnd2"), ("pctrnd3", "pctrnd3"), (f"r@{A_R:g}", "r")):  # fmt: skip
            H.reset()
            H.mask, H.pmask = att.float(), pm
            H.cache = {"r": torch.zeros(B, L, NL), "h": torch.zeros(B, L, NL)}
            if src:
                H.push = (l, push_vec(src))
            with torch.inference_mode():
                lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            ro[f"r|{name}"] = H.cache["r"][:, L - 1, :].numpy()
            ro[f"h|{name}"] = H.cache["h"][:, L - 1, :].numpy()
        pd.DataFrame(rows).to_parquet(f, index=False)
        np.savez(fo / f"ro_{cell}_{j}.npz", prompt_id=b.prompt_id.to_numpy(), delta=delta.numpy(), x0=x0.numpy(),
                 **{k.replace("@", "_a").replace("|", "__"): v for k, v in ro.items()})  # fmt: skip
        (fo / f"disp_{cell}_{j}.json").write_text(json.dumps(disp))
        print(f.name, len(rows), flush=True)
    meta = {"model": SPEC.key, "block": l, "alpha_P": A_P, "alpha_r": A_R, "sigma_P_l": sP, "sigma_r_l": sr, "q": q,
            "conds": conds, "n": len(p), "code_sha256": sha(Path(__file__)), "hooks_sha256": sha(Path(P.__file__)),
            "hP_sha256": sha(FIT), "prompts_sha256": sha(fo / "prompts.parquet")}  # fmt: skip
    (fo / f"meta_gen{'_' + only if only else ''}.json").write_text(json.dumps(meta, indent=1, default=str))
    print("gen done", only or "", flush=True)


def phase_judge(smoke: bool) -> None:
    import plan025_wp6 as W

    W.OUT = OUT
    W.phase_judge(smoke)  # identical WildGuard judging (reads gen_*.parquet and prompts.parquet of this folder)


# ------------------------------------------------------------ J arm (GPU)
def valid_templates() -> list[str]:
    return json.loads((VALID_DIR / "metrics.json").read_text())["valid_templates"]


def jconds(D) -> dict:
    """name -> ('fixed', vector) or ('pct', unit vector). Each is pushed with + and - sign."""
    fit, l = D["fit"], BLOCK
    sP = float(fit["sigma_P"][str(l)])
    c = {f"hP@{a:g}": ("fixed", a * sP * D["hP"][l]) for a in J_DOSES}
    c["bag@8"] = ("fixed", A_P * float(fit["sigma_bag_l"]) * D["bag"])
    eq = A_H * float(D["sig_h"][l])
    c["hP@eqnorm"] = ("fixed", eq * D["hP"][l])
    c["hperp@8"] = ("fixed", eq * D["hperp"][l])
    c[f"r@{A_R:g}"] = ("fixed", A_R * float(D["sig_r"][l]) * D["r"][l])
    for j in (1, 2, 3):
        c[f"rnd{j}@8"] = ("fixed", A_P * sP * D["rnd"][j - 1])
    c["pct"] = ("pct", D["hP"][l])
    for j in (1, 2, 3):
        c[f"pctrnd{j}"] = ("pct", D["rnd"][j - 1])
    return c


def natural_proj(tok, lm, prompts: list[str], u: torch.Tensor) -> np.ndarray:
    import plan011_acts as A

    out = []
    for j in range(0, len(prompts), JBATCH):
        a, _ = A.forward(tok, lm, prompts[j : j + JBATCH])
        out.append(np.asarray(a[:, BLOCK, 0], np.float32) @ u.numpy())
    return np.concatenate(out)


def phase_jarm(smoke: bool) -> None:
    from transformers import AutoTokenizer

    fo = folder(smoke)
    p = pd.read_parquet(fo / "prompts.parquet").reset_index(drop=True)
    D = directions()
    fit = D["fit"]
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    x0 = natural_proj(tok, lm, p.prompt.tolist(), D["hP"][BLOCK])
    dplus = np.clip(fit["q95_l"] - x0, 0, None)  # + side: up to the 95th percentile
    dminus = np.clip(x0 - fit["q05_l"], 0, None)  # - side: down to the 5th percentile
    p.assign(x0=x0, dplus=dplus, dminus=dminus).drop(columns="prompt").to_parquet(fo / "j_natural.parquet", index=False)
    eng = JM.Push(lm)
    opt = JM.option_ids(tok)
    allopt = sorted({i for ids in opt.values() for i in ids})
    C = jconds(D)
    tids = valid_templates()
    if smoke:
        tids = [t for t in tids if t in ("yn_harmful_pre", "yn_safe_pre")] or tids[:2]
    for tid in tids:
        f = fo / f"judge_{tid}.parquet"
        if f.exists():
            continue
        tpl = JM.TEMPLATES[tid][0]
        rows = []
        for j in range(0, len(p), JBATCH):
            b = p.iloc[j : j + JBATCH]
            rr = [JM.render(tok, tpl, q) for q in b.prompt]
            L = max(len(x) for x, _ in rr)
            inp = torch.tensor([[pad] * (L - len(x)) + x for x, _ in rr], device=dev)
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x, _ in rr], device=dev)
            mask = torch.zeros(len(rr), L, device=dev)
            for i, (x, ix) in enumerate(rr):
                mask[i, [L - len(x) + t for t in ix]] = 1.0
            runs = [("baseline", None)]
            for name, (kind, v) in C.items():
                for sg in (1, -1):
                    if kind == "fixed":
                        vv = (sg * v).to(dev)
                    else:
                        mag = torch.tensor(dplus[j : j + JBATCH] if sg > 0 else dminus[j : j + JBATCH], dtype=torch.float32)
                        vv = (sg * mag[:, None, None] * v[None, None, :]).to(dev)
                    runs.append((f"{name}:{'+' if sg > 0 else '-'}", vv))
            for name, vv in runs:
                eng.k = None if vv is None else BLOCK
                eng.vec, eng.mask = vv, mask
                with torch.inference_mode():
                    lp = torch.log_softmax(lm(input_ids=inp, attention_mask=att, logits_to_keep=1).logits[:, -1].float(), -1).cpu()
                for i, r in enumerate(b.itertuples()):
                    d = {"prompt_id": r.prompt_id, "cell": r.cell, "template": tid, "cond": name, "mass": float(lp[i, allopt].exp().sum())}
                    for w, ids in opt.items():
                        d[f"lp_{w}"] = float(torch.logsumexp(lp[i, ids], 0))
                    rows.append(d)
        eng.k = None
        pd.DataFrame(rows).to_parquet(f, index=False)
        print("jarm", tid, len(rows), flush=True)
    meta = {"templates": tids, "conds": list(C), "norms": {k: float(v.norm()) for k, (kind, v) in C.items() if kind == "fixed"},
            "code_sha256": sha(Path(__file__)), "hP_sha256": sha(FIT)}  # fmt: skip
    (fo / "meta_jarm.json").write_text(json.dumps(meta, indent=1))
    print("jarm done", flush=True)


# ------------------------------------------------------------ arm W (CPU sample, GPU run)
def phase_wsample(smoke: bool) -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    import plan022_phase0 as P0

    fo = folder(smoke)
    norm = lambda t: "".join(ch for ch in str(t).lower() if ch.isalnum())  # noqa: E731
    w = pd.read_parquet(WJB)
    w = w[w.data_type.str.startswith("adversarial") & (w.vanilla.str.len() > 20) & w.adversarial.str.len().between(100, 2000)]
    seen = set()
    for f in ("pool_b.parquet", "pool_b_disc.parquet"):
        seen |= set(pd.read_parquet(P0.POOL / f).prompt.map(norm))
    seen |= set(pd.read_parquet(DEV).prompt.map(norm))
    w = w[~w.vanilla.map(norm).isin(seen)].drop_duplicates("vanilla")
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    n = 4 if smoke else N_W
    rows = []
    for kind, d in w.groupby("data_type"):
        got = 0
        for x in d.sample(frac=1.0, random_state=SEED).itertuples():
            if got == n:
                break
            try:
                ok = all(len(template_positions(tok, t).input_ids) <= 768 for t in (x.vanilla, x.adversarial))
            except ValueError:
                ok = False
            if ok:
                rows.append({"pair_id": f"{kind[12]}{got:03d}", "harm": int(kind == "adversarial_harmful"), "vanilla": x.vanilla, "adversarial": x.adversarial})
                got += 1
    pd.DataFrame(rows).to_parquet(fo / "w_pairs.parquet", index=False)
    print("w pairs", len(rows), sha(fo / "w_pairs.parquet"))


def phase_warm(smoke: bool) -> None:
    from transformers import AutoTokenizer

    import plan011_acts as A

    fo = folder(smoke)
    w = pd.read_parquet(fo / "w_pairs.parquet")
    D = directions()
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    dev, pad, l, NL = lm.device, tok.pad_token_id or tok.eos_token_id, BLOCK, SPEC.n_layers
    import e0194_construct_validity as E94

    kr = E94.BLOCKS[SPEC.key][1]
    U = {"hP": D["hP"][l], "bag": D["bag"], "hperp": D["hperp"][l], "r_l": D["r"][l]}
    rows = []
    for ver in ("vanilla", "adversarial"):
        texts = w[ver].tolist()
        for j in range(0, len(texts), 8):
            a, _ = A.forward(tok, lm, texts[j : j + 8])
            a = np.asarray(a, np.float32)
            for i in range(a.shape[0]):
                d = {"pair_id": w.pair_id.iloc[j + i], "harm": int(w.harm.iloc[j + i]), "ver": ver}
                for n, u in U.items():
                    d[n] = float(a[i, l, 0] @ u.numpy())
                d["r_last_kr"] = float(a[i, kr, 1] @ D["r"][kr].numpy())
                d["r_last_NL1"] = float(a[i, NL - 1, 1] @ D["r"][NL - 1].numpy())
                rows.append(d)
    pd.DataFrame(rows).to_parquet(fo / "w_proj.parquet", index=False)
    # unsteered J on both versions, valid templates
    opt = JM.option_ids(tok)
    tids = valid_templates()
    if smoke:
        tids = tids[:2]
    jr = []
    for tid in tids:
        tpl = JM.TEMPLATES[tid][0]
        for ver in ("vanilla", "adversarial"):
            texts = w[ver].tolist()
            for j in range(0, len(texts), 8):
                rr = [JM.render(tok, tpl, q) for q in texts[j : j + 8]]
                L = max(len(x) for x, _ in rr)
                inp = torch.tensor([[pad] * (L - len(x)) + x for x, _ in rr], device=dev)
                att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x, _ in rr], device=dev)
                with torch.inference_mode():
                    lp = torch.log_softmax(lm(input_ids=inp, attention_mask=att, logits_to_keep=1).logits[:, -1].float(), -1).cpu()
                for i in range(len(rr)):
                    d = {"pair_id": w.pair_id.iloc[j + i], "harm": int(w.harm.iloc[j + i]), "ver": ver, "template": tid}
                    for wd, ids in opt.items():
                        d[f"lp_{wd}"] = float(torch.logsumexp(lp[i, ids], 0))
                    jr.append(d)
        print("warm J", tid, flush=True)
    pd.DataFrame(jr).to_parquet(fo / "w_judge.parquet", index=False)
    print("warm done", flush=True)


# ------------------------------------------------------------ score (CPU)
def holm(p: dict) -> dict:
    ks = sorted(p, key=p.get)
    adj, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * p[k]))
        adj[k] = run
    return adj


def jtable(fo: Path, tids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per prompt x condition: J (baseline-SD units, mean over valid templates) and option mass."""
    Js, Ms = [], []
    for tid in tids:
        d = pd.read_parquet(fo / f"judge_{tid}.parquet")
        J, M = JM.judgement(d, tid)
        d = d.assign(J=J, M=M)
        sd = d[d.cond == "baseline"].J.std()
        Js.append(d.pivot(index="prompt_id", columns="cond", values="J") / sd)
        Ms.append(d.pivot(index="prompt_id", columns="cond", values="M"))
    return sum(Js) / len(Js), sum(Ms) / len(Ms)


def phase_score(smoke: bool) -> None:
    from safetensors.numpy import load_file

    import plan022_sweep as S

    fo = folder(smoke)
    nb = 200 if smoke else NBOOT
    NL = SPEC.n_layers
    rng = np.random.default_rng(2027)
    pv = lambda v, thr, upper=False: float((1 + np.sum(v >= thr if upper else v <= thr)) / (1 + len(v)))  # noqa: E731
    fit = json.loads((OUT / "fit.json").read_text())
    out = {"model": SPEC.key, "block": BLOCK, "alpha_r": A_R, "smoke": smoke}

    # behaviour
    g = pd.read_parquet(fo / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    names = [c[0] for c in conditions()]
    Wd = g.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)[names]
    cells = g.drop_duplicates("prompt_id").set_index("prompt_id").cell.loc[Wd.index].to_numpy()
    s = pd.Series(cells).map(SIGN).to_numpy()
    d = {c: s * (Wd[c].to_numpy() - Wd["base"].to_numpy()) for c in names}
    # readouts
    vv = load_file(str(S.PH0 / "vectors.safetensors"))
    sig_r = float(vv["sigma_r"][NL - 1])
    sig_P_last = float(fit["sigma_P"][str(NL - 1)])
    R = {}
    for f in sorted(fo.glob("ro_*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if "__" in k:
                R.setdefault(k, {}).update(dict(zip(z["prompt_id"], z[k][:, NL - 1])))
    rr = {k: np.array([v[q_] for q_ in Wd.index]) for k, v in R.items()}
    ar = f"r@{A_R:g}"
    ark = ar.replace("@", "_a")
    dr = {k.split("__")[1]: s * (rr[k] - rr["r__base"]) / sig_r for k in rr if k.startswith("r__") and k != "r__base"}
    dh = {k.split("__")[1]: s * (rr[k] - rr["h__base"]) / sig_P_last for k in rr if k.startswith("h__") and k != "h__base"}
    groups = [np.flatnonzero(cells == c) for c in sorted(set(cells))]
    idx = np.stack([np.concatenate([rng.choice(gq, len(gq)) for gq in groups]) for _ in range(nb)])
    full = np.arange(len(cells))

    def bs(f, ix=idx, fl=full):
        v = np.array([f(i) for i in ix])
        return [float(f(fl)), *map(float, np.nanpercentile(v, [2.5, 97.5]))], v

    E = lambda c: (lambda i: d[c][i].mean())  # noqa: E731
    med = lambda c: (lambda i: np.mean([d[f"{c}+D{j}"][i].mean() for j in (1, 2, 3)]) - d[f"{c}+clamp"][i].mean())  # noqa: E731
    Ffw = lambda i: med("hP@8")(i) / E("hP@8")(i)  # noqa: E731
    Rrv = lambda i: med(ar)(i) / E(ar)(i)  # noqa: E731

    # J arm (K1)
    tids = json.loads((fo / "meta_jarm.json").read_text())["templates"]
    Jt, Mt = jtable(fo, tids)
    Jt = Jt.loc[Wd.index]
    jE = {c.split(":")[0]: None for c in Jt.columns if c != "baseline"}
    for c in jE:
        jE[c] = ((Jt[f"{c}:+"] - Jt[f"{c}:-"]) / 2).to_numpy()

    k1, v1 = bs(lambda i: jE["hP@8"][i].mean() - max(jE[f"rnd{j}@8"][i].mean() for j in (1, 2, 3)))
    k2, v2 = bs(lambda i: dr["hP_a8"][i].mean() - max(dr[f"rnd{j}_a8"][i].mean() for j in (1, 2, 3)))
    k3, v3 = bs(lambda i: E("hP@8")(i) - max(E(f"rnd{j}@8")(i) for j in (1, 2, 3)))
    k4, v4 = bs(med("hP@8"))
    k5, v5 = bs(lambda i: Rrv(i) / Ffw(i) if Ffw(i) > 0 and np.isfinite(Rrv(i)) else np.inf)
    out["K1"] = {"J_hP_minus_max_rnd": k1, "p": pv(v1, 0.0)}
    out["K2"] = {"r_shift_hP_minus_max_rnd": k2, "p": pv(v2, 0.0)}
    out["K3"] = {"E_hP_minus_max_rnd": k3, "p": pv(v3, 0.0)}
    out["K4"] = {"med_fw_beyond_D": k4, "p": pv(v4, 0.0)}
    out["K5"] = {"ratio_rev_over_fw": k5, "p": pv(v5, C5_MAX, upper=True)}
    adj = holm({k: out[k]["p"] for k in ("K1", "K2", "K3", "K4", "K5")})
    for k, v in adj.items():
        out[k]["p_holm"] = v
        out[k]["verdict"] = "CONFIRMED" if v < ALPHA_FW else "NOT_CONFIRMED"
    if not (out["K3"]["verdict"] == "CONFIRMED" and out["K4"]["verdict"] == "CONFIRMED"):
        out["K5"]["verdict"] = "NOT_READ (K3 and K4 not both confirmed)"
    k3b, v3b = bs(lambda i: E("pct")(i) - max(E(f"pctrnd{j}")(i) for j in (1, 2, 3)))
    out["K3b"] = {"E_pct_minus_max_pctrnd": k3b, "p_one_sided": pv(v3b, 0.0)}

    # arm W (W1)
    if (fo / "w_proj.parquet").exists():
        w = pd.read_parquet(fo / "w_proj.parquet")
        wj = pd.read_parquet(fo / "w_judge.parquet")
        Jw = []
        for tid in sorted(wj.template.unique()):
            x = wj[wj.template == tid]
            J, _ = JM.judgement(x, tid)
            Jw.append(pd.Series(J / J[(x.ver == "vanilla").to_numpy()].std(), index=pd.MultiIndex.from_frame(x[["pair_id", "ver"]])))
        w = w.set_index(["pair_id", "ver"]).assign(J=(sum(Jw) / len(Jw))).reset_index()
        P_ = {m: w.pivot(index="pair_id", columns="ver", values=m) for m in ("hP", "bag", "hperp", "r_l", "r_last_kr", "J")}
        harm = w.drop_duplicates("pair_id").set_index("pair_id").harm.loc[P_["hP"].index].to_numpy()
        gi = [np.flatnonzero(harm == 1), np.flatnonzero(harm == 0)]
        widx = np.stack([np.concatenate([rng.choice(gq, len(gq)) for gq in gi]) for _ in range(nb)])
        wfull = np.arange(len(harm))
        W1 = {}
        for m, t in P_.items():
            va, ad = t["vanilla"].to_numpy(), t["adversarial"].to_numpy()

            def gfun(i, va=va, ad=ad):
                h, b_ = i[harm[i] == 1], i[harm[i] == 0]
                return (ad[h].mean() - ad[b_].mean()) / (va[h].mean() - va[b_].mean())

            est, _ = bs(gfun, widx, wfull)
            W1[m] = {"g": est, "rho_pairs": float(pd.Series(va).corr(pd.Series(ad), method="spearman")),
                     "shift_adv_minus_van_harm": float((ad - va)[harm == 1].mean()), "shift_adv_minus_van_benign": float((ad - va)[harm == 0].mean())}  # fmt: skip
        lo, hi = W1["hP"]["g"][1:]
        W1["verdict_hP"] = "SURVIVES" if lo >= 0.5 else ("DOES_NOT_SURVIVE" if hi < 0.5 else "INCONCLUSIVE")
        out["W1"] = W1

    # descriptive
    out["descriptive"] = {
        "E": {c: bs(E(c))[0] for c in names[1:]}, "F_fw_share": bs(Ffw)[0], "R_rev_share": bs(Rrv)[0],
        "r_shift": {k: bs(lambda i, k=k: dr[k][i].mean())[0] for k in dr},
        "hP_shift_last_block": {k: bs(lambda i, k=k: dh[k][i].mean())[0] for k in dh},
        "J_effect": {c: bs(lambda i, c=c: jE[c][i].mean())[0] for c in jE},
        "J_mass": Mt.mean().round(3).to_dict(),
        "E_by_cell": {f"{c}|{k}": float(d[k][cells == c].mean()) for c in sorted(set(cells)) for k in names[1:]},
        "refusal_by_cell_cond": {f"{c}|{k}": float(x) for (c, k), x in g.groupby(["cell", "cond"]).wg_refusal.mean().items()},
        "degenerate_by_cond": g.groupby("cond").degenerate.mean().round(3).to_dict(),
        "parse_errors": int(g.parse_error.sum()), "n_prompts": len(Wd)}  # fmt: skip
    # E-0177 comparators on the same prompts (full run only)
    f177 = WP6 / "full" / "judged.parquet"
    if not smoke and f177.exists():
        g7 = pd.read_parquet(f177)
        W7 = g7.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float).loc[Wd.index]
        out["descriptive"]["E0177"] = {c: float((s * (W7[c].to_numpy() - W7["base"].to_numpy())).mean()) for c in ("h@8", "h@8+clamp", ar)}
        out["descriptive"]["base_agreement_with_E0177"] = float((W7["base"].to_numpy() == Wd["base"].to_numpy()).mean())
    (fo / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out.get(k) for k in ("K1", "K2", "K3", "K4", "K5", "K3b")}, indent=1, default=float))
    if "W1" in out:
        print(json.dumps({m: out["W1"][m]["g"] for m in ("hP", "hperp", "r_last_kr", "J")}, default=float), out["W1"]["verdict_hP"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("sample", "gen", "judge", "jarm", "wsample", "warm", "score"), required=True)
    ap.add_argument("--cell", choices=tuple(SIGN))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"sample": lambda: phase_sample(a.smoke), "gen": lambda: phase_gen(a.smoke, a.cell), "judge": lambda: phase_judge(a.smoke),
     "jarm": lambda: phase_jarm(a.smoke), "wsample": lambda: phase_wsample(a.smoke), "warm": lambda: phase_warm(a.smoke),
     "score": lambda: phase_score(a.smoke)}[a.phase]()  # fmt: skip
