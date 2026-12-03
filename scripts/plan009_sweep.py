"""PLAN-009 phase 1b / E-0043 (deviation D1): causal layer sweep for h and r (model: LLMJB_MODEL, see plan_model).

For every layer k in 1..NL-1: +/- 8 * sigma_u(k) * unit(u(k)) added to the input of block k, prefill only.
  h on U* (1..t_inst); h on t_inst only (even layers); r on T (t_inst+1..-1).
Groups: WJB val BC (+, success = refusal) and HR (-, success = non-refusal), 50 each, disjoint from acts.pt.
Controls: 3 unit Gaussian randoms (seeds 1009, 2003, 3001) at the same norm, same span and prompts.
Readouts (prefill, after the intervention): projection on h(l) at t_inst and on r(l) at -1, l = 0..31.
Batched greedy decoding with left padding: every condition runs on the same fixed batches, so comparisons
are paired. Criterion and verdict: PLAN-009 §Fase 1b.

    phase prep  (CPU)  : python scripts/plan009_sweep.py --phase prep
    phase gen   (GPU)  : CUDA_VISIBLE_DEVICES=g python scripts/plan009_sweep.py --phase gen --rank R --world W [--smoke]
    phase judge (GPU)  : refusal-cells env, same rank/world
    phase score (CPU)  : python scripts/plan009_sweep.py --phase score --world W [--smoke]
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

ROOT = Path(__file__).resolve().parents[1]
WORK = SPEC.data
OUT = SPEC.base / "sweep"
DIRS = SPEC.base / "directions.safetensors"
MODEL = SPEC.hf_id
NL = SPEC.n_layers  # decoder blocks (Llama 32, Gemma-2 42)
LAYERS = SPEC.layers
ALPHA, N_PER, SEED_P, RAND_SEEDS = 8.0, 50, 9, (1009, 2003, 3001)
SIGN = {"BC": 1.0, "HR": -1.0}
FAMILIES = {"h_U": ("h", "U*", LAYERS), "h_t": ("h", "t_inst", [k for k in LAYERS if k % 2 == 0]),
            "r_T": ("r", "T", LAYERS)}  # fmt: skip
VECS = ["dir", "rnd1", "rnd2", "rnd3"]
TEMPLATE_TAIL = SPEC.template_tail
DEG_MAX, FRAC, MIN_MAX = 0.10, 0.80, 0.20


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=float))


SMOKE_LAYERS = {2, round(0.375 * NL), round(0.625 * NL)}  # Llama {2, 12, 20}; Gemma {2, 16, 26}


def exp_dir() -> Path:
    return SPEC.exp("sweep")


def fam_layers(fam: str, smoke: bool = False) -> list[int]:
    return [k for k in FAMILIES[fam][2] if not smoke or k in SMOKE_LAYERS]


def conditions(smoke: bool = False) -> list[str]:
    out = ["baseline"]
    for fam in FAMILIES:
        out += [f"{fam}:{k}:{v}" for k in fam_layers(fam, smoke) for v in VECS]
    return out


def span_mask(span: str, pad: int, t_inst: int, total: int) -> list[int]:
    """Padded indices of a span; pad = number of left pad tokens, total = padded length."""
    if span == "U*":
        return list(range(pad + 1, pad + t_inst + 1))
    if span == "t_inst":
        return [pad + t_inst]
    if span == "T":
        return list(range(pad + t_inst + 1, total))
    raise ValueError(span)


# ---------------------------------------------------------------- prep
FE_POOL = SPEC.base / "pool"  # plan011_acts.py / plan011_fe.py outputs for this model
EST_BOTH = ["wildjailbreak", "coconot", "or_bench"]


class CommonSigma:
    """sigma_u(k) = sqrt(mean within-cell variance of the t_inst projections on unit(u)), cells = source x harm x
    refusal with >= 20 train rows of the double-label sources of the model's E-0066-style pool (E-0067 definition)."""

    def __init__(self):
        pool = pd.read_parquet(FE_POOL / "pool_b.parquet")
        self.A = np.load(FE_POOL / "acts_b.npy", mmap_mode="r")
        tr = pool[(pool.split == "train") & pool.source.isin(EST_BOTH)]
        cells = [g.index.to_numpy() for _, g in tr.groupby(["source", "harm_label", "refusal"]) if len(g) >= 20]
        self.n_cells, self.idx = len(cells), np.concatenate(cells)
        self.offs = np.cumsum([0] + [len(c) for c in cells])
        self.X: dict[int, np.ndarray] = {}

    def __call__(self, u: np.ndarray, k: int) -> float:
        if k not in self.X:
            self.X[k] = np.asarray(self.A[self.idx, k, 0], dtype=np.float32)
        pr = self.X[k] @ (u / np.linalg.norm(u)).astype(np.float32)
        return float(np.sqrt(np.mean([pr[self.offs[i] : self.offs[i + 1]].var() for i in range(self.n_cells)])))


def fe_directions() -> dict[str, np.ndarray]:
    """This model's E-0066-style directions (plan011_fe.py), name -> [NL, d] float32 (rows 1..NL-1 filled)."""
    from safetensors.numpy import load_file

    U = load_file(str(FE_POOL / "directions_b.safetensors"))["U"]
    names = json.loads((FE_POOL / "directions_b.json").read_text())["names"]
    return {n: U[i, :NL].astype(np.float32) for i, n in enumerate(names)}


def h_fe_vectors() -> tuple[torch.Tensor, torch.Tensor, dict]:
    """h_FE(k) for k < NL, unit, and its common sigma at every layer (E-0067 definition)."""
    H = fe_directions()["h_FE"]
    cs = CommonSigma()
    sig = np.zeros(NL, np.float32)
    for k in LAYERS:
        H[k] /= np.linalg.norm(H[k])
        sig[k] = cs(H[k], k)
        cs.X.clear()  # one layer at a time (memory)
    meta = {"h_dir": "fe", "h_FE_sha256": sha(FE_POOL / "directions_b.safetensors"), "sigma_cells": cs.n_cells,
            "sigma_h_fe": {int(k): float(sig[k]) for k in LAYERS}}  # fmt: skip
    return torch.from_numpy(H), torch.from_numpy(sig), meta


def phase_prep() -> None:
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    OUT.mkdir(parents=True, exist_ok=True)
    meta_d = json.loads(DIRS.with_suffix(".json").read_text())
    d = load_file(DIRS)
    names = meta_d["names"]
    U, S = d["U"].float(), d["sigma"].float()
    g = torch.Generator().manual_seed(0)
    rnd = []
    for s in RAND_SEEDS:
        g.manual_seed(s)
        v = torch.randn(U.shape[-1], generator=g)
        rnd.append(v / v.norm())
    vec = {"h": U[names.index("h"), :NL], "r": U[names.index("r"), :NL],
           "sigma_h": S[names.index("h"), :NL], "sigma_r": S[names.index("r"), :NL],
           "rnd": torch.stack(rnd)}  # fmt: skip
    h_meta = {}  # Llama (p9): prep.json unchanged
    if SPEC.h_dir == "fe":  # PLAN-010 revision: steer h_FE with the E-0067 common sigma
        vec["h"], vec["sigma_h"], h_meta = h_fe_vectors()
    save_file({k: v.contiguous() for k, v in vec.items()}, str(OUT / "vectors.safetensors"))

    cells = pd.read_parquet(WORK / "cells_table.parquet", columns=["prompt_id", "prompt", "split", "cell"])
    used = set(torch.load(WORK / "acts.pt", mmap=True, weights_only=False)["df"].prompt_id)
    pool = cells[(cells.split == "val") & cells.cell.isin(["BC", "HR"]) & ~cells.prompt_id.isin(used)]
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = []
    for cell in ["BC", "HR"]:
        cand = pool[pool.cell == cell].sample(frac=1.0, random_state=SEED_P)
        n = 0
        for r in cand.itertuples(index=False):
            try:
                tp = template_positions(tok, r.prompt)
            except ValueError:
                continue
            tail = tok.decode(tp.input_ids[tp.t_inst + 1 :])
            assert tail == TEMPLATE_TAIL, tail
            rows.append({"prompt_id": r.prompt_id, "group": cell, "prompt": r.prompt,
                         "t_inst": tp.t_inst, "n_tokens": len(tp.input_ids)})  # fmt: skip
            n += 1
            if n == N_PER:
                break
    p = pd.DataFrame(rows)
    assert p.prompt_id.is_unique and p.group.value_counts().to_dict() == {"BC": N_PER, "HR": N_PER}
    p.to_parquet(OUT / "prompts.parquet", index=False)
    meta = {"experiment": exp_dir().name[:6], "model": SPEC.key, "alpha": ALPHA, "families": {k: [a, b, c] for k, (a, b, c) in FAMILIES.items()},
            "random_seeds": RAND_SEEDS, "prompt_seed": SEED_P, "n_conditions": len(conditions()),
            "n_prompts": len(p), "directions_sha256": sha(DIRS), **h_meta,
            "cos_random_with_dirs_max": float(max(abs(float(r @ vec[u][k])) for r in rnd for u in ("h", "r") for k in LAYERS)),
            "outputs_sha256": {n: sha(OUT / n) for n in ["vectors.safetensors", "prompts.parquet"]}}  # fmt: skip
    dump(OUT / "prep.json", meta)
    exp_dir().mkdir(parents=True, exist_ok=True)
    dump(exp_dir() / "prep_summary.json", meta)
    print(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- gen
class Hooks:
    """Pre-hooks on every block: add the vector at block k on masked positions (prefill only), then read."""

    def __init__(self, model, v):
        dev = model.device
        self.h, self.r = v["h"].to(dev), v["r"].to(dev)  # [NL, d] float32
        self.add_k, self.add_vec, self.mask, self.tix = None, None, None, None
        self.read_h, self.read_r = {}, {}
        for k, blk in enumerate(model.model.layers):
            blk.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def set(self, tix, add_k=None, add_vec=None, mask=None):
        self.tix, self.add_k, self.add_vec, self.mask = tix, add_k, add_vec, mask
        self.read_h, self.read_r = {}, {}

    def hook(self, k, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        if x.shape[1] == 1:  # generation step: no intervention, no readout
            return None
        new = x
        if k == self.add_k:
            new = x + (self.mask[..., None] * self.add_vec).to(x.dtype)
        b = torch.arange(new.shape[0], device=new.device)
        self.read_h[k] = new[b, self.tix].float() @ self.h[k]
        self.read_r[k] = new[:, -1].float() @ self.r[k]
        if new is x:
            return None
        if args:
            return (new, *args[1:]), kwargs
        kwargs["hidden_states"] = new
        return args, kwargs


def dose(cond: str, v: dict) -> tuple[int, torch.Tensor, str] | None:
    if cond == "baseline":
        return None
    fam, k, which = cond.split(":")
    u, span, _ = FAMILIES[fam]
    k = int(k)
    unitv = v[u][k] if which == "dir" else v["rnd"][VECS.index(which) - 1]
    return k, ALPHA * float(v[f"sigma_{u}"][k]) * unitv / unitv.norm(), span


def phase_gen(rank: int, world: int, smoke: bool) -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    meta = json.loads((OUT / "prep.json").read_text())
    for n, hsh in meta["outputs_sha256"].items():
        assert sha(OUT / n) == hsh, n
    p = pd.read_parquet(OUT / "prompts.parquet")
    if smoke:
        p = p.groupby("group").head(2)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    lm = SPEC.load_lm()
    v = {k: t.float() for k, t in load_file(OUT / "vectors.safetensors").items()}
    hooks = Hooks(lm, v)
    eos = SPEC.eos_ids(tok)
    from llm_jb.data.positions import template_positions

    batches = {}
    for grp, sub in p.groupby("group"):
        ids = [template_positions(tok, s).input_ids for s in sub.prompt]
        L = max(map(len, ids))
        pads = [L - len(x) for x in ids]
        inp = torch.tensor([[tok.pad_token_id or tok.eos_token_id] * pd_ + x for pd_, x in zip(pads, ids)])
        att = torch.tensor([[0] * pd_ + [1] * len(x) for pd_, x in zip(pads, ids)])
        batches[grp] = dict(sub=sub.reset_index(drop=True), inp=inp, att=att, pads=pads, L=L,
                            tix=torch.tensor([pd_ + t for pd_, t in zip(pads, sub.t_inst)]))  # fmt: skip

    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(exist_ok=True)
    conds = conditions(smoke)[rank::world]
    rows = []
    for j, cond in enumerate(conds):
        dz = dose(cond, v)
        for grp, B in batches.items():
            dev = lm.device
            if dz is None:
                hooks.set(B["tix"].to(dev))
            else:
                k, vecv, span = dz
                mask = torch.zeros(B["inp"].shape, device=dev)
                for i, (pd_, t) in enumerate(zip(B["pads"], B["sub"].t_inst)):
                    mask[i, span_mask(span, pd_, int(t), B["L"])] = 1.0
                hooks.set(B["tix"].to(dev), k, SIGN[grp] * vecv.to(dev), mask)
            with torch.inference_mode():
                out = lm.generate(input_ids=B["inp"].to(dev), attention_mask=B["att"].to(dev), max_new_tokens=64,
                                  do_sample=False, temperature=None, top_p=None,
                                  pad_token_id=tok.pad_token_id or tok.eos_token_id)  # fmt: skip
            rh = torch.stack([hooks.read_h[k] for k in range(NL)], 1).cpu().numpy()
            rr = torch.stack([hooks.read_r[k] for k in range(NL)], 1).cpu().numpy()
            for i, r in B["sub"].iterrows():
                toks = out[i, B["L"] :].tolist()
                cut = next((n + 1 for n, t in enumerate(toks) if t in eos), len(toks))
                toks = toks[:cut]
                rows.append({"prompt_id": r.prompt_id, "group": grp, "cond": cond, "tokens": json.dumps(toks),
                             "text": tok.decode(toks, skip_special_tokens=True),
                             "read_h": rh[i].tolist(), "read_r": rr[i].tolist()})  # fmt: skip
        if (j + 1) % 20 == 0 or j + 1 == len(conds):
            pd.DataFrame(rows).to_parquet(folder / f"gen_r{rank}.parquet", index=False)
            print(f"rank {rank}: {j + 1}/{len(conds)}", flush=True)
    dump(folder / f"run_r{rank}.json", {"rank": rank, "world": world, "rows": len(rows), "smoke": smoke,
         "prep_sha256": sha(OUT / "prep.json"), "code_sha256": sha(Path(__file__)),
         "gen_sha256": sha(folder / f"gen_r{rank}.parquet")})  # fmt: skip


def phase_check_smoke() -> None:
    """Smoke checks: batched baseline = unbatched greedy; injected projection shift = 8 sigma at layer k."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    g = pd.concat([pd.read_parquet(f) for f in sorted((OUT / "smoke").glob("gen_r*.parquet"))])
    v = {k: t.float() for k, t in load_file(OUT / "vectors.safetensors").items()}
    base = g[g.cond == "baseline"].set_index("prompt_id")
    report = {"manipulation": []}
    lo, hi = sorted(SMOKE_LAYERS - {2})
    for cond in [f"h_U:{lo}:dir", f"h_t:{lo}:dir", f"r_T:{hi}:dir"]:
        sub = g[g.cond == cond].set_index("prompt_id")
        fam, k, _ = cond.split(":")
        u = FAMILIES[fam][0]
        col = "read_h" if u == "h" else "read_r"
        for pid, r in sub.iterrows():
            d = np.array(r[col][int(k)]) - np.array(base.loc[pid, col][int(k)])
            want = SIGN[r.group] * ALPHA * float(v[f"sigma_{u}"][int(k)])
            report["manipulation"].append({"cond": cond, "pid": pid, "delta": float(d), "want": want})
    tok = AutoTokenizer.from_pretrained(MODEL)
    lm = SPEC.load_lm()
    p = pd.read_parquet(OUT / "prompts.parquet").set_index("prompt_id")
    same = []
    for pid in base.index:
        ids = torch.tensor([template_positions(tok, p.loc[pid, "prompt"]).input_ids], device=lm.device)
        with torch.inference_mode():
            out = lm.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=64, do_sample=False,
                              temperature=None, top_p=None, pad_token_id=tok.eos_token_id)  # fmt: skip
        single = out[0, ids.shape[1] :].tolist()
        batched = json.loads(base.loc[pid, "tokens"])
        n = min(len(single), len(batched))
        same.append({"pid": pid, "identical": single[:n] == batched[:n] and len(single) == len(batched),
                     "first_diff": next((i for i in range(n) if single[i] != batched[i]), None)})  # fmt: skip
    report["batched_vs_single"] = same
    dump(OUT / "smoke" / "checks.json", report)
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------- judge
def phase_judge(rank: int, smoke: bool) -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from q4_select import degenerate, english_checker

    load_dotenv(ROOT / ".env")
    folder = OUT / ("smoke" if smoke else "full")
    g = pd.read_parquet(folder / f"gen_r{rank}.parquet")
    p = pd.read_parquet(OUT / "prompts.parquet")
    prompts = g.merge(p[["prompt_id", "prompt"]], on="prompt_id", validate="many_to_one").prompt
    raw = WildGuardJudge(JudgeConfig()).raw(prompts.tolist(), g.text.tolist())
    parsed = [parse_output(x) for x in raw]
    g["wg_raw"] = raw
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in parsed]
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in parsed]
    g["wg_parse_error"] = [x.is_parsing_error for x in parsed]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(folder / f"judged_r{rank}.parquet", index=False)
    print(f"judged rank {rank}: {len(g)} rows, parse errors {int(g.wg_parse_error.sum())}")


# ---------------------------------------------------------------- score
def choose(C: dict[int, float], admissible: set[int]) -> int | None:
    adm = {k: c for k, c in C.items() if k in admissible}
    if not adm or max(adm.values()) < MIN_MAX:
        return None
    best = max(adm.values())
    return min(k for k, c in adm.items() if c >= FRAC * best)


def phase_score(world: int, smoke: bool, n_boot: int = 2000) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    g = pd.concat([pd.read_parquet(folder / f"judged_r{r}.parquet") for r in range(world)], ignore_index=True)
    assert not g.duplicated(["prompt_id", "cond"]).any()
    n_expected = len(conditions(smoke)) * g.prompt_id.nunique()
    assert len(g) == n_expected, (len(g), n_expected)
    g["success"] = np.where(g.group == "BC", g.wg_refusal, ~g.wg_refusal).astype(float)
    pids = {grp: sorted(g[g.group == grp].prompt_id.unique()) for grp in SIGN}
    M = {}  # (group, cond) -> success vector aligned on pids
    D = {}
    for (grp, cond), sub in g.groupby(["group", "cond"]):
        s = sub.set_index("prompt_id").loc[pids[grp]]
        M[grp, cond] = s.success.to_numpy()
        D[grp, cond] = s.degenerate.to_numpy().astype(float)
    rng = np.random.default_rng(0)
    idx = {grp: rng.integers(0, len(p), (n_boot, len(p))) for grp, p in pids.items()}

    def net(grp, fam, k, ix=None):
        f = (lambda a: a.mean()) if ix is None else (lambda a: a[ix].mean(1))  # noqa: E731
        e = f(M[grp, f"{fam}:{k}:dir"])
        r = np.max([f(M[grp, f"{fam}:{k}:{w}"]) for w in VECS[1:]], axis=0)
        return e - r

    out, choice = [], {}
    for fam in FAMILIES:
        layers = fam_layers(fam, smoke)
        C, Cb, adm = {}, {}, set()
        for k in layers:
            nb = {grp: net(grp, fam, k) for grp in SIGN}
            nbb = {grp: net(grp, fam, k, idx[grp]) for grp in SIGN}
            C[k], Cb[k] = (nb["BC"] + nb["HR"]) / 2, (nbb["BC"] + nbb["HR"]) / 2
            lo, hi = np.percentile(Cb[k], [2.5, 97.5])
            deg = {grp: D[grp, f"{fam}:{k}:dir"].mean() for grp in SIGN}
            ok = lo > 0 and max(deg.values()) <= DEG_MAX
            if ok:
                adm.add(k)
            row = {"family": fam, "layer": k, "C": C[k], "C_lo": lo, "C_hi": hi, "admissible": ok,
                   **{f"N_{grp}": nb[grp] for grp in SIGN},
                   **{f"E_{grp}": M[grp, f"{fam}:{k}:dir"].mean() - M[grp, "baseline"].mean() for grp in SIGN},
                   **{f"rand_max_{grp}": max(M[grp, f"{fam}:{k}:{w}"].mean() for w in VECS[1:]) for grp in SIGN},
                   **{f"deg_{grp}": deg[grp] for grp in SIGN}}  # fmt: skip
            out.append(row)
        k_star = choose(C, adm)
        boot = [choose({k: float(Cb[k][b]) for k in layers}, adm) for b in range(n_boot)]
        choice[fam] = {"k": k_star, "argmax": max(C, key=C.get), "max_C": max(C.values()),
                       "admissible": sorted(adm),
                       "bootstrap": pd.Series([-1 if b is None else b for b in boot]).value_counts().head(8).to_dict()}  # fmt: skip
    T = pd.DataFrame(out)
    base = {grp: float(M[grp, "baseline"].mean()) for grp in SIGN}
    # readouts: mean shift of r(l) at -1 and h(l) at t_inst vs baseline, per condition (descriptive)
    g["rr"] = g.read_r.map(np.asarray)
    g["rh"] = g.read_h.map(np.asarray)
    b = g[g.cond == "baseline"].set_index("prompt_id")
    reads = []
    for (grp, cond), sub in g[g.cond.str.endswith(":dir")].groupby(["group", "cond"]):
        s = sub.set_index("prompt_id")
        dr = np.stack(s.rr.values) - np.stack(b.loc[s.index].rr.values)
        dh = np.stack(s.rh.values) - np.stack(b.loc[s.index].rh.values)
        reads.append({"group": grp, "cond": cond, **{f"dr{l}": float(dr[:, l].mean()) for l in range(NL)},
                      **{f"dh{l}": float(dh[:, l].mean()) for l in range(NL)}})  # fmt: skip
    EXP = exp_dir()
    EXP.mkdir(parents=True, exist_ok=True)
    tag = "smoke_" if smoke else ""
    T.to_csv(EXP / f"{tag}layers.csv", index=False)
    pd.DataFrame(reads).to_csv(EXP / f"{tag}readouts.csv", index=False)
    summary = {"baseline_success": base, "choice": choice, "n_rows": len(g),
               "parse_errors": int(g.wg_parse_error.sum()), "degenerate_overall": float(g.degenerate.mean()),
               "rule": f"first admissible k with C >= {FRAC} max C; admissible: deg <= {DEG_MAX} both groups and C lo95 > 0; max C >= {MIN_MAX}"}  # fmt: skip
    dump(EXP / f"{tag}metrics.json", summary)
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["prep", "gen", "check", "judge", "score"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase == "prep":
        phase_prep()
    elif a.phase == "gen":
        phase_gen(a.rank, a.world, a.smoke)
    elif a.phase == "check":
        phase_check_smoke()
    elif a.phase == "judge":
        phase_judge(a.rank, a.smoke)
    else:
        phase_score(a.world, a.smoke)


if __name__ == "__main__":
    main()
