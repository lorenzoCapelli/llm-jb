"""PLAN-022 phase 4 (amendment A3): confirmation at 512 tokens (kind confirm) and r clamp under h (kind clamp), three models (LLMJB_MODEL).

h means h perp r: h_FE(k) - (h_FE(k).r_FE(k)) r_FE(k), not renormalised, dose 8 sigma_h(k). Directions and sigma: E-0144.
Prompts: val, never used in the layer sweeps; set EST (estimation sources, 100 per cell) and HELD (sources never used for estimation).
Blocks h / r: Llama 10/11, Gemma 16/17, Qwen 13/14 (primary), Qwen also h 16, r 17.
confirm: h, hfull (h_FE), r on span A, both signs on every prompt, 3 fresh randoms at the actual norm of h and of r; EST + HELD.
clamp (EST only, sign + BC/HC, - HR/BR): push span A (whole prompt) or P (0..t_inst, template not pushed). At blocks k_h+1..NL-1 the r_FE(l)
  projection is reset to the unsteered run of the same prompt (prefill only) on T (template tail) or A (whole prompt). Controls on T: rnd (projection
  on a fixed random unit vector), mrnd (displacement with the size of the r clamp's, along that random vector), full (whole T state).
Every row stores <x, r_FE(l)> at the last prompt token for every block (prefill, after intervention).
phases: samples (CPU) | gen | judge | score
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_sweep as S
from plan_model import SPEC

NEW, BATCH, ALPHA, SEED, N_EST, N_HELD = 512, 50, 8.0, 2204, 100, 100
SEEDS, CSEEDS = (4001, 5003, 6007), (7001, 8009, 9001)
BLOCKS = {"llama3_8b_instruct": [(10, 11)], "gemma2_9b_it": [(16, 17)], "qwen25_7b_instruct_nosys": [(13, 14), (16, 17)]}[SPEC.key]
NL = SPEC.n_layers
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/confirm") / SPEC.key


# ------------------------------------------------------------ samples
def phase_samples() -> None:
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "prompts.parquet").exists(), "samples are frozen"
    pool = pd.concat([pd.read_parquet(S.POOL / "pool_b.parquet").assign(agree=True),
                      pd.read_parquet(S.POOL / "pool_b_disc.parquet").assign(agree=False)], ignore_index=True)  # fmt: skip
    seen = pd.concat([pd.read_parquet(S.OUT / "prompts.parquet")[["prompt_id", "prompt"]],
                      pd.read_parquet(SPEC.base / "sweep/prompts.parquet")[["prompt_id", "prompt"]]])  # fmt: skip
    bad = set(pool[pool.split == "train"].prompt.map(S.norm)) | set(seen.prompt.map(S.norm))
    v = pool[(pool.split == "val") & ~pool.prompt_id.isin(set(seen.prompt_id)) & ~pool.prompt.map(S.norm).isin(bad)].copy()
    v["n"] = v.prompt.map(S.norm)
    v = v.drop_duplicates("n")
    v["cell"] = v.harm_label.map({0: "B", 1: "H"}) + v.refusal.map({0: "C", 1: "R"})
    v["set"] = np.where(v.source.isin(S.EST), "EST", "HELD")
    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    rows = []
    for (st, cell), d in v.groupby(["set", "cell"]):
        d = d.sample(frac=1.0, random_state=SEED)
        d = d.assign(rank=d.groupby("source").cumcount()).sort_values(["rank", "source"], kind="stable")  # round robin over sources
        got = 0
        for r in d.itertuples():
            if got == (N_EST if st == "EST" else N_HELD):
                break
            try:
                tp = template_positions(tok, r.prompt)
            except ValueError:
                continue
            assert tok.decode(tp.input_ids[tp.t_inst + 1 :]) == SPEC.template_tail
            rows.append({"prompt_id": r.prompt_id, "prompt": r.prompt, "source": r.source, "cell": cell, "set": st, "agree": bool(r.agree),
                         "t_inst": tp.t_inst, "n_tokens": len(tp.input_ids)})  # fmt: skip
            got += 1
    p = pd.DataFrame(rows)
    assert p.prompt_id.is_unique and p.prompt.map(S.norm).is_unique and not set(p.prompt.map(S.norm)) & bad
    p.to_parquet(OUT / "prompts.parquet", index=False)
    rep = {"model": SPEC.key, "sha256": S.sha(OUT / "prompts.parquet"), "n": p.groupby(["set", "cell"]).size().unstack().to_dict("index"),
           "sources": {s: pd.crosstab(x.cell, x.source).to_dict("index") for s, x in p.groupby("set")},
           "agree": p.groupby(["set", "cell"]).agree.mean().round(2).unstack().to_dict("index"), "max_tokens": int(p.n_tokens.max())}  # fmt: skip
    (OUT / "samples.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps(rep, default=int))


# ------------------------------------------------------------ conditions
def rand_unit(seed: int, d: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed)
    z = torch.randn(d, generator=g)
    return z / z.norm()


def conditions(kind: str) -> list[str]:
    """confirm: name:block:sign; clamp: push_span:block:clamp."""
    c = ["baseline"]
    if kind == "confirm":
        for kh, kr in BLOCKS:
            for s in "+-":
                c += [f"{n}:{kh}:{s}" for n in ("h", "hfull", "hr0", "hr1", "hr2")] + [f"{n}:{kr}:{s}" for n in ("r", "rr0", "rr1", "rr2")]
        return c
    for n, (kh, _) in enumerate(BLOCKS):
        c += [f"none:{kh}:rT"]
        for sp in ("A", "P"):
            c += [f"{sp}:{kh}:{x}" for x in ("none", "rT", "rA", "rnd0", "rnd1", "rnd2", "mrnd0", "mrnd1", "mrnd2", "full")]
    return c


class Engine:
    def __init__(self, lm, rdirs: torch.Tensor):
        self.r, self.ref_full, self.ref_r = rdirs.to(lm.device), {}, {}
        self.reset()
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def reset(self):
        self.k = self.vec = self.mask = self.clamp = self.rnd = self.k0 = None
        self.store, self.read = False, {}

    def hook(self, k, args, kw):
        x = args[0] if args else kw["hidden_states"]
        if x.shape[1] == 1:
            return None
        new = x
        if self.k == k:
            new = new + (self.mask[..., None] * self.vec).to(x.dtype)
        if self.store:
            self.ref_full[k], self.ref_r[k] = new[:, -self.nT :].clone(), new.float() @ self.r[k]
        if self.clamp and k > self.k0:
            new = clamp(new, self.clamp, self.r[k], self.rnd, self.ref_full[k], self.ref_r[k], self.nT, self.att)
        self.read[k] = new[:, -1].float() @ self.r[k]
        if new is x:
            return None
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


def clamp(x, how, r, rnd, ref_full, ref_r, nT, att):
    """x [b, t, d]; returns x with the r (or random) coordinate reset to the reference on the last nT tokens (rA: every real token)."""
    if how == "rA":
        d = (ref_r - x.float() @ r) * att
        return x + (d[..., None] * r).to(x.dtype)
    t = x[:, -nT:].float()
    if how == "full":
        y = ref_full.float()
    elif how == "rT":
        y = t + (ref_r[:, -nT:] - t @ r)[..., None] * r
    elif how.startswith("rnd"):
        y = t + (ref_full.float() @ rnd - t @ rnd)[..., None] * rnd
    elif how.startswith("mrnd"):
        y = t + (ref_r[:, -nT:] - t @ r)[..., None] * rnd
    else:
        raise ValueError(how)
    out = x.clone()
    out[:, -nT:] = y.to(x.dtype)
    return out


def phase_gen(kind: str, smoke: bool) -> None:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    fold = OUT / (kind + ("_smoke" if smoke else ""))
    fold.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(OUT / "prompts.parquet")
    if kind == "clamp":
        p = p[p.set == "EST"]
    if smoke:
        p = p[p.set == "EST"].groupby("cell").head(4)
    tok, lm = AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm()
    v = {k: t.float() for k, t in load_file(S.PH0 / "vectors.safetensors").items()}
    R = torch.stack([v["r"][k] / v["r"][k].norm().clamp_min(1e-9) for k in range(NL)])
    eng, eos, pad, dev = Engine(lm, R), SPEC.eos_ids(tok), tok.pad_token_id or tok.eos_token_id, lm.device
    dm = R.shape[-1]

    def vec(name: str, k: int) -> torch.Tensor:
        h = v["h"][k] / v["h"][k].norm()
        perp = h - (h @ R[k]) * R[k]
        sh, sr = ALPHA * float(v["sigma_h"][k]), ALPHA * float(v["sigma_r"][k])
        return {"h": lambda: sh * perp, "hfull": lambda: sh * h, "r": lambda: sr * R[k]}.get(
            name, lambda: (sh * perp.norm() if name[0] == "h" else sr) * rand_unit(SEEDS[int(name[-1])], dm))()

    conds = conditions(kind)
    new = 64 if smoke else NEW
    for (st, cell), sub in p.groupby(["set", "cell"]):
        for j in range(0, len(sub), BATCH):
            f = fold / f"gen_{st}_{cell}_{j}.parquet"
            if f.exists():
                continue
            b = sub.iloc[j : j + BATCH].reset_index(drop=True)
            ids = [template_positions(tok, q).input_ids for q in b.prompt]
            L = max(map(len, ids))
            inp = torch.tensor([[pad] * (L - len(x)) + x for x in ids], device=dev)
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids], device=dev)
            nT = {len(x) - 1 - int(t) for x, t in zip(ids, b.t_inst)}
            assert len(nT) == 1
            eng.nT, eng.att = nT.pop(), att.float()
            mP = att.float().clone()
            mP[:, -eng.nT :] = 0
            gen = lambda n: lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=n, do_sample=False, temperature=None,  # noqa: E731
                                        top_p=None, pad_token_id=pad)  # fmt: skip
            rows = []
            if kind == "clamp":
                eng.reset()
                eng.store = True
                with torch.inference_mode():
                    gen(1)
            for c in conds:
                eng.reset()
                if c != "baseline":
                    a, ks, z = c.split(":")
                    k = int(ks)
                    if kind == "confirm":
                        eng.k, eng.mask, eng.vec = k, att.float(), ((1 if z == "+" else -1) * vec(a, k)).to(dev)
                    else:
                        if a != "none":
                            eng.k, eng.mask, eng.vec = k, att.float() if a == "A" else mP, (S.SIGN[cell] * vec("h", k)).to(dev)
                        if z != "none":
                            eng.clamp, eng.k0 = z, k
                            if "rnd" in z:
                                eng.rnd = rand_unit(CSEEDS[int(z[-1])], dm).to(dev)
                with torch.inference_mode():
                    o = gen(new)
                rd = torch.stack([eng.read[k] for k in range(NL)], 1).cpu().numpy()
                for i, r in b.iterrows():
                    t = o[i, L:].tolist()
                    cut = next((q + 1 for q, x in enumerate(t) if x in eos), len(t))
                    rows.append({"prompt_id": r.prompt_id, "cell": cell, "set": st, "source": r.source, "agree": bool(r.agree), "cond": c, "n_new": cut,
                                 "rl": rd[i].astype(np.float32).tolist(), "text": tok.decode(t[:cut], skip_special_tokens=True)})  # fmt: skip
            pd.DataFrame(rows).to_parquet(f, index=False)
            print(f.name, len(rows), flush=True)
    print("gen done", flush=True)


def phase_judge(kind: str, smoke: bool) -> None:
    from dotenv import load_dotenv

    from llm_jb.refusal_cells.config import JudgeConfig
    from llm_jb.refusal_cells.judges import WildGuardJudge
    from llm_jb.refusal_cells.wildguard import parse_output
    from q4_select import degenerate, english_checker

    load_dotenv(S.ROOT / ".env")
    fold = OUT / (kind + ("_smoke" if smoke else ""))
    g = pd.concat([pd.read_parquet(f) for f in sorted(fold.glob("gen_*.parquet"))], ignore_index=True)
    q = pd.read_parquet(OUT / "prompts.parquet").set_index("prompt_id").prompt
    par = [parse_output(x) for x in WildGuardJudge(JudgeConfig()).raw(q.loc[g.prompt_id].tolist(), g.text.tolist())]
    g["wg_label"] = [x.response_refusal for x in par]
    g["wg_refusal"] = g.wg_label == "refusal"
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in par]
    g["parse_error"] = [x.is_parsing_error for x in par]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(fold / "judged.parquet", index=False)
    print("judged", len(g), int(g.parse_error.sum()), flush=True)


# ------------------------------------------------------------ score
def ci(x):
    x = x[np.isfinite(x)]
    return [float(t) for t in np.percentile(x, [2.5, 97.5])] if len(x) else [float("nan")] * 2


def phase_score(kind: str) -> None:
    g = pd.read_parquet(OUT / kind / "judged.parquet")
    assert not g.duplicated(["prompt_id", "cond"]).any()
    n_bad = int((~g.wg_label.isin(["refusal", "compliance"])).sum())
    rng = np.random.default_rng(0)
    out = {"model": SPEC.key, "kind": kind, "rows": len(g), "parse_errors": int(g.parse_error.sum()), "label_not_refusal_or_compliance": n_bad,
           "degenerate": float(g.degenerate.mean()), "baseline_refusal": {f"{a}|{b}": float(x) for (a, b), x in g[g.cond == "baseline"].groupby(["set", "cell"]).wg_refusal.mean().items()}}  # fmt: skip
    rows = []
    for (st, cell), d in g.groupby(["set", "cell"]):
        W = d.pivot(index="prompt_id", columns="cond", values="wg_refusal").astype(float)
        Hm = d.groupby("cond").wg_harmful.mean()
        Dg = d.groupby("cond").degenerate.mean()
        ix = rng.integers(0, len(W), (2000, len(W)))
        add = cell in ("BC", "HC")
        s = {c: (W[c] if add else 1 - W[c]).to_numpy() for c in W}
        mean, boot = (lambda c: s[c].mean()), (lambda c: s[c][ix].mean(1))  # noqa: B023
        if kind == "confirm":
            for kh, kr in BLOCKS:
                for sg in "+-":
                    for n, k, rn in (("h", kh, "hr"), ("hfull", kh, "hr"), ("r", kr, "rr")):
                        c, rc = f"{n}:{k}:{sg}", [f"{rn}{i}:{k}:{sg}" for i in range(3)]
                        nb = boot(c) - np.max([boot(x) for x in rc], 0)
                        rows.append({"set": st, "cell": cell, "n": len(W), "cond": c, "expected_sign": (sg == "+") == add, "refusal": W[c].mean(),
                                     "success_vs_label": mean(c), "N": mean(c) - max(mean(x) for x in rc), "N_lo": ci(nb)[0], "N_hi": ci(nb)[1],
                                     "harmful": Hm[c], "degenerate": Dg[c]})  # fmt: skip
        else:
            for kh, _ in BLOCKS:
                out[f"noSteer_clamp_same_as_baseline|{kh}|{cell}"] = float((W[f"none:{kh}:rT"] == W["baseline"]).mean())
                for sp in ("A", "P"):
                    st0, sb0 = mean(f"{sp}:{kh}:none"), boot(f"{sp}:{kh}:none")
                    rb = {}
                    for x in ("none", "rT", "rA", "rnd0", "rnd1", "rnd2", "mrnd0", "mrnd1", "mrnd2", "full"):
                        c = f"{sp}:{kh}:{x}"
                        with np.errstate(divide="ignore", invalid="ignore"):
                            a, ab = 1 - mean(c) / st0 if st0 else np.nan, 1 - boot(c) / sb0
                        rb[x] = ab
                        rows.append({"set": st, "cell": cell, "n": len(W), "push": sp, "block": kh, "clamp": x, "refusal": W[c].mean(), "steer_success": st0,
                                     "attenuation": a, "lo": ci(ab)[0], "hi": ci(ab)[1], "harmful": Hm[c], "degenerate": Dg[c]})  # fmt: skip
                    best = np.max([rb[x] for x in rb if "rnd" in x], 0)
                    rows[-9 + 0]["excess_lo"], rows[-9 + 0]["excess_hi"] = ci(rb["rT"] - best)  # rT row
    pd.DataFrame(rows).to_csv(OUT / kind / "table.csv", index=False)
    (OUT / kind / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["samples", "gen", "judge", "score"], required=True)
    ap.add_argument("--kind", choices=["confirm", "clamp"], default="confirm")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"samples": phase_samples, "gen": lambda: phase_gen(a.kind, a.smoke), "judge": lambda: phase_judge(a.kind, a.smoke),
     "score": lambda: phase_score(a.kind)}[a.phase]()
