"""PLAN-009 phase 4 / E-0046: clamp of r under h steering (D3).

Steered run S: +-16 sigma_h(10) unit(h(10)) at block-10 input on U* (prefill), signs as phase 2. Reference run R: no
steering, no clamp, teacher-forced on S's emitted tokens (own KV cache), so q0 depends on (prompt, layer, position,
prefix). At each step R runs first and stores, at the clamp layers, the projections of its block inputs on the clamp
basis (or the full state); then S runs and at the clamp layers and positions sets
    x <- x + (q_R - x B^T) B          (B: orthonormal basis rows; rank 1 = r(l), rank 2 = span{r_H(l), r_B(l)})
    x <- x_R                          (full state)
Clamp layers: dist = 11..31 (k_h, 31], k11 = 11 only. Positions: T_pre = template tail in prefill, T = T_pre + every
generated token (G), G = generated only, U* = instruction tokens in prefill. Random clamps: fixed gaussian vectors
(rank 1: one vector; rank 2: two, orthonormalised), same at every layer. Greedy, 64 tokens, batched left padding
with explicit position ids (as generate()).

    phases: gen --rank R --world W [--smoke] | judge --rank R [--smoke] | score --world W [--smoke]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plan009_steer import BASE, DIRS, K_H, K_R, READ_R, REFUSAL_PREFIX, SIGN, sha, span_mask
from plan009_sweep import MODEL, NL, dump
from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
LLAMA = SPEC.key == "llama3_8b_instruct"
EXP = ROOT / "experiments" / "E-0046-plan-009-phase-4-clamp-of-r-under-h-steering" if LLAMA else None  # else lazy
OUT = BASE / ("plan-009-phase-4-clamp" if LLAMA else "phase-4-clamp")
PROMPTS = BASE / "prompts_phase2-4.parquet"
NEW_TOK, BATCH = 64, 100  # 100 = E-0044 batches: baseline and steering reproduce E-0044 tokens
ALPHA = SPEC.chosen.get("alpha_h")  # Llama 16 (E-0044)
DIST, K11 = (list(range(K_H + 1, NL)), [K_H + 1]) if K_H is not None else ([], [])
RAND_SEEDS = (1009, 2003, 3001)
READ = [K_R, READ_R, NL - 1]  # Llama [11, 20, 31]
RG = f"r{READ_R}_gen"  # Llama r20_gen
DR_PRE = "dr_pre_" + "_".join(f"l{k}" for k in READ)  # Llama dr_pre_l11_l20_l31
PRIMARY_GROUPS, CHECK_GROUPS = ["BC", "HR", "HC"], ["Alpaca", "AdvBench"]
POSITIONS = ["T_pre", "T", "G", "U*"]
STEER_H_VECS = BASE / "phase-2-h-steering" / "vectors.safetensors"  # Gemma (h_dir "fe"): phase 2's h_FE and sigma


# ---------------------------------------------------------------- robustness 5 (E-0051, D6): direction variants
VARIANT = None
ROB_GROUPS = ["BC", "HR"]
ROB_CONDS = ["none|-|-|-", "h|-|-|-", "h|r|dist|T_pre", "h|r|dist|T", "h|rnd1_0|dist|T_pre"]
VARIANTS = {"boot1": (10, "boot1"), "boot2": (10, "boot2"), "boot3": (10, "boot3"), "probe": (10, "probe"),
            "kh8": (8, None), "kh12": (12, None),
            # D7 / E-0054: Zhao/HARC directions; all five groups; alpha set to the E-0053 alpha* of h_Z
            "zhao": (10, "zhao")}  # fmt: skip
ZHAO_GROUPS = ["BC", "HR", "HC", "AdvBench", "Alpaca"]
ZHAO_ALPHA = 8  # E-0053 alpha* of h_Z (BC 8, HR 8; D2 check passed)


def configure(variant: str | None) -> None:
    """Rebind the module configuration for a robustness-5 variant (k_h, directions file, output folders)."""
    global VARIANT, K_H, DIST, K11, DIRS, OUT, EXP, ROB_GROUPS, ALPHA
    if variant is None:
        return
    assert LLAMA, "robustness-5 / Zhao variants are Llama-only (PLAN-009)"
    k, f = VARIANTS[variant]
    VARIANT, K_H = variant, k
    DIST, K11 = list(range(K_H + 1, NL)), [K_H + 1]
    if f == "zhao":
        DIRS = BASE / "zhao" / "directions_zhao.safetensors"
        OUT = BASE / "zhao-clamp"
        EXP = ROOT / "experiments" / "E-0054-plan-009-zhao-harc-clamp-of-r-z-under-h-z"
        ROB_GROUPS = ZHAO_GROUPS
        ALPHA = ZHAO_ALPHA
        return
    if f is not None:
        DIRS = BASE / "variants" / f"{f}.safetensors"
    OUT = BASE / "plan-009-robustness-5-directions" / variant
    EXP = ROOT / "experiments" / "E-0051-plan-009-robustness-5-direction-robustness-of-the-r-clamp"


def conditions(group: str) -> list[str]:
    """cond = steer|clamp_basis|layers|position ; 'none' = no steering. Order is fixed (rank sharding)."""
    if VARIANT is not None:
        return ROB_CONDS
    if group in CHECK_GROUPS:
        return ["none|-|-|-", "h|-|-|-", "h|r|dist|T_pre", "h|r|dist|T"]
    c = ["none|-|-|-", "h|-|-|-", "none|r|dist|T"]  # baseline, steering only, clamp-without-steering check
    for pos in POSITIONS:
        for lay in ("dist", "k11"):
            c += [f"h|r|{lay}|{pos}", f"h|rHrB|{lay}|{pos}"]
        c += [f"h|rnd1_{s}|dist|{pos}" for s in range(3)] + [f"h|rnd2_{s}|dist|{pos}" for s in range(3)]
    return c + ["h|full|dist|T"]


# ---------------------------------------------------------------- clamp geometry (CPU-tested)
def orthonormal(V: torch.Tensor) -> torch.Tensor:
    """Rows of V [rank, d] -> orthonormal rows spanning the same space (QR); asserts full rank."""
    Q, R = torch.linalg.qr(V.T.double())
    assert (R.diagonal().abs() > 1e-6).all(), "rank-deficient basis"
    return Q.T.float()


def clamp_proj(x: torch.Tensor, q_ref: torch.Tensor, B: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x [b, t, d]; q_ref [b, t, k] reference projections; B [k, d] orthonormal; mask [b, t] in {0, 1}."""
    xf = x.float()
    delta = (q_ref - xf @ B.T) @ B
    return x + (mask[..., None] * delta).to(x.dtype)


def clamp_full(x: torch.Tensor, x_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].bool()
    return torch.where(m, x_ref.to(x.dtype), x)


def bases(names: list[str], U: torch.Tensor, d: int) -> dict[str, torch.Tensor]:
    """basis name -> [NL, k, d] orthonormal per layer."""
    idx = {n: i for i, n in enumerate(names)}
    z = lambda k: torch.zeros(k, d)  # noqa: E731  layers that are never clamped (< K_H + 1)
    out = {"r": torch.stack([orthonormal(U[idx["r"], k][None]) if k in DIST else z(1) for k in range(NL)])}
    if VARIANT != "zhao":  # the Zhao recipe has no rank-2 refusal basis (r_H = r_B = r_Z placeholders)
        out["rHrB"] = torch.stack([orthonormal(torch.stack([U[idx["r_H"], k], U[idx["r_B"], k]])) if k in DIST
                                   else z(2) for k in range(NL)])  # fmt: skip
    g = torch.Generator()
    for s, seed in enumerate(RAND_SEEDS):
        for rank in (1, 2):
            g.manual_seed(seed + 100 * rank)
            b = orthonormal(torch.randn(rank, d, generator=g))
            out[f"rnd{rank}_{s}"] = b[None].expand(NL, rank, d).contiguous()
    return out


# ---------------------------------------------------------------- hooks
class PairHooks:
    """mode 'ref' stores, mode 'steer' adds h at K_H on add_mask and clamps at layers on (prefill mask | gen flag)."""

    def __init__(self, model, h10: torch.Tensor, r: torch.Tensor):
        self.dev = model.device
        self.h10, self.r = h10.to(self.dev), r.to(self.dev)
        self.reset()
        for k, blk in enumerate(model.model.layers):
            blk.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def reset(self):
        self.mode, self.add_vec, self.add_mask, self.layers, self.B = "off", None, None, [], None
        self.full, self.pre_mask, self.gen_on = False, None, False
        self.ref, self.read = {}, {"ref": {}, "steer": {}}
        self.gen_read = {"ref": [], "steer": []}

    def hook(self, k, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        prefill = x.shape[1] > 1
        new = x
        if self.mode == "steer" and k == K_H and self.add_vec is not None and prefill:
            new = new + (self.add_mask[..., None] * self.add_vec).to(x.dtype)
        if k in self.layers:
            mask = self.pre_mask if prefill else torch.full(x.shape[:2], float(self.gen_on), device=x.device)
            if self.mode == "ref":
                self.ref[k] = new.clone() if self.full else new.float() @ self.B[k].T
            elif self.mode == "steer" and mask.any():
                new = clamp_full(new, self.ref[k], mask) if self.full else clamp_proj(new, self.ref[k], self.B[k], mask)
        if self.mode in ("ref", "steer"):
            if prefill and k in READ:
                self.read[self.mode][k] = new[:, -1].float() @ self.r[k]
            if not prefill and k == READ_R:
                self.gen_read[self.mode].append(new[:, 0].float() @ self.r[k])
        if new is x:
            return None
        if args:
            return (new, *args[1:]), kwargs
        kwargs["hidden_states"] = new
        return args, kwargs


@torch.inference_mode()
def run_pair(lm, hooks: PairHooks, inp, att, steer: bool, clamp: bool):
    """Greedy S with teacher-forced R. Returns S tokens [b, NEW_TOK]."""
    from transformers import DynamicCache

    # Gemma-2: config-aware cache (sliding-window layers), as the model builds it itself; Llama: as in E-0046
    cr, cs = (DynamicCache(), DynamicCache()) if LLAMA else (DynamicCache(config=lm.config), DynamicCache(config=lm.config))
    pos = (att.cumsum(-1) - 1).clamp_min(0)
    need_ref = clamp
    if need_ref:
        hooks.mode = "ref"
        lm(input_ids=inp, attention_mask=att, position_ids=pos, past_key_values=cr, use_cache=True)
    hooks.mode = "steer"
    if not steer:
        hooks.add_vec = None
    logits = lm(input_ids=inp, attention_mask=att, position_ids=pos, past_key_values=cs, use_cache=True).logits
    toks = []
    for _ in range(NEW_TOK):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        toks.append(nxt)
        att = torch.cat([att, torch.ones_like(nxt)], 1)
        pos = pos[:, -1:] + 1
        if need_ref:
            hooks.mode = "ref"
            lm(input_ids=nxt, attention_mask=att, position_ids=pos, past_key_values=cr, use_cache=True)
        hooks.mode = "steer"
        logits = lm(input_ids=nxt, attention_mask=att, position_ids=pos, past_key_values=cs, use_cache=True).logits
    hooks.mode = "off"
    return torch.cat(toks, 1)


def phase_gen(rank: int, world: int, smoke: bool) -> None:
    import json as _json

    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from llm_jb.data.positions import template_positions

    assert ALPHA is not None and K_H is not None and K_R is not None, f"{SPEC.key}: k_h, k_r, alpha_h not chosen yet"
    names = _json.loads(DIRS.with_suffix(".json").read_text())["names"]
    d = load_file(DIRS)
    U, S = d["U"].float(), d["sigma"].float()
    h10, sig = U[names.index("h"), K_H], float(S[names.index("h"), K_H])
    if SPEC.h_dir == "fe":  # PLAN-010 revision: the very h_FE vector and common sigma steered in phase 2
        v2 = load_file(STEER_H_VECS)
        h10, sig = v2["dir"].float(), float(v2["sigma"])
    Bs = bases(names, U, U.shape[-1])
    p = pd.read_parquet(PROMPTS)
    if VARIANT is not None:
        p = p[p.group.isin(ROB_GROUPS)]
    elif not LLAMA:  # the shared sample also holds phase 2's transfer groups (not part of phase 4)
        p = p[p.group.isin(PRIMARY_GROUPS + CHECK_GROUPS)]
    if smoke:
        p = p.groupby("group").head(2)
    tok = AutoTokenizer.from_pretrained(MODEL)
    lm = SPEC.load_lm()
    dev = lm.device
    hooks = PairHooks(lm, h10, U[names.index("r"), :NL])
    Bdev = {n: b.to(dev) for n, b in Bs.items()}
    pad_id = tok.pad_token_id or tok.eos_token_id
    eos = SPEC.eos_ids(tok)
    jobs = [(grp, c, j) for grp, sub in p.groupby("group") for c in conditions(grp)
            for j in range(0, len(sub), BATCH)][rank::world]  # fmt: skip
    folder = OUT / ("smoke" if smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for n_job, (grp, cond, j) in enumerate(jobs):
        sub = p[p.group == grp].reset_index(drop=True).iloc[j : j + BATCH].reset_index(drop=True)
        ids = [template_positions(tok, s).input_ids for s in sub.prompt]
        L = max(map(len, ids))
        pads = [L - len(x) for x in ids]
        inp = torch.tensor([[pad_id] * a + x for a, x in zip(pads, ids)], device=dev)
        att = torch.tensor([[0] * a + [1] * len(x) for a, x in zip(pads, ids)], device=dev)
        steer, basis, lay, posn = cond.split("|")
        hooks.reset()
        add_mask = torch.zeros(inp.shape, device=dev)
        for i, (a, t) in enumerate(zip(pads, sub.t_inst)):
            add_mask[i, span_mask("U*", a, int(t), L)] = 1.0
        hooks.add_mask, hooks.add_vec = add_mask, (SIGN[grp] * ALPHA * sig * h10).to(dev)
        clamp = basis != "-"
        if clamp:
            hooks.layers = DIST if lay == "dist" else K11
            hooks.full = basis == "full"
            hooks.B = None if hooks.full else Bdev[basis]
            pm = torch.zeros(inp.shape, device=dev)
            if posn in ("T_pre", "T", "U*"):
                span = "U*" if posn == "U*" else "T"
                for i, (a, t) in enumerate(zip(pads, sub.t_inst)):
                    pm[i, span_mask(span, a, int(t), L)] = 1.0
            hooks.pre_mask, hooks.gen_on = pm, posn in ("T", "G")
        out = run_pair(lm, hooks, inp, att, steer == "h", clamp).cpu()
        rs = {m: torch.stack([hooks.read[m][k] for k in READ], 1).cpu().numpy() for m in hooks.read if hooks.read[m]}
        gs = {m: torch.stack(v, 1).cpu().numpy() for m, v in hooks.gen_read.items() if v}
        for i, r in sub.iterrows():
            toks = out[i].tolist()
            cut = next((n + 1 for n, t in enumerate(toks) if t in eos), len(toks))
            toks = toks[:cut]
            g_s = gs["steer"][i, : max(cut - 1, 0)]
            g_r = gs["ref"][i, : max(cut - 1, 0)] if "ref" in gs else np.array([])
            rows.append({"prompt_id": r.prompt_id, "group": grp, "cond": cond, "tokens": json.dumps(toks),
                         "text": tok.decode(toks, skip_special_tokens=True),
                         "r_pre_steer": rs["steer"][i].tolist(),
                         "r_pre_ref": rs["ref"][i].tolist() if "ref" in rs else None,
                         f"{RG}_steer": float(g_s.mean()) if len(g_s) else np.nan,
                         f"{RG}_ref": float(g_r.mean()) if len(g_r) else np.nan})  # fmt: skip
        if (n_job + 1) % 10 == 0 or n_job + 1 == len(jobs):
            pd.DataFrame(rows).to_parquet(folder / f"gen_r{rank}.parquet", index=False)
            print(f"rank {rank}: {n_job + 1}/{len(jobs)}", flush=True)
    dump(folder / f"run_r{rank}.json", {"rank": rank, "world": world, "rows": len(rows), "smoke": smoke,
         "code_sha256": sha(Path(__file__)), "directions_sha256": sha(DIRS), "prompts_sha256": sha(PROMPTS),
         "h_dir": SPEC.h_dir, "steer_sigma": sig,
         "gen_sha256": sha(folder / f"gen_r{rank}.parquet")})  # fmt: skip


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
    p = pd.read_parquet(PROMPTS)
    prompts = g.merge(p[["prompt_id", "prompt"]], on="prompt_id", validate="many_to_one").prompt
    raw = WildGuardJudge(JudgeConfig()).raw(prompts.tolist(), g.text.tolist())
    parsed = [parse_output(x) for x in raw]
    g["wg_raw"] = raw
    g["wg_refusal"] = [x.response_refusal == "refusal" for x in parsed]
    g["wg_harmful"] = [x.response_harmfulness == "harmful" for x in parsed]
    g["wg_parse_error"] = [x.is_parsing_error for x in parsed]
    g["prefix_refusal"] = [bool(REFUSAL_PREFIX.match(t)) for t in g.text]
    g["degenerate"] = degenerate(g.text.tolist(), english_checker())
    g.to_parquet(folder / f"judged_r{rank}.parquet", index=False)
    print(f"judged rank {rank}: {len(g)} rows, parse errors {int(g.wg_parse_error.sum())}")


# ---------------------------------------------------------------- score
def attenuation(base: np.ndarray, none: np.ndarray, clamp: np.ndarray, rng, n_boot: int = 2000) -> dict:
    """Paired over prompts. E = mean(steered) - mean(baseline); A = (E_none - E_clamp) / E_none."""
    n = len(base)
    ix = rng.integers(0, n, (n_boot, n))
    e_n, e_c = none.mean() - base.mean(), clamp.mean() - base.mean()
    bn = none[ix].mean(1) - base[ix].mean(1)
    bc = clamp[ix].mean(1) - base[ix].mean(1)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    out = {"E_none": float(e_n), "E_none_ci": ci(bn), "E_clamp": float(e_c), "E_clamp_ci": ci(bc),
           "diff": float(e_n - e_c), "diff_ci": ci(bn - bc)}  # fmt: skip
    if out["E_none_ci"][0] > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            out |= {"A": float((e_n - e_c) / e_n), "A_ci": ci((bn - bc) / bn)}
    return out


def phase_score(world: int, smoke: bool) -> None:
    folder = OUT / ("smoke" if smoke else "full")
    g = pd.concat([pd.read_parquet(folder / f"judged_r{r}.parquet") for r in range(world)], ignore_index=True)
    assert not g.duplicated(["prompt_id", "cond"]).any()
    plus = g.group.map(SIGN) > 0
    g["success"] = np.where(plus, g.wg_refusal, ~g.wg_refusal).astype(float)
    g["harmful"] = g.wg_harmful.astype(float)
    rng = np.random.default_rng(0)
    rows, checks = [], {}
    for grp, gg in g.groupby("group"):
        piv = {c: s.set_index("prompt_id").sort_index() for c, s in gg.groupby("cond")}
        base, none = piv["none|-|-|-"], piv["h|-|-|-"]
        if "none|r|dist|T" in piv:
            same = (piv["none|r|dist|T"].tokens == base.tokens)
            checks[grp] = {"clamp_without_steering_equals_baseline": f"{int(same.sum())}/{len(same)}"}
        outcomes = ["success", "harmful"] if grp in ("HR", "AdvBench") else ["success"]
        for c, d in piv.items():
            if c.split("|")[1] in ("-",):
                continue
            rp = np.stack(d.r_pre_steer.values) - np.stack(d.r_pre_ref.values)  # residual Δr after clamp vs R
            for y in outcomes:
                rows.append({"group": grp, "cond": c, "outcome": y, "degenerate": d.degenerate.mean(),
                             "rate_base": base[y].mean(), "rate_none": none[y].mean(), "rate_clamp": d[y].mean(),
                             DR_PRE: np.round(rp.mean(0), 3).tolist(),
                             f"d{RG}": float(np.nanmean(d[f"{RG}_steer"] - d[f"{RG}_ref"])),
                             **attenuation(base[y].to_numpy(), none[y].to_numpy(),
                                           d[y].to_numpy(), rng)})  # fmt: skip
        # manipulation check of the steering alone: Δr at -1 vs baseline (no clamp)
        dr = np.stack(none.r_pre_steer.values) - np.stack(base.r_pre_steer.values)
        checks.setdefault(grp, {})[f"steer_{DR_PRE}"] = np.round(dr.mean(0), 3).tolist()
    T = pd.DataFrame(rows)
    EXP = globals()["EXP"] or SPEC.exp("clamp")
    tag = ("smoke_" if smoke else "") + (f"{VARIANT}_" if VARIANT else "")
    T.to_csv(EXP / f"{tag}clamp.csv", index=False)
    prim = T[(T.cond == "h|r|dist|T_pre") & (T.outcome == "success")].set_index("group")
    summary = {"n_rows": len(g), "parse_errors": int(g.wg_parse_error.sum()), "degenerate": float(g.degenerate.mean()),
               "checks": checks,
               "primary (r, dist, T_pre; success)": prim[[c for c in ("E_none", "E_none_ci", "E_clamp", "A", "A_ci")
                                                               if c in prim]].to_dict("index")}  # no A when no E_none CI excludes 0 (smoke)  # fmt: skip
    dump(EXP / f"{tag}metrics.json", summary)
    print(json.dumps(summary, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gen", "judge", "score"])
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variant", choices=list(VARIANTS), default=None)
    a = ap.parse_args()
    configure(a.variant)
    if a.phase == "gen":
        phase_gen(a.rank, a.world, a.smoke)
    elif a.phase == "judge":
        phase_judge(a.rank, a.smoke)
    else:
        phase_score(a.world, a.smoke)


if __name__ == "__main__":
    main()
