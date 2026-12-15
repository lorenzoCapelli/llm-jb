"""E-0190 (PLAN-028 phase 1): first-order map from a push at the input of block k to the downstream r readout, three models.

Readout (as E-0177 C3): projection on unit r(NL-1) at the input of the last block, last prompt token, prefill only.
Push (as E-0177): delta added at the input of block k on every real prompt token (plan022_meanabl.batches pmask), through a
forward pre-hook like scripts/plan025_pilot.py Hooks.
  g_p^(k) = d readout_p / d delta_k     (one backward gives every k < NL-1; delta at NL-1 is not read, as in Hooks)
Linear prediction of the aligned net shift of a push s * alpha * sigma * u (s = +1 BC/HC, -1 BR/HR):
  pred_p = alpha * sigma * (g_p^(l) - r_hat(NL-1)) . u / sigma_r(NL-1)
r_hat(NL-1) . u is the identity path at the last token, i.e. the direct geometric term of E-0181, removed from both the
prediction and the measured shift (measured_net = s * (r_push - r_base) / sigma_r - direct term, bf16 as applied).
Rules and outputs: experiments/E-0190-*/report.md. Plan: research/plans/active/PLAN-028-r-input-map.md.

    phases: inventory (CPU) | smoke (GPU) | grad (GPU) | dose (GPU) | score (CPU)
    LLMJB_MODEL=<model> PYTHONPATH=src:scripts /mounts/work/lorenzo/conda/envs/llm-jb/bin/python scripts/e0190_rmap.py --phase X
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import plan022_propgrid as PG
import plan022_sweep as S
from plan_model import SPEC

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "E-0190-plan-028-r-input-map-first-order-response-of-downstream-r-to"
W = Path("/mounts/work/lorenzo/llm-jb")
OUT = W / "e0190" / SPEC.key
K = SPEC.key
NL = SPEC.n_layers
BLOCK = {"llama3_8b_instruct": 11, "gemma2_9b_it": 16, "qwen25_7b_instruct_nosys": 16}[K]
SIGN = {"BC": 1.0, "HC": 1.0, "HR": -1.0, "BR": -1.0}
PH0_ORIG = S.PH0
COMP = W / "plan026/comparator" / K / "full/comparator.safetensors"
DOSES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
GB = 10  # rows per backward pass (sub-batch of an E-0177-style padded batch of 50)
NBOOT, SEED = 2000, 190
LIN_LO, LIN_HI, LIN_R = 0.67, 1.5, 0.5  # routing label only (report)

# Sources of measured per-prompt shifts. kind "rproj": rproj_<cell>_<j>.npz with [n, NL] readouts per condition;
# kind "readout": E-0188 readout.npz with the last-block readout per condition. vecs: vectors.safetensors folder of the arm.
SOURCES = {
    "E0177": dict(kind="rproj", dir=W / "plan025/wp6" / K / "full", vecs=PH0_ORIG, block=BLOCK),
    "E0189_zhao": dict(kind="rproj", dir=W / "plan029/zhao/zhao" / K / "full", vecs=W / "plan029/zhao/phase0" / K, block=BLOCK),
    "E0184_orig": dict(kind="rproj", dir=W / "plan028/nowjb/orig" / K / "full", vecs=PH0_ORIG, block=BLOCK),
    "E0184_nowjb": dict(kind="rproj", dir=W / "plan028/nowjb/nowjb" / K / "full", vecs=W / "plan028/nowjb/phase0" / K, block=BLOCK),
    "E0186": dict(kind="rproj", dir=W / "plan026/specbehav" / K / "full", vecs=PH0_ORIG, block=BLOCK,
                  prompts=W / "plan022/confirm" / K / "prompts.parquet"),  # Gemma: E-0175 pilot (same code)
}
# E-0188 (dev: Qwen only; conf: Llama and Qwen) is excluded: only sources available on all three models are used
# (DECISION Lorenzo, 2026-12-10). The "readout" kind stays supported for a later check.
DOSE_SAMPLE = SOURCES["E0177"]["dir"] / "prompts.parquet"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prompts_path(src: dict) -> Path:
    return src.get("prompts", src["dir"] / "prompts.parquet")


def load_prompts(path: Path) -> pd.DataFrame:
    """As plan022_behav.setup (EST rows, sorted by cell and prompt_id), so batches match the measured runs."""
    p = pd.read_parquet(path)
    if "set" in p.columns:
        p = p[p.set == "EST"]
    return p.sort_values(["cell", "prompt_id"]).reset_index(drop=True)


def directions(vecs: Path):
    """(Ut [NL, 2, d] unit (r, h perp r), sig [NL, 2] (sigma_h, sigma_r), randoms [3, d]) of one arm (plan022_propgrid)."""
    old = PG.S.PH0
    PG.S.PH0 = vecs
    try:
        Ut, sig, rnd, _ = PG.directions()
    finally:
        PG.S.PH0 = old
    return Ut, sig, rnd


def unit_vectors(vecs: Path, l: int) -> dict:
    """Unit push directions at block l available for this arm: h (= this arm's h perp r), rnd1-3, c, cc (comparator)."""
    Ut, sig, rnd = directions(vecs)
    u = {"h": Ut[l, 1], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    if COMP.exists():
        from safetensors.numpy import load_file

        comp = load_file(str(COMP))
        u["c"], u["cc"] = torch.tensor(comp["c_perp_r"][0]).float(), torch.tensor(comp["c_perp_rh"][0]).float()
    for k, v in u.items():
        assert abs(float(v.norm()) - 1) < 1e-3, k
    return {"u": u, "sigma_h": float(sig[l, 0])}


def parse_cond(name: str) -> tuple[str, float] | None:
    """'h_a8' / 'c_a12' (rproj) or 'h@8' (readout) -> (direction, alpha); None for base and composite conditions."""
    if name in ("base", "prompt_id", "cell") or "__" in name or "+" in name:
        return None
    d, a = name.split("@") if "@" in name else name.rsplit("_a", 1)
    return d, float(a)


def read_measured(src: dict) -> pd.DataFrame | None:
    """Long table: prompt_id, cell, cond, direction, alpha, r_base, r_push (raw last-block readouts)."""
    f = src["dir"]
    if not f.exists():
        return None
    rows = []
    if src["kind"] == "rproj":
        files = sorted(f.glob("rproj_*.npz"))
        if not files:
            return None
        for fz in files:
            cell = fz.name.split("_")[1]
            z = np.load(fz, allow_pickle=True)
            base = z["base"][:, NL - 1]
            for k in z.files:
                pc = parse_cond(k)
                if pc:
                    for pid, b, x in zip(z["prompt_id"], base, z[k][:, NL - 1]):
                        rows.append((pid, cell, k, *pc, float(b), float(x)))
    else:
        fz = f / "readout.npz"
        if not fz.exists():
            return None
        z = np.load(fz, allow_pickle=True)
        for k in z.files:
            pc = parse_cond(k)
            if pc:
                for pid, cell, b, x in zip(z["prompt_id"], z["cell"], z["base"], z[k]):
                    rows.append((pid, str(cell), k, *pc, float(b), float(x)))
    return pd.DataFrame(rows, columns=["prompt_id", "cell", "cond", "direction", "alpha", "r_base", "r_push"])


# ------------------------------------------------------------ inventory (CPU)
def phase_inventory() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inv, samples = {}, {}
    for name, src in SOURCES.items():
        e = {"dir": str(src["dir"]), "kind": src["kind"], "exists": src["dir"].exists()}
        m = read_measured(src)
        pp = prompts_path(src)
        e["prompts"] = str(pp) if pp.exists() else None
        if m is None:
            e["available"] = False
            inv[name] = e
            continue
        e["available"] = True
        e["n_prompts_measured"] = int(m.prompt_id.nunique())
        e["conditions"] = {c: int(n) for c, n in m.groupby("cond").size().items()}
        e["directions"] = sorted(m.direction.unique().tolist())
        e["alphas"] = sorted(m.alpha.unique().tolist())
        e["cells"] = {c: int(n) for c, n in m.drop_duplicates("prompt_id").groupby("cell").size().items()}
        vf = src["vecs"] / "vectors.safetensors"
        e["vectors"] = str(vf) if vf.exists() else None
        e["vectors_sha256"] = sha(vf) if vf.exists() else None
        need = set(m.direction)
        have = set(unit_vectors(src["vecs"], src["block"])["u"]) if vf.exists() else set()
        e["missing_vectors"] = sorted(need - have)
        if pp.exists():
            p = load_prompts(pp)
            e["prompts_sha256"] = sha(pp)
            e["n_prompts_file_est"] = len(p)
            e["measured_not_in_prompts"] = int((~m.prompt_id.drop_duplicates().isin(p.prompt_id)).sum())
            samples.setdefault(e["prompts_sha256"], {"path": str(pp), "ids": set(p.prompt_id), "sources": []})["sources"].append(name)
        inv[name] = e
    shas = list(samples)
    overlap = {f"{i}x{j}": len(samples[a]["ids"] & samples[b]["ids"]) for i, a in enumerate(shas) for j, b in enumerate(shas) if i < j}
    res = {"model": K, "block": BLOCK, "n_layers": NL, "comparator": str(COMP) if COMP.exists() else None,
           "sources": inv, "samples": [{"sha256": s, "path": samples[s]["path"], "n": len(samples[s]["ids"]),
                                         "sources": samples[s]["sources"]} for s in shas],
           "sample_overlap_prompt_ids": overlap, "dose_sample": str(DOSE_SAMPLE), "code_sha256": sha(Path(__file__))}  # fmt: skip
    (OUT / "inventory.json").write_text(json.dumps(res, indent=1))
    print(f"== {K} (block {BLOCK}, {NL} blocks)")
    for n, e in inv.items():
        if not e["available"]:
            print(f"  {n:12s} MISSING ({e['dir']})")
            continue
        print(f"  {n:12s} n={e['n_prompts_measured']:4d} dirs={','.join(e['directions'])} alphas={e['alphas']} "
              f"missing_vec={e['missing_vectors']} not_in_prompts={e.get('measured_not_in_prompts')}")  # fmt: skip
    for i, s in enumerate(res["samples"]):
        print(f"  sample {i}: n={s['n']} {s['sources']}")
    print("  overlap", overlap)


# ------------------------------------------------------------ model and hooks (GPU)
def load(fp32: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SPEC.hf_id)
    if fp32:
        kw = {"attn_implementation": SPEC.attn} if SPEC.attn else {}
        lm = AutoModelForCausalLM.from_pretrained(SPEC.hf_id, dtype=torch.float32, device_map={"": 0}, **kw).eval()
    else:
        lm = SPEC.load_lm()
    lm.requires_grad_(False)
    return tok, lm


class GradHooks:
    """Zero deltas at the input of every block k < NL-1 (on pmask tokens) and the readout at the input of block NL-1."""

    def __init__(self, lm, r_last: torch.Tensor):
        self.r, self.on, self.deltas, self.pmask, self.read = r_last, False, None, None, None
        for k, b in enumerate(lm.model.layers):
            b.register_forward_pre_hook(lambda m, a, kw, k=k: self.hook(k, a, kw), with_kwargs=True)

    def hook(self, k, args, kw):
        if not self.on:
            return None
        x = args[0] if args else kw["hidden_states"]
        if k == NL - 1:
            self.read = x[:, -1, :].float() @ self.r  # read before anything at this block, as Hooks.cache
            return None
        new = x + (self.pmask[..., None] * self.deltas[k][:, None, :]).to(x.dtype)
        if args:
            return (new, *args[1:]), kw
        kw["hidden_states"] = new
        return args, kw


def grad_rows(lm, G: GradHooks, ids, att, pm, rows: slice) -> torch.Tensor:
    """[n, NL-1, d] gradient of the readout w.r.t. a push at every block input, for the given rows of a padded batch."""
    i, a, m = ids[rows], att[rows], pm[rows]
    d = lm.config.hidden_size
    G.deltas = [torch.zeros(len(i), d, device=ids.device, requires_grad=True) for _ in range(NL - 1)]
    G.pmask, G.on = m, True
    try:
        with torch.enable_grad():
            lm(input_ids=i, attention_mask=a, position_ids=(a.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
            g = torch.autograd.grad(G.read.sum(), G.deltas)
    finally:
        G.on, G.deltas = False, None
    return torch.stack(g, 1).float().cpu()


def forward_readout(lm, H, ids, att, pm, push) -> np.ndarray:
    """[n, NL] r readout at every block input, last prompt token, under an optional push (l, vec): as plan025_wp6."""
    H.reset()
    H.mask, H.pmask = att.float(), pm
    H.cache = {"r": torch.zeros(len(ids), ids.shape[1], NL)}
    if push is not None:
        H.push = push
    with torch.inference_mode():
        lm(input_ids=ids, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0), use_cache=False, logits_to_keep=1)
    r = H.cache["r"][:, -1, :].numpy()
    H.reset()  # no cache left behind for a later gradient pass on a sub-batch
    return r


def setup_gpu(fp32: bool = False):
    import plan022_meanabl as MA
    import plan025_pilot as P

    tok, lm = load(fp32)
    Ut, sig, rnd = directions(PH0_ORIG)
    dev = lm.device
    H = P.Hooks(lm, {"r": Ut[:, 0].to(dev)}, {})
    G = GradHooks(lm, Ut[NL - 1, 0].to(dev))
    return MA, tok, lm, H, G, Ut, sig, rnd


# ------------------------------------------------------------ smoke (GPU): checks 1-4 of the report
def phase_smoke() -> None:
    fo = OUT / "smoke"
    fo.mkdir(parents=True, exist_ok=True)
    MA, tok, lm, H, G, Ut, sig, rnd = setup_gpu()
    dev, l = lm.device, BLOCK
    p = load_prompts(DOSE_SAMPLE)
    meas = read_measured(SOURCES["E0177"]).query("cond == 'h_a8'").set_index("prompt_id")
    sr = float(sig[NL - 1, 1])
    res, keep = {"model": K, "block": l}, {}
    first = {}
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        if cell in first:
            continue
        first[cell] = True
        ids, att = X[None]
        n = 4
        s = SIGN[cell]
        # check 1: base and h@8 readouts reproduce E-0177 (same padded batch, rows 0..n-1 sliced after padding)
        rb = forward_readout(lm, H, ids, att, pm, None)[:n, NL - 1]
        rh = forward_readout(lm, H, ids, att, pm, (l, (s * 8.0 * sig[l, 0] * Ut[l, 1]).to(dev)))[:n, NL - 1]
        pid = b.prompt_id.to_numpy()[:n]
        res.setdefault("check1_max_abs_diff_sigma_r", {})[cell] = {
            "base": float(np.max(np.abs(rb - meas.loc[pid, "r_base"].to_numpy())) / sr),
            "h@8": float(np.max(np.abs(rh - meas.loc[pid, "r_push"].to_numpy())) / sr)}  # fmt: skip
        # gradient: rows 0..n-1 together (check 4 reference) and row 0 alone
        g = grad_rows(lm, G, ids, att, pm, slice(0, n))
        g0 = grad_rows(lm, G, ids, att, pm, slice(0, 1))
        res.setdefault("check4_cos_row0_alone_vs_batched", {})[cell] = float(torch.nn.functional.cosine_similarity(g0[0, l], g[0, l], 0))
        keep[cell] = (pid, g[:, l].clone())
        # check 2: central finite differences along h and rnd1 at block l, raw readout units per unit of push norm
        for name, u in (("h", Ut[l, 1]), ("rnd1", rnd[0])):
            gu = (g[:, l] @ u).numpy()
            for a in (0.25, 0.5):
                v = a * float(sig[l, 0]) * u
                rp = forward_readout(lm, H, ids, att, pm, (l, v.to(dev)))[:n, NL - 1]
                rm = forward_readout(lm, H, ids, att, pm, (l, (-v).to(dev)))[:n, NL - 1]
                fd = (rp - rm) / (2 * a * float(sig[l, 0]))
                res.setdefault("check2_fd_over_grad", {}).setdefault(f"{name}@{a}", {})[cell] = (fd / gu).tolist()
                res.setdefault("check2_fd_and_grad_raw", {}).setdefault(f"{name}@{a}", {})[cell] = {"fd": fd.tolist(), "grad": gu.tolist()}
        print("smoke bf16", cell, flush=True)
    res["code_sha256"] = sha(Path(__file__))
    (fo / "smoke_bf16.json").write_text(json.dumps(res, indent=1))
    torch.save(keep, fo / "smoke_bf16_grads.pt")
    print("bf16 smoke saved; run --phase smoke32 for check 3", flush=True)


def phase_smoke32() -> None:
    """Check 3 in its own process: fp32 gradient on the same rows as the bf16 smoke, one row at a time."""
    fo = OUT / "smoke"
    res = json.loads((fo / "smoke_bf16.json").read_text())
    keep = torch.load(fo / "smoke_bf16_grads.pt", weights_only=False)
    p = load_prompts(DOSE_SAMPLE)
    MA, tok, lm, H, G, Ut, sig, rnd = setup_gpu(fp32=True)
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, lm.device, [None]):
        if cell not in keep or (cell in res.get("check3_cos_bf16_fp32", {})):
            continue
        ids, att = X[None]
        pid, gb = keep[cell]
        # one row at a time: fp32 weights (32 GB) leave no room for a multi-row backward
        g32 = torch.cat([grad_rows(lm, G, ids, att, pm, slice(i, i + 1))[:, BLOCK] for i in range(len(pid))])
        torch.cuda.empty_cache()
        res.setdefault("check3_cos_bf16_fp32", {})[cell] = torch.nn.functional.cosine_similarity(gb, g32, 1).tolist()
        res.setdefault("check3_norm_ratio_bf16_fp32", {})[cell] = (gb.norm(dim=1) / g32.norm(dim=1)).tolist()
        print("smoke fp32", cell, flush=True)
    res["code_sha256"] = sha(Path(__file__))
    (fo / "smoke.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "check2_fd_and_grad_raw"}, indent=1))


# ------------------------------------------------------------ gradients (GPU)
def phase_grad() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MA, tok, lm, H, G, Ut, sig, rnd = setup_gpu()
    done = set()
    for name, src in SOURCES.items():
        pp = prompts_path(src)
        if read_measured(src) is None or not pp.exists():
            continue
        tag = sha(pp)[:12]
        f = OUT / f"grad_{tag}.npz"
        if tag in done or f.exists():
            done.add(tag)
            continue
        p = load_prompts(pp)
        pids, cells, gl, gall = [], [], [], []
        for cell, j, b, X, pm, seqs in MA.batches(p, tok, lm.device, [None]):
            ids, att = X[None]
            for i0 in range(0, len(b), GB):
                g = grad_rows(lm, G, ids, att, pm, slice(i0, i0 + GB))
                gl.append(g[:, BLOCK].numpy().astype(np.float32))
                gall.append(g.numpy().astype(np.float16))
            pids += b.prompt_id.tolist()
            cells += [cell] * len(b)
            print("grad", tag, cell, j, flush=True)
        np.savez(f, prompt_id=np.array(pids, dtype=object), cell=np.array(cells), g_block=np.concatenate(gl),
                 g_all=np.concatenate(gall), block=BLOCK, prompts=str(pp), prompts_sha256=sha(pp))  # fmt: skip
        done.add(tag)
    meta = {"model": K, "block": BLOCK, "code_sha256": sha(Path(__file__)), "vectors_sha256": sha(PH0_ORIG / "vectors.safetensors"),
            "hooks_sha256": sha(ROOT / "scripts/plan025_pilot.py"), "batch_rows": GB}  # fmt: skip
    (OUT / "grad_meta.json").write_text(json.dumps(meta, indent=1))
    print("grad done", flush=True)


# ------------------------------------------------------------ dose grid (GPU), V6
def phase_dose() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MA, tok, lm, H, G, Ut, sig, rnd = setup_gpu()
    l, dev = BLOCK, lm.device
    p = load_prompts(DOSE_SAMPLE)
    vec = {"h": Ut[l, 1], **{f"rnd{j}": rnd[j - 1] for j in (1, 2, 3)}}
    for cell, j, b, X, pm, seqs in MA.batches(p, tok, dev, [None]):
        f = OUT / f"dose_{cell}_{j}.npz"
        if f.exists():
            continue
        ids, att = X[None]
        s = SIGN[cell]
        R = {"base": forward_readout(lm, H, ids, att, pm, None)}
        for u, v in vec.items():
            for a in DOSES:
                R[f"{u}_a{a:g}"] = forward_readout(lm, H, ids, att, pm, (l, (s * a * sig[l, 0] * v).to(dev)))
        np.savez(f, prompt_id=b.prompt_id.to_numpy(), **R)
        print(f.name, flush=True)
    (OUT / "dose_meta.json").write_text(json.dumps({"model": K, "block": l, "doses": DOSES, "code_sha256": sha(Path(__file__)),
                                                    "prompts_sha256": sha(DOSE_SAMPLE)}, indent=1))  # fmt: skip
    print("dose done", flush=True)


# ------------------------------------------------------------ score (CPU)
def phase_score() -> None:
    from safetensors.numpy import load_file

    sr = float(load_file(str(PH0_ORIG / "vectors.safetensors"))["sigma_r"][NL - 1])
    Ut, sig, _ = directions(PH0_ORIG)
    r_last = Ut[NL - 1, 0]
    grads = {}
    for f in OUT.glob("grad_*.npz"):
        z = np.load(f, allow_pickle=True)
        grads[str(z["prompts_sha256"])] = dict(zip(z["prompt_id"], z["g_block"]))
    srcs = dict(SOURCES)
    if list(OUT.glob("dose_*.npz")):
        srcs["V6_dose"] = dict(kind="rproj", dir=OUT, vecs=PH0_ORIG, block=BLOCK, prompts=DOSE_SAMPLE, glob="dose_")
    rng = np.random.default_rng(SEED)
    out = {"model": K, "block": BLOCK, "sources": {}}
    long = []
    for name, src in srcs.items():
        if name == "V6_dose":
            rows = []
            for fz in sorted(OUT.glob("dose_*.npz")):
                cell = fz.name.split("_")[1]
                z = np.load(fz, allow_pickle=True)
                for k in z.files:
                    pc = parse_cond(k)
                    if pc:
                        rows += [(pid, cell, k, *pc, float(b), float(x)) for pid, b, x in zip(z["prompt_id"], z["base"][:, NL - 1], z[k][:, NL - 1])]
            m = pd.DataFrame(rows, columns=["prompt_id", "cell", "cond", "direction", "alpha", "r_base", "r_push"])
        else:
            m = read_measured(src)
        pp = prompts_path(src)
        if m is None or not pp.exists() or sha(pp) not in grads:
            out["sources"][name] = "skipped (no measurements or no gradients)"
            continue
        g = grads[sha(pp)]
        uv = unit_vectors(src["vecs"], src["block"])
        m = m[m.prompt_id.isin(list(g))].copy()
        s = m.cell.map(SIGN).to_numpy()
        for d in m.direction.unique():
            u = uv["u"][d]
            sel = (m.direction == d).to_numpy()
            gu = np.array([float(np.asarray(g[q], np.float32) @ u.numpy()) for q in m.prompt_id[sel]])
            a = m.alpha.to_numpy()[sel]
            # direct geometric term of the push as applied (bf16, aligned), as E-0181 / E-0188 direct_terms
            direct = np.array([float(r_last @ (x * uv["sigma_h"] * u).to(torch.bfloat16).float()) for x in a])
            m.loc[sel, "pred"] = a * (uv["sigma_h"] * gu - float(r_last @ (uv["sigma_h"] * u))) / sr
            m.loc[sel, "meas"] = (s[sel] * (m.r_push.to_numpy()[sel] - m.r_base.to_numpy()[sel]) - direct) / sr
        m["source"] = name
        long.append(m)
    if not long:
        raise SystemExit("nothing to score: run grad first")
    L = pd.concat(long, ignore_index=True)
    L.drop(columns=["r_base", "r_push"]).to_parquet(OUT / "pred_vs_meas.parquet", index=False)

    def boot(df, f):
        cells = df.cell.to_numpy()
        idx = [np.concatenate([rng.choice(np.flatnonzero(cells == c), (cells == c).sum()) for c in sorted(set(cells))]) for _ in range(NBOOT)]
        x = np.array([f(df.iloc[i]) for i in idx])
        return [float(f(df)), *map(float, np.nanpercentile(x, [2.5, 97.5]))]

    ratio = lambda d: d.meas.mean() / d.pred.mean() if abs(d.pred.mean()) > 1e-9 else np.nan  # noqa: E731
    table = {}
    for (src, d, a), df in L.groupby(["source", "direction", "alpha"]):
        e = {"n": len(df), "pred_mean": boot(df, lambda x: x.pred.mean()), "meas_mean": boot(df, lambda x: x.meas.mean()),
             "ratio_meas_pred": boot(df, ratio), "pearson": float(np.corrcoef(df.pred, df.meas)[0, 1]),
             "spearman": float(df.pred.rank().corr(df.meas.rank())),
             "by_cell": {c: {"pred": float(x.pred.mean()), "meas": float(x.meas.mean()), "pearson": float(np.corrcoef(x.pred, x.meas)[0, 1])}
                         for c, x in df.groupby("cell")}}  # fmt: skip
        table[f"{src}|{d}|{a:g}"] = e
    out["table"] = table
    # M4: kappa_lin vs measured kappa, same source and prompts, against h at the same alpha
    kap = {}
    for src, df in L.groupby("source"):
        for (d, a), x in df.groupby(["direction", "alpha"]):
            hx = df[(df.direction == "h") & (df.alpha == 8.0)]
            if d == "h" or hx.empty:
                continue
            kap[f"{src}|{d}|{a:g}"] = {"kappa_lin": float(x.pred.mean() / hx.pred.mean()), "kappa_meas": float(x.meas.mean() / hx.meas.mean())}
    out["kappa_vs_h8_same_source"] = kap
    # cross-arm kappa on the shared E-0177 sample: Zhao arm h vs E-0177 h
    a8 = lambda s, d: L[(L.source == s) & (L.direction == d) & (L.alpha == 8.0)]  # noqa: E731
    if not a8("E0189_zhao", "h").empty and not a8("E0177", "h").empty:
        z, h = a8("E0189_zhao", "h"), a8("E0177", "h")
        out["kappa_zhao"] = {"kappa_lin": float(z.pred.mean() / h.pred.mean()), "kappa_meas": float(z.meas.mean() / h.meas.mean())}
    # M3: non-linear component of random pushes (measured - predicted), every source and dose
    out["random_nonlinear"] = {k: {"meas_minus_pred": v["meas_mean"][0] - v["pred_mean"][0], "meas": v["meas_mean"], "pred": v["pred_mean"]}
                               for k, v in table.items() if k.split("|")[1].startswith("rnd")}  # fmt: skip
    # M5: depth profile from g_all of the E-0177 sample (aligned prediction per unit alpha along h perp r(k) and r(k))
    fz = OUT / f"grad_{sha(DOSE_SAMPLE)[:12]}.npz"
    if fz.exists():
        z = np.load(fz, allow_pickle=True)
        ga = z["g_all"].astype(np.float32)  # [N, NL-1, d]
        prof = []
        rl = r_last.numpy()
        for k in range(1, NL - 1):
            hp, rk = Ut[k, 1].numpy(), Ut[k, 0].numpy()
            sh, srk = float(sig[k, 0]), float(sig[k, 1])
            prof.append({"block": k,
                         "h_perp_r_per_alpha": float((sh * (ga[:, k] @ hp - rl @ hp)).mean() / sr),
                         "r_per_alpha_sigma_r_k": float((srk * (ga[:, k] @ rk - rl @ rk)).mean() / sr)})  # fmt: skip
        out["depth_profile"] = prof
    # routing label (h perp r on the E-0177 sample: alpha 8 from V1, smaller doses from V6)
    def ok(key):
        e = table.get(key)
        return bool(e) and LIN_LO <= e["ratio_meas_pred"][1] and e["ratio_meas_pred"][2] <= LIN_HI and e["pearson"] >= LIN_R

    small = [k for k in table if k.startswith("V6_dose|h|") and float(k.split("|")[2]) <= 2]
    out["routing_label"] = ("LINEAR_AT_DOSE" if ok("E0177|h|8") else
                            "LINEAR_SMALL_DOSE_ONLY" if small and all(ok(k) for k in small) else "NONLINEAR")  # fmt: skip
    out["code_sha256"] = sha(Path(__file__))
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1))
    EXP.joinpath(f"metrics_{K}.json").write_text(json.dumps(out, indent=1))
    print(K, "routing:", out["routing_label"])
    for k, e in table.items():
        print(f"  {k:28s} n={e['n']:4d} pred {e['pred_mean'][0]:+.2f} meas {e['meas_mean'][0]:+.2f} "
              f"ratio {e['ratio_meas_pred'][0]:.2f} [{e['ratio_meas_pred'][1]:.2f}, {e['ratio_meas_pred'][2]:.2f}] r {e['pearson']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["inventory", "smoke", "smoke32", "grad", "dose", "score"])
    a = ap.parse_args()
    {"inventory": phase_inventory, "smoke": phase_smoke, "smoke32": phase_smoke32, "grad": phase_grad, "dose": phase_dose, "score": phase_score}[a.phase]()
