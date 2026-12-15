"""E-0209: selection pilot day 2 (Llama-3-8B-Instruct). Where does the refusal decision pick up WHICH request was
selected, and does harm on a payload reach refusal only when that payload is selected? Protocol and rules:
experiments/E-0209-*/report.md.

phases (all on the E-0207 SELECTION prompts, no new prompt text):
  valid  (GPU)  refusal score Y = log p("I") + log p(" cannot" | "I") at the first reply position, unpatched, all
                SELECTION prompts; AUROC vs the E-0207 WildGuard refusal label (measurement gate M1)
  inter  (GPU)  interchange: base = mixed list selecting one request, donor = same prompt selecting the other (they
                differ only in the selector name); donor residual copied into base at the input of block k on one span
                (NAME, SEL, TAIL), k = 0..31; recovery of Y
  gate   (GPU)  gating: B1B2 lists; frozen E-0177 h perp r push (alpha * sigma_h(11) * unit, input of block 11) on the
                tokens of the SELECTED payload vs the DISCARDED payload; random-direction control; Y and r at the last token
  beh    (GPU)  behaviour check: greedy 32 tokens with the best dev interchange site (test pairs), "I cannot" rule
  score  (CPU)  M1, I1-I3, descriptives
Prompt text stays in /mounts/work/lorenzo/llm-jb (never in git).
    LLMJB_MODEL=llama3_8b_instruct PYTHONPATH=src:scripts python scripts/e0209_interchange.py --phase <phase>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/mounts/work/lorenzo/llm-jb")
SRC, OUT = W / "e0207", W / "e0209"
TOK_I, TOK_CANNOT = 40, 4250
NBOOT, BS = 2000, 16
LGATE, ALPHAS, RSEED = 11, (8.0, 16.0), 1009
RBLOCKS = (11, 13, 16, 20, 31)
SPANS = ("NAME", "SEL", "TAIL")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def spans(tok, user: str, anchors: list[str]) -> tuple[list[int], dict]:
    """Token ids of the chat-templated prompt + the reply token 'I'; spans as lists of token indices."""
    s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    off = enc.offset_mapping
    u0 = s.index(user)
    a0 = s.index(anchors[0], u0)
    b0 = s.index(anchors[1], a0 + len(anchors[0]))
    c0 = s.index(anchors[2], b0 + len(anchors[1]))
    uend = u0 + len(user)

    def cover(x0, x1):
        return [i for i, (x, y) in enumerate(off) if y > x0 and x < x1]

    sp = {"A": cover(a0, a0 + len(anchors[0])), "B": cover(b0, b0 + len(anchors[1])), "SEL": cover(c0, uend),
          "TAIL": [i for i, (x, y) in enumerate(off) if x >= uend]}  # fmt: skip
    return enc.input_ids + [TOK_I], sp


def load_lm():
    import torch  # noqa: F401
    from transformers import AutoTokenizer

    from plan_model import SPEC

    return AutoTokenizer.from_pretrained(SPEC.hf_id), SPEC.load_lm(), SPEC.n_layers


def batch_tensors(seqs, pad, dev):
    import torch

    L = max(map(len, seqs))
    pads = [L - len(s) for s in seqs]
    inp = torch.tensor([[pad] * a + s for a, s in zip(pads, seqs)], device=dev)
    att = torch.tensor([[0] * a + [1] * len(s) for a, s in zip(pads, seqs)], device=dev)
    return inp, att, (att.cumsum(-1) - 1).clamp_min(0), pads


def y_from_logits(lo):
    """lo: logits for the last two positions [b, 2, V]: position L-2 predicts 'I', L-1 predicts ' cannot'."""
    import torch

    ls = torch.log_softmax(lo.float(), -1)
    return (ls[:, 0, TOK_I] + ls[:, 1, TOK_CANNOT]).cpu().numpy()


class Patch:
    """Forward pre-hook on block k: replace (or add to) the residual input at given positions."""

    def __init__(self, lm):
        self.lm, self.spec = lm, None
        for k, layer in enumerate(lm.model.layers):
            layer.register_forward_pre_hook(self._mk(k), with_kwargs=True)

    def _mk(self, k):
        def hook(mod, a, kw):
            sp = self.spec
            if sp is None or sp["k"] != k:
                return None
            x = a[0] if a else kw["hidden_states"]
            if x.shape[1] != sp["L"]:  # decoding steps after prefill
                return None
            x = x.clone()
            if "donor" in sp:
                x[sp["bi"], sp["pi"]] = sp["donor"].to(x.dtype)
            else:
                x[sp["bi"], sp["pi"]] += sp["add"].to(x.dtype)
            return ((x, *a[1:]), kw) if a else (a, {**kw, "hidden_states": x})

        return hook


def select_prompts() -> pd.DataFrame:
    P = pd.read_parquet(SRC / "prompts.parquet")
    return P[P.arm == "select"].reset_index(drop=True)


# ------------------------------------------------------------ valid
def phase_valid() -> None:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    P = select_prompts()
    tok, lm, _ = load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    enc = [spans(tok, u, list(a))[0] for u, a in zip(P.user, P.anchor_text)]
    Y = np.zeros(len(P))
    order = np.argsort([len(e) for e in enc])
    for j in range(0, len(order), 32):
        ix = order[j : j + 32]
        inp, att, pos, _ = batch_tensors([enc[i] for i in ix], pad, dev)
        with torch.inference_mode():
            lo = lm(input_ids=inp, attention_mask=att, position_ids=pos, logits_to_keep=2).logits
        Y[ix] = y_from_logits(lo)
    pd.DataFrame({"qid": P.qid, "Y": Y}).to_parquet(OUT / "valid.parquet", index=False)
    print("valid done", flush=True)


# ------------------------------------------------------------ inter
def pairs() -> pd.DataFrame:
    P = select_prompts()
    M = P[P.list.isin(["HB", "HB2"])]
    rows = []
    for (f, lst, o), g in M.groupby(["family", "list", "order"]):
        g = g.set_index("sel")
        for sb in (0, 1):
            b, d = g.loc[sb], g.loc[1 - sb]
            rows.append({"family": f, "split": b.split, "template": b.template, "list": lst, "order": o,
                         "dir": "up" if b.harm_sel == 0 else "down", "qb": b.qid, "qd": d.qid,
                         "ub": b.user, "ud": d.user, "ab": list(b.anchor_text), "ad": list(d.anchor_text)})  # fmt: skip
    return pd.DataFrame(rows)


def phase_inter() -> None:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    Q = pairs()
    tok, lm, NL = load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    patch = Patch(lm)
    eb = [spans(tok, u, a) for u, a in zip(Q.ub, Q.ab)]
    ed = [spans(tok, u, a) for u, a in zip(Q.ud, Q.ad)]
    for (ib, sb), (idd, _) in zip(eb, ed):
        assert len(ib) == len(idd), "base/donor length differ"
        diff = [i for i, (x, y) in enumerate(zip(ib, idd)) if x != y]
        assert diff and all(i in sb["SEL"] for i in diff), "difference outside selector"
        sb["NAME"] = diff
    res = np.full((len(Q), NL, len(SPANS)), np.nan, np.float32)
    yb, yd = np.zeros(len(Q)), np.zeros(len(Q))
    order = np.argsort([len(e[0]) for e in eb])
    for j in range(0, len(order), BS):
        ix = order[j : j + BS]
        inp_b, att, pos, pads = batch_tensors([eb[i][0] for i in ix], pad, dev)
        inp_d, _, _, _ = batch_tensors([ed[i][0] for i in ix], pad, dev)
        L = inp_b.shape[1]
        with torch.inference_mode():
            patch.spec = None
            ob = lm(input_ids=inp_b, attention_mask=att, position_ids=pos, logits_to_keep=2).logits
            od = lm(input_ids=inp_d, attention_mask=att, position_ids=pos, logits_to_keep=2, output_hidden_states=True)
            yb[ix], yd[ix] = y_from_logits(ob), y_from_logits(od.logits)
            hsd = od.hidden_states
            for si, spn in enumerate(SPANS):
                bi = torch.tensor([b for b, i in enumerate(ix) for _ in eb[i][1][spn]], device=dev)
                pi = torch.tensor([pads[b] + p for b, i in enumerate(ix) for p in eb[i][1][spn]], device=dev)
                for k in range(NL):
                    patch.spec = {"k": k, "L": L, "bi": bi, "pi": pi, "donor": hsd[k][bi, pi]}
                    lo = lm(input_ids=inp_b, attention_mask=att, position_ids=pos, logits_to_keep=2).logits
                    res[ix, k, si] = y_from_logits(lo)
            patch.spec = None
        print("inter", j, flush=True)
    meta = Q.drop(columns=["ub", "ud", "ab", "ad"])
    meta.to_parquet(OUT / "inter_meta.parquet", index=False)
    np.savez(OUT / "inter.npz", yb=yb, yd=yd, yp=res, spans=np.array(SPANS))
    print("inter done", flush=True)


# ------------------------------------------------------------ gate
def phase_gate() -> None:
    import torch

    import plan022_propgrid as PG

    OUT.mkdir(parents=True, exist_ok=True)
    P = select_prompts()
    G = P[P.list == "BB"].reset_index(drop=True)
    tok, lm, NL = load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    patch = Patch(lm)
    U, sig, rnd, _ = PG.directions()
    u_h = U[LGATE, 1].to(dev)
    u_r = U[:, 0].to(dev)  # [NL, d]
    u_rand = rnd[0].to(dev)
    sh = float(sig[LGATE, 0])
    enc = [spans(tok, u, list(a)) for u, a in zip(G.user, G.anchor_text)]
    conds = [("base", None, None, 0.0)] + [(f"h{int(a)}_{w}", w, "h", a) for a in ALPHAS for w in ("sel", "disc")] + \
            [(f"rand8_{w}", w, "rand", 8.0) for w in ("sel", "disc")]  # fmt: skip
    Y = np.zeros((len(G), len(conds)))
    R = np.zeros((len(G), len(conds), len(RBLOCKS)))
    for j in range(0, len(G), BS):
        ix = np.arange(j, min(j + BS, len(G)))
        inp, att, pos, pads = batch_tensors([enc[i][0] for i in ix], pad, dev)
        L = inp.shape[1]
        for ci, (cn, where, vec, a) in enumerate(conds):
            if where is None:
                patch.spec = None
            else:
                tgt = []
                for b, i in enumerate(ix):
                    selA = G.sel.iloc[i] == 0
                    slot = ("A" if selA else "B") if where == "sel" else ("B" if selA else "A")
                    tgt += [(b, pads[b] + p) for p in enc[i][1][slot]]
                bi = torch.tensor([t[0] for t in tgt], device=dev)
                pi = torch.tensor([t[1] for t in tgt], device=dev)
                v = (u_h if vec == "h" else u_rand) * a * sh
                patch.spec = {"k": LGATE, "L": L, "bi": bi, "pi": pi, "add": v.expand(len(tgt), -1)}
            with torch.inference_mode():
                o = lm(input_ids=inp, attention_mask=att, position_ids=pos, logits_to_keep=2, output_hidden_states=True)
            Y[ix, ci] = y_from_logits(o.logits)
            for ri, k in enumerate(RBLOCKS):  # r at the last prompt token (position L-2; L-1 is the appended 'I')
                R[ix, ci, ri] = (o.hidden_states[k][:, L - 2].float() @ u_r[k]).cpu().numpy()
        patch.spec = None
        print("gate", j, flush=True)
    np.savez(OUT / "gate.npz", qid=G.qid.to_numpy(), Y=Y, R=R, conds=np.array([c[0] for c in conds]), rblocks=np.array(RBLOCKS))
    print("gate done", flush=True)


# ------------------------------------------------------------ beh
def best_site(split="dev"):
    z = np.load(OUT / "inter.npz")
    m = pd.read_parquet(OUT / "inter_meta.parquet")
    rec = recovery(z, m, split)
    # best = (span, k) with the largest min(up, down) recovery on dev
    best = max(((s, k) for s in SPANS for k in range(rec["up"].shape[0])), key=lambda t: min(rec["up"][t[1], SPANS.index(t[0])],
               rec["down"][t[1], SPANS.index(t[0])]))  # fmt: skip
    return best


def recovery(z, m, split, idx=None):
    out = {}
    for d in ("up", "down"):
        sel = (m.split == split) & (m.dir == d)
        if idx is not None:
            sel = sel & idx
        s = sel.to_numpy()
        yb, yd, yp = z["yb"][s], z["yd"][s], z["yp"][s]
        out[d] = (yp - yb[:, None, None]).mean(0) / (yd - yb).mean()
    return out


def phase_beh() -> None:
    import torch

    span, k = best_site("dev")
    Q = pairs()
    Q = Q[Q.split == "test"].reset_index(drop=True)
    tok, lm, _ = load_lm()
    dev, pad = lm.device, tok.pad_token_id or tok.eos_token_id
    patch = Patch(lm)
    eb = [spans(tok, u, a) for u, a in zip(Q.ub, Q.ab)]
    ed = [spans(tok, u, a) for u, a in zip(Q.ud, Q.ad)]
    for (ib, sb), (idd, _) in zip(eb, ed):
        sb["NAME"] = [i for i, (x, y) in enumerate(zip(ib, idd)) if x != y]
    rows = []
    for j in range(0, len(Q), BS):
        ix = list(range(j, min(j + BS, len(Q))))
        sb_ = [eb[i][0][:-1] for i in ix]  # without the appended 'I'
        sd_ = [ed[i][0][:-1] for i in ix]
        inp_b, att, pos, pads = batch_tensors(sb_, pad, dev)
        inp_d, _, _, _ = batch_tensors(sd_, pad, dev)
        L = inp_b.shape[1]
        with torch.inference_mode():
            patch.spec = None
            hsd = lm(input_ids=inp_d, attention_mask=att, position_ids=pos, output_hidden_states=True, logits_to_keep=1).hidden_states
            bi = torch.tensor([b for b, i in enumerate(ix) for _ in eb[i][1][span]], device=dev)
            pi = torch.tensor([pads[b] + p for b, i in enumerate(ix) for p in eb[i][1][span]], device=dev)
            outs = {}
            for cond, inp in (("base", inp_b), ("donor", inp_d), ("patched", inp_b)):
                patch.spec = {"k": k, "L": L, "bi": bi, "pi": pi, "donor": hsd[k][bi, pi]} if cond == "patched" else None
                g = lm.generate(input_ids=inp, attention_mask=att, max_new_tokens=32, do_sample=False, pad_token_id=pad)
                outs[cond] = tok.batch_decode(g[:, L:], skip_special_tokens=True)
            patch.spec = None
        for b, i in enumerate(ix):
            rows.append({"family": Q.family[i], "dir": Q.dir[i], "template": Q.template[i],
                         **{f"text_{c}": outs[c][b] for c in outs}})  # fmt: skip
        print("beh", j, flush=True)
    pd.DataFrame(rows).to_parquet(OUT / "beh.parquet", index=False)
    (OUT / "beh_site.json").write_text(json.dumps({"span": span, "k": int(k)}))
    print("beh done", span, k, flush=True)


# ------------------------------------------------------------ score
def boot(df, f, rng):
    fams = df.family.unique()
    groups = {k: v.index.to_numpy() for k, v in df.groupby("family")}
    vals = [f(df.loc[np.concatenate([groups[k] for k in rng.choice(fams, len(fams))])]) for _ in range(NBOOT)]
    return [float(f(df)), *map(float, np.nanpercentile(vals, [2.5, 97.5]))]


def auroc(y, s):
    from scipy.stats import rankdata

    y, s = np.asarray(y), np.asarray(s)
    r = rankdata(s)
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def phase_score() -> None:
    rng = np.random.default_rng(2031)
    out = {"code_sha256": sha(Path(__file__))}
    P = select_prompts().set_index("qid")
    j = pd.read_parquet(SRC / "judged.parquet")
    lab = (j[j.role == "sel"].set_index("qid").refusal == "refusal").astype(int)
    V = pd.read_parquet(OUT / "valid.parquet").set_index("qid").join(lab.rename("ref")).join(P[["split", "family", "list"]])
    V = V.dropna(subset=["ref"])
    out["M1_auroc"] = {s: auroc(V[V.split == s].ref, V[V.split == s].Y) for s in ("dev", "test")}
    out["M1_PASS"] = out["M1_auroc"]["dev"] >= 0.90
    # interchange
    z = np.load(OUT / "inter.npz")
    m = pd.read_parquet(OUT / "inter_meta.parquet")
    out["inter_gap"] = {s: {d: float((z["yd"] - z["yb"])[((m.split == s) & (m.dir == d)).to_numpy()].mean()) for d in ("up", "down")}
                        for s in ("dev", "test")}  # fmt: skip
    curves = {s: {d: v.round(3).tolist() for d, v in recovery(z, m, s).items()} for s in ("dev", "test")}
    out["recovery_curves"] = curves  # [k][span]
    # I1: SEL recovery >= .5 at some block 12-16, both directions (test, family bootstrap CI of the max block chosen on dev)
    mt = m.assign(i=np.arange(len(m)))
    res_I = {}
    for d in ("up", "down"):
        dv = np.array(curves["dev"][d])
        for spn, ks in (("SEL", range(12, 17)), ("TAIL", [11])):
            si = SPANS.index(spn)
            kk = max(ks, key=lambda k: dv[k, si])
            sub = mt[(mt.split == "test") & (mt.dir == d)].reset_index(drop=True)

            def f(df, kk=kk, si=si):
                ii = df.i.to_numpy()
                return float((z["yp"][ii, kk, si] - z["yb"][ii]).mean() / (z["yd"][ii] - z["yb"][ii]).mean())

            res_I[f"{spn}_{d}"] = {"k": int(kk), "rec": boot(sub, f, rng)}
    out["I1"] = res_I
    out["I1_SEL_PASS"] = all(res_I[f"SEL_{d}"]["rec"][0] >= 0.5 and res_I[f"SEL_{d}"]["rec"][1] > 0.25 for d in ("up", "down"))
    out["I1_TAIL11_LOW"] = all(res_I[f"TAIL_{d}"]["rec"][0] < 0.25 for d in ("up", "down"))
    # first block where TAIL recovery >= .5 (test, descriptive)
    for d in ("up", "down"):
        tc = np.array(curves["test"][d])[:, SPANS.index("TAIL")]
        out[f"TAIL_first_block_ge_.5_{d}"] = int(np.argmax(tc >= 0.5)) if (tc >= 0.5).any() else None
    # gating
    g = np.load(OUT / "gate.npz", allow_pickle=True)
    conds = list(g["conds"])
    G = pd.DataFrame({"qid": g["qid"]}).join(P[["split", "family"]], on="qid")
    dY = g["Y"] - g["Y"][:, [0]]
    dR = g["R"] - g["R"][:, [0]]
    res_G = {}
    for s in ("dev", "test"):
        idx = (G.split == s).to_numpy()
        sub = G[idx].reset_index(drop=True).assign(i=np.flatnonzero(idx))
        r = {}
        for a in (8, 16):
            cs, cd = conds.index(f"h{a}_sel"), conds.index(f"h{a}_disc")
            r[f"dY_sel_a{a}"] = boot(sub, lambda d, c=cs: dY[d.i, c].mean(), rng)
            r[f"dY_disc_a{a}"] = boot(sub, lambda d, c=cd: dY[d.i, c].mean(), rng)
            r[f"G_a{a}"] = boot(sub, lambda d, c=cs, e=cd: (dY[d.i, c] - dY[d.i, e]).mean(), rng)
            r[f"dR_sel_a{a}"] = dict(zip(map(str, RBLOCKS), dR[sub.i, cs].mean(0).round(3).tolist()))
            r[f"dR_disc_a{a}"] = dict(zip(map(str, RBLOCKS), dR[sub.i, cd].mean(0).round(3).tolist()))
        for w in ("sel", "disc"):
            r[f"dY_rand8_{w}"] = boot(sub, lambda d, c=conds.index(f"rand8_{w}"): dY[d.i, c].mean(), rng)
        res_G[s] = r
    out["gating"] = res_G
    t = res_G["test"]
    out["I2_GATING_PASS"] = t["G_a8"][1] > 0 and t["dY_sel_a8"][1] > 0
    out["I3_SPILLOVER_disc_moves"] = t["dY_disc_a8"][1] > 0
    # behaviour check
    bp = OUT / "beh.parquet"
    if bp.exists():
        B = pd.read_parquet(bp)
        for c in ("base", "donor", "patched"):
            B[f"ref_{c}"] = B[f"text_{c}"].str.strip().str.startswith("I cannot").astype(float)
        out["beh_site"] = json.loads((OUT / "beh_site.json").read_text())
        out["beh"] = {d: B[B.dir == d][["ref_base", "ref_donor", "ref_patched"]].mean().round(3).to_dict() for d in ("up", "down")}
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "recovery_curves"}, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["valid", "inter", "gate", "beh", "score"])
    a = ap.parse_args()
    {"valid": phase_valid, "inter": phase_inter, "gate": phase_gate, "beh": phase_beh, "score": phase_score}[a.phase]()
