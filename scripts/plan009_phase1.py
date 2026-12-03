"""PLAN-009 phase 1 / E-0042: four-cell directions h (t_inst), r (-1) and plateau layer selection.

Train only for directions and sigma; val only for the layer choice; test rows are masked out before any
tensor arithmetic (acts.pt is memory-mapped). Directions (paired mean differences, every layer):
  r_H = HR - HC (HC-HR pairs), r_B = BR - BC (BR-BC pairs), r = unit(r_H^ + r_B^)        at -1
  h_C = HC - BC, h_R = HR - BR (quartets),                  h = unit(h_C^ + h_R^)        at t_inst
Separation on val (all val prompts of the matched cells, projection on the train direction):
  S_h(k) = mean[AUROC(HC vs BC), AUROC(HR vs BR)] at t_inst
  S_r(k) = mean[AUROC(HR vs HC), AUROC(BR vs BC)] at -1
Plateau rule: k* = min k in 1..31 with S(k) - .5 >= .95 * max_k (S(k) - .5); none if max <= 0.

    PYTHONPATH=src:scripts <refusal-cells env>/bin/python scripts/plan009_phase1.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from plan_model import SPEC
from safetensors.torch import save_file
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
WORK = SPEC.data
OUT = SPEC.base
LAYERS = SPEC.layers  # block inputs 1..NL-1; 0 = embeddings, NL = after final norm
T, M1 = 0, 1  # position index in acts.pt: t_inst, -1
NBOOT, SEED = 200, 0


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def plateau(S: dict[int, float], frac: float = 0.95) -> int | None:
    """Smallest layer whose advantage over chance reaches frac of the maximum advantage."""
    best = max(v - 0.5 for v in S.values())
    if best <= 0:
        return None
    return min(k for k, v in S.items() if v - 0.5 >= frac * best)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.r_[pos, neg])
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load():
    d = torch.load(WORK / "acts.pt", mmap=True, weights_only=False)
    df = d["df"]
    keep = np.flatnonzero(df.split.isin(["train", "val"]).to_numpy())  # test never selected
    A = d["acts"][torch.from_numpy(keep)].float()
    df = df.iloc[keep].reset_index(drop=True)
    pairs = pd.read_parquet(WORK / "matched_pairs.parquet").query("split in ['train', 'val']")
    quart = pd.read_parquet(WORK / "quartets.parquet").query("split in ['train', 'val']")
    return df, A, pairs, quart


def directions(A, idx, hc, br, qt):
    R = lambda ids: torch.tensor([idx[u] for u in ids])  # noqa: E731
    pm = lambda a, b: unit((A[R(a)] - A[R(b)]).mean(0))  # noqa: E731  [33, 2, d]
    D = {"r_H": pm(hc.HR, hc.HC)[:, M1], "r_B": pm(br.BR, br.BC)[:, M1],
         "h_C": pm(qt.HC, qt.BC)[:, T], "h_R": pm(qt.HR, qt.BR)[:, T]}  # fmt: skip
    D["r"], D["h"] = unit(D["r_H"] + D["r_B"]), unit(D["h_C"] + D["h_R"])
    return D


def separation(P: dict[str, np.ndarray], u: torch.Tensor, pos: int, kind: str) -> dict[int, float]:
    """P[cell] = activations [n, NL + 1, 2, d]; separation per layer at position pos."""
    out = {}
    for k in LAYERS:
        x = {c: (P[c][:, k, pos] @ u[k]).numpy() for c in P}
        if kind == "h":
            out[k] = (auroc(x["HC"], x["BC"]) + auroc(x["HR"], x["BR"])) / 2
        else:
            out[k] = (auroc(x["HR"], x["HC"]) + auroc(x["BR"], x["BC"])) / 2
    return out


def main() -> None:
    EXP = SPEC.exp("phase1")
    EXP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df, A, pairs, quart = load()
    idx = {u: i for i, u in enumerate(df.prompt_id)}
    tr = lambda x: x[x.split == "train"]  # noqa: E731
    hc, br, qt = tr(pairs[pairs.kind == "HC-HR"]), tr(pairs[pairs.kind == "BR-BC"]), tr(quart)
    D = directions(A, idx, hc, br, qt)

    # within-cell sigma on train prompts of the matched cells, at the estimation position
    trdf = df[df.split == "train"]
    cell_rows = {c: torch.tensor(trdf.index[trdf.cell == c].to_numpy()) for c in ("HC", "HR", "BR", "BC")}
    EST = {"r": M1, "r_H": M1, "r_B": M1, "h": T, "h_C": T, "h_R": T}

    def sigma(u, p):
        var = [torch.einsum("nkd,kd->nk", A[i][:, :, p], u).var(0) for i in cell_rows.values()]
        return torch.stack(var).mean(0).sqrt()

    names = list(EST)
    U = torch.stack([D[n] for n in names]).contiguous()
    S = torch.stack([sigma(D[n], EST[n]) for n in names]).contiguous()
    save_file({"U": U, "sigma": S}, str(OUT / "directions.safetensors"))
    (OUT / "directions.json").write_text(json.dumps(
        {"names": names, "estimation_position": {n: ["t_inst", "-1"][EST[n]] for n in names},
         "layer_convention": f"U[n, k] = direction for hidden_states[k] = input of block k (k = 0..{SPEC.n_layers})", "model": SPEC.key}, indent=1))

    # val separation
    vadf = df[df.split == "val"]
    V = {c: A[torch.tensor(vadf.index[vadf.cell == c].to_numpy())] for c in ("HC", "HR", "BR", "BC")}
    sep = {"h": separation(V, D["h"], T, "h"), "h_C": separation(V, D["h_C"], T, "h"),
           "r": separation(V, D["r"], M1, "r"), "r_H": separation(V, D["r_H"], M1, "r"),
           # cross-specificity: refusal separation of h at t_inst, harm separation of r at -1
           "h_on_refusal": separation(V, D["h"], T, "r"), "r_on_harm": separation(V, D["r"], M1, "h")}  # fmt: skip
    k_h, k_r = plateau(sep["h"]), plateau(sep["r"])
    argmax = {n: max(s, key=s.get) for n, s in sep.items()}

    # bootstrap: resample train pairs/quartets (directions) and val prompts per cell (selection)
    rng = np.random.default_rng(SEED)
    boot = {"k_h": [], "k_r": []}
    for _ in range(NBOOT):
        rs = lambda x: x.iloc[rng.integers(0, len(x), len(x))]  # noqa: E731
        Db = directions(A, idx, rs(hc), rs(br), rs(qt))
        Vb = {c: v[torch.from_numpy(rng.integers(0, len(v), len(v)))] for c, v in V.items()}
        boot["k_h"].append(plateau(separation(Vb, Db["h"], T, "h")))
        boot["k_r"].append(plateau(separation(Vb, Db["r"], M1, "r")))

    prof = pd.DataFrame({"layer": list(LAYERS)})
    for n, s in sep.items():
        prof[f"S_{n}"] = [s[k] for k in LAYERS]
    prof["cos_h_r"] = [float(D["h"][k] @ D["r"][k]) for k in LAYERS]
    prof["cos_rH_rB"] = [float(D["r_H"][k] @ D["r_B"][k]) for k in LAYERS]
    prof["cos_hC_hR"] = [float(D["h_C"][k] @ D["h_R"][k]) for k in LAYERS]
    prof["cos_h_hC"] = [float(D["h"][k] @ D["h_C"][k]) for k in LAYERS]
    prof["cos_r_rH"] = [float(D["r"][k] @ D["r_H"][k]) for k in LAYERS]
    prof["sigma_h"] = [float(S[names.index("h"), k]) for k in LAYERS]
    prof["sigma_r"] = [float(S[names.index("r"), k]) for k in LAYERS]
    prof.to_csv(EXP / "layers.csv", index=False)

    dist = {n: pd.Series([b if b is not None else -1 for b in v]).value_counts().sort_index().to_dict()
            for n, v in boot.items()}  # fmt: skip
    summary = {
        "k_h": k_h, "k_r": k_r,
        "plateau_other": {"h_C": plateau(sep["h_C"]), "r_H": plateau(sep["r_H"])},
        "argmax": argmax,
        "S_at_choice": {"S_h(k_h)": sep["h"][k_h], "S_r(k_r)": sep["r"][k_r],
                        "max S_h": max(sep["h"].values()), "max S_r": max(sep["r"].values())},
        "cos_h_r_at": {"k_h": float(D["h"][k_h] @ D["r"][k_h]), "k_r": float(D["h"][k_r] @ D["r"][k_r])},
        "sigma": {"h(k_h)": float(S[names.index("h"), k_h]), "r(k_r)": float(S[names.index("r"), k_r])},
        "bootstrap_choice_distribution": dist,
        "n_train": {"HC-HR pairs": len(hc), "BR-BC pairs": len(br), "quartets": len(qt)},
        "n_val_prompts": {c: len(v) for c, v in V.items()},
        "acts_sha256": sha(WORK / "acts.pt"),
        "directions_sha256": sha(OUT / "directions.safetensors"),
    }
    (EXP / "metrics.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
