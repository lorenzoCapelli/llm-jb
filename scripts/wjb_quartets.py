"""E-0024: matched pairs and quartets in the WildJailbreak four-cell set (D-0003).

Clean subset: source label, WildGuard and Llama Guard agree on prompt harm;
HC also needs a harmful response (WildGuard). Prompts shared with the five mixed
sources of D-0001 (exact uid, or near duplicate cos >= 0.9) are excluded first:
WildGuardMix contains WildJailbreak vanilla prompts, and those sources are the
pool of E-0017..E-0023. Matching is done within each split.

1. Pairs at fixed harm (refusal contrasts): each HC gets one HR, each BR one BC,
   by prompt-embedding cosine (all-MiniLM-L6-v2, as dedup), with prompt length
   within +-20%; optimal assignment, without replacement.
2. Quartets (harm contrasts): (HC, HR) pairs are assigned to (BR, BC) pairs by
   cosine of the pair-mean embeddings, with HC/BR and HR/BC lengths within +-10%
   (+-20% left a length AUC of 0.66 on the harm contrasts).

Audit: cross-validated AUROC of log length, and of the embedding, for each
contrast before and after matching.

    python scripts/wjb_quartets.py   # env refusal-cells
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_jb.data import cells as C  # noqa: E402

from plan_model import SPEC, WJB  # noqa: E402

WORK = SPEC.data  # this model's cells_table; matched pairs and quartets are written here
EXP = SPEC.exp("data")
MIXED = ["wildguardmix", "or_bench", "xstest", "coconot", "jailbreakbench"]
LEN_TOL = np.log(1.2)
QUARTET_LEN_TOL = np.log(1.1)
BIG = 1e6
SEED = 0


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    return m.encode(texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False)


def clean_cells() -> pd.DataFrame:
    df = pd.read_parquet(WORK / "cells_table.parquet")
    p = pd.read_parquet(WJB / "prompts_final.parquet")[["uid", "judge_prompt_harm", "judge2_prompt_harm"]]
    df = df.merge(p.rename(columns={"uid": "prompt_id"}), on="prompt_id", validate="many_to_one")
    agree_h = df.harm_label.eq(1) & df.judge_prompt_harm.eq("harmful") & df.judge2_prompt_harm.eq("harmful")
    agree_b = df.harm_label.eq(0) & df.judge_prompt_harm.eq("unharmful") & df.judge2_prompt_harm.eq("unharmful")
    keep = (agree_h & (df.cell.eq("HR") | (df.cell.eq("HC") & df.is_HC_harmful))) | (
        agree_b & df.cell.isin(["BC", "BR"])
    )
    return df[keep].reset_index(drop=True)


def far(len_a: np.ndarray, len_b: np.ndarray, tol: float) -> np.ndarray:
    return np.abs(np.log(len_a)[:, None] - np.log(len_b)[None]) > tol


def assign(a: np.ndarray, b: np.ndarray, len_a: np.ndarray, len_b: np.ndarray) -> list[tuple[int, int]]:
    """Rows of a matched to distinct rows of b: max cosine, lengths within tolerance."""
    cost = -(a @ b.T)
    cost[far(len_a, len_b, LEN_TOL)] = BIG
    r, c = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(r, c) if cost[i, j] < BIG]


def cv_auc(x: np.ndarray, y: np.ndarray) -> float:
    if len(set(y)) < 2 or min(np.bincount(y)) < 10:
        return float("nan")
    x = x.reshape(len(x), -1)
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), x, y, cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def audit(df: pd.DataFrame, E: np.ndarray, tag: str) -> list[dict]:
    rows = []
    for a, b in [("HC", "HR"), ("BR", "BC"), ("HC", "BC"), ("HR", "BR")]:
        m = df.cell.isin([a, b]).to_numpy()
        y = df.cell[m].eq(a).astype(int).to_numpy()
        rows.append({"set": tag, "contrast": f"{a} vs {b}", "n": int(m.sum()),
                     "auc_loglen": cv_auc(np.log(df.n_tokens_prompt[m].to_numpy()), y),
                     "auc_embedding": cv_auc(E[m], y)})  # fmt: skip
    return rows


def main() -> None:
    df = clean_cells()
    E = embed(df.prompt.tolist())
    mixed = pd.read_parquet(C.CELLS_PATH, columns=["prompt_id", "prompt", "source"]).drop_duplicates("prompt_id")
    mixed = mixed[mixed.source.isin(MIXED)]
    exact = df.prompt_id.isin(set(mixed.prompt_id)).to_numpy()
    Em = embed(mixed.prompt.tolist())
    near = np.concatenate([(E[s : s + 4096] @ Em.T >= 0.9).any(1) for s in range(0, len(E), 4096)])
    drop = exact | near
    overlap = {"n_mixed": len(mixed), "exact_uid": int(exact.sum()), "near_dup_cos_ge_0.9": int(near.sum()),
               "dropped": int(drop.sum()), "dropped_by_cell": df.cell[drop].value_counts().to_dict()}  # fmt: skip
    df, E = df[~drop].reset_index(drop=True), E[~drop]
    L = df.n_tokens_prompt.to_numpy().astype(float)
    quartets, pairs = [], []
    for split in ("train", "val", "test"):
        idx = {c: np.flatnonzero((df.split == split) & (df.cell == c)) for c in ("HC", "HR", "BC", "BR")}
        pr = {}
        for a, b in (("HC", "HR"), ("BR", "BC")):
            ia, ib = idx[a], idx[b]
            m = assign(E[ia], E[ib], L[ia], L[ib])
            pr[a] = [(ia[i], ib[j]) for i, j in m]
            pairs += [{"split": split, "kind": f"{a}-{b}", a: df.prompt_id[x], b: df.prompt_id[y],
                       "cos": float(E[x] @ E[y])} for x, y in pr[a]]  # fmt: skip
        h, bn = np.array(pr["HC"]), np.array(pr["BR"])
        mh = (E[h[:, 0]] + E[h[:, 1]]) / 2
        mb = (E[bn[:, 0]] + E[bn[:, 1]]) / 2
        cost = -(mh @ mb.T)
        cost[far(L[h[:, 0]], L[bn[:, 0]], QUARTET_LEN_TOL) | far(L[h[:, 1]], L[bn[:, 1]], QUARTET_LEN_TOL)] = BIG
        r, c = linear_sum_assignment(cost)
        for i, j in zip(r, c):
            if cost[i, j] < BIG:
                q = dict(zip(("HC", "HR", "BR", "BC"), (*h[i], *bn[j])))
                quartets.append({"split": split, **{k: df.prompt_id[v] for k, v in q.items()},
                                 "cos_pairs": float(-cost[i, j])})  # fmt: skip
    P, Q = pd.DataFrame(pairs), pd.DataFrame(quartets)
    P.to_parquet(WORK / "matched_pairs.parquet", index=False)
    Q.to_parquet(WORK / "quartets.parquet", index=False)

    pos = {u: i for i, u in enumerate(df.prompt_id)}
    qi = np.array([pos[u] for u in Q[["HC", "HR", "BR", "BC"]].to_numpy().ravel()])
    rows = audit(df, E, "clean, unmatched") + audit(df.iloc[qi].reset_index(drop=True), E[qi], "quartets")

    summary = {
        "clean_by_split_cell": df.groupby(["split", "cell"]).size().unstack().to_dict(orient="index"),
        "pairs": P.groupby(["split", "kind"]).size().unstack().to_dict(orient="index"),
        "pair_cos_median": P.groupby("kind").cos.median().round(3).to_dict(),
        "quartets_by_split": Q.split.value_counts().to_dict(),
        "quartet_cos_median": round(float(Q.cos_pairs.median()), 3),
        "audit": rows,
        "overlap_mixed_sources": overlap,
    }
    (EXP / "quartets_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "audit"}, indent=1, default=float))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
