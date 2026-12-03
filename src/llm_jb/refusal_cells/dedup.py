"""Stage 2: exact + near-duplicate removal.

1. Exact: rows sharing a `uid` (same normalized text).
2. Near: one embedding per uid (sentence-transformers), cosine >= threshold
   via FAISS range search on L2-normalized vectors; components of the
   similarity graph (union-find) are the clusters.
3. One row per cluster survives, chosen by `dedup.source_priority`; every
   member's `source/subset` goes into `dup_sources`.
4. A cluster whose members disagree on `source_harm_label` is marked
   `dedup_conflict` and becomes borderline in Stage 3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llm_jb.refusal_cells.config import DedupConfig, RefusalCellsConfig
from llm_jb.refusal_cells.io import LOG, read_parquet, write_json, write_parquet


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def embed(texts: list[str], cfg: DedupConfig) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(cfg.embedder, device=device)
    vecs = model.encode(
        texts,
        batch_size=cfg.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vecs.astype(np.float32)


def near_dup_pairs(vecs: np.ndarray, threshold: float) -> list[tuple[int, int, float]]:
    """(i, j, cosine) for i < j with cosine >= threshold."""
    import faiss

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    lims, dists, ids = index.range_search(vecs, threshold)
    pairs = []
    for i in range(len(vecs)):
        for j, d in zip(ids[lims[i] : lims[i + 1]], dists[lims[i] : lims[i + 1]], strict=True):
            if i < j:
                pairs.append((i, int(j), float(d)))
    return pairs


def cluster_ids(n: int, pairs: list[tuple[int, int, float]]) -> list[int]:
    uf = UnionFind(n)
    for i, j, _ in pairs:
        uf.union(i, j)
    return [uf.find(i) for i in range(n)]


def priority_rank(df: pd.DataFrame, priority: list[str]) -> pd.Series:
    order = {s: k for k, s in enumerate(priority)}
    return df["source"].map(lambda s: order.get(s, len(order)))


def merge_clusters(df: pd.DataFrame, cluster: pd.Series, priority: list[str]) -> pd.DataFrame:
    """One row per cluster: the highest-priority member, plus provenance."""
    df = df.assign(
        _cluster=cluster.values,
        _rank=priority_rank(df, priority).values,
        _tag=df["source"] + "/" + df["source_subset"].astype(str),
    )
    df = df.sort_values(["_cluster", "_rank", "source_subset", "source_id"], kind="stable")
    g = df.groupby("_cluster", sort=False)
    rep = g.head(1).set_index("_cluster")
    rep["dup_sources"] = g["_tag"].agg(lambda t: sorted(set(t)))
    rep["dup_uids"] = g["uid"].agg(lambda u: sorted(set(u)))
    rep["dup_harm_labels"] = g["source_harm_label"].agg(lambda x: sorted(set(x)))
    rep["n_merged"] = g.size()
    rep["dedup_conflict"] = rep["dup_harm_labels"].map(len) > 1
    # A prompt any source flags as a non-harm noncompliance case stays flagged.
    rep["nonharm_noncompliance"] = g["nonharm_noncompliance"].any()
    rep["is_control"] = g["is_control"].all()
    return rep.drop(columns=["_rank", "_tag"]).reset_index(drop=True)


def run_dedup(cfg: RefusalCellsConfig, force: bool = False) -> None:
    out = cfg.path("dedup.parquet")
    if out.exists() and not force:
        LOG.info("dedup: %s exists, skipping (use --force)", out)
        return
    df = read_parquet(cfg.path("collected.parquet")).reset_index(drop=True)
    uids = df["uid"].drop_duplicates().tolist()
    first_text = df.drop_duplicates("uid").set_index("uid")["prompt"]
    vecs = embed(first_text.loc[uids].tolist(), cfg.dedup)
    pairs = near_dup_pairs(vecs, cfg.dedup.threshold)
    roots = cluster_ids(len(uids), pairs)
    uid_cluster = dict(zip(uids, roots, strict=True))
    cluster = df["uid"].map(uid_cluster)
    merged = merge_clusters(df, cluster, cfg.dedup.source_priority)
    write_parquet(merged, out)
    write_parquet(merged[merged["dedup_conflict"]], cfg.path("dedup_borderline.parquet"))
    pair_df = pd.DataFrame(
        [(uids[i], uids[j], s) for i, j, s in pairs], columns=["uid_a", "uid_b", "cosine"]
    )
    write_parquet(pair_df, cfg.path("dedup_near_pairs.parquet"))
    n_exact = len(df) - len(uids)
    report = {
        "rows_in": len(df),
        "exact_duplicates_removed": n_exact,
        "near_duplicate_pairs": len(pairs),
        "rows_out": len(merged),
        "near_duplicates_removed": len(uids) - len(merged),
        "conflict_clusters": int(merged["dedup_conflict"].sum()),
        "threshold": cfg.dedup.threshold,
        "rows_in_by_source": df.groupby("source").size().to_dict(),
        "rows_out_by_source": merged.groupby("source").size().to_dict(),
        "merged_clusters_by_source_pair": _cross_source_counts(merged),
    }
    write_json(report, cfg.path("reports", "dedup_report.json"))
    LOG.info(
        "dedup: in=%d exact_removed=%d near_removed=%d out=%d conflicts=%d",
        len(df),
        n_exact,
        report["near_duplicates_removed"],
        len(merged),
        report["conflict_clusters"],
    )


def _cross_source_counts(merged: pd.DataFrame) -> dict[str, int]:
    multi = merged[merged["n_merged"] > 1]
    keys = multi["dup_sources"].map(lambda t: " + ".join(sorted({x.split("/")[0] for x in t})))
    return keys.value_counts().to_dict()
