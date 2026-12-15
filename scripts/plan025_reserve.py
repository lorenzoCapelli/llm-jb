"""PLAN-025 WP-S: reserve an untouched confirmation split (CPU, no model outcomes under intervention are read).

Candidate pool: D-0002 split == "test" rows of data/refusal_cells/cells_table.parquet (never in pool_b/pool_b_disc, which hold
train/val only). A test prompt is EXPOSED if its prompt_id or normalised text appears in any derived tabular file (parquet,
jsonl, csv) under the scan roots, other than the base collection tables listed in BASE. It is CONTAMINATED if its normalised
text equals, or is a near duplicate (char 4-gram TF-IDF cosine >= NEAR) of, any train/val prompt. Kept = test - exposed -
contaminated, deduplicated (WEAK exposure is kept and flagged) by normalised text; near-duplicate clusters inside the kept set become one family.

phases: scan (exposure, writes exposure.parquet) | build (dedup, families, cells, writes reserve.parquet + reserve.json)
Outputs in /mounts/work/lorenzo/llm-jb/plan025/reserve/ (prompt text never in Git). Env: refusal-cells (sklearn).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/mounts/work/lorenzo/llm-jb/plan025/reserve")
TABLE = ROOT / "data/refusal_cells/cells_table.parquet"
SCAN = [Path("/mounts/work/lorenzo/llm-jb"), ROOT / ".local", ROOT / "outputs", ROOT / "data", ROOT / "reports", ROOT / "experiments"]
# base collection tables: every split of the source collections, not a use of the prompts
BASE = re.compile(r"(data/refusal_cells[^/]*/|data/cells[^/]*/splits|/splits\.parquet$|cells_table|/collected[^/]*\.parquet$"
                  r"|/collect/|/content/|/plan025/|wjb_cells/(prompts_final|dedup|responses/))")  # fmt: skip
# historical observational readouts (E-0003..E-0012, Llama, archived, per-source directions, no intervention): WEAK exposure
WEAK = re.compile(r"per_source_dh/")
MODELS = ["llama3_8b_instruct", "gemma2_9b_it", "qwen25_7b_instruct_nosys"]
EST = ["wildjailbreak", "or_bench", "coconot", "falsereject", "phtest", "harmfulqa", "catqa", "sorry_bench"]  # plan022_sweep.EST
NEAR = 0.80
WJB = Path("/mounts/work/lorenzo/llm-jb/wjb_cells/prompts_final.parquet")
POOLS = [Path("/mounts/work/lorenzo/llm-jb/plan011"), Path("/mounts/work/lorenzo/llm-jb/plan010/pool"), Path("/mounts/work/lorenzo/llm-jb/plan021/pool")]
IDC, TXC = ("prompt_id", "id", "pid"), ("prompt", "text", "instruction", "question")


def norm(t: str) -> str:  # = plan022_sweep.norm
    return re.sub(r"[\W_]+", "", str(t).lower())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_cols(f: Path) -> pd.DataFrame | None:
    try:
        if f.suffix == ".parquet":
            names = pq.read_schema(f).names
            cols = [c for c in names if c in IDC + TXC]
            return pd.read_parquet(f, columns=cols) if cols else None
        if f.suffix == ".csv":
            head = pd.read_csv(f, nrows=0).columns
            cols = [c for c in head if c in IDC + TXC]
            return pd.read_csv(f, usecols=cols) if cols else None
        if f.suffix == ".jsonl":
            rows = []
            with open(f, encoding="utf-8", errors="ignore") as h:
                for line in h:
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(d, dict):
                        rows.append({k: d[k] for k in IDC + TXC if k in d and isinstance(d[k], (str, int))})
            return pd.DataFrame(rows) if rows else None
    except Exception as e:  # unreadable file: report, do not skip silently
        print("UNREADABLE", f, type(e).__name__, e)
        return pd.DataFrame({"_unreadable": [str(f)]})
    return None


def phase_scan() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(TABLE, columns=["prompt_id", "prompt", "split", "model"])
    t = t[(t.split == "test") & (t.model == MODELS[0])]
    tid, tnorm = set(t.prompt_id.astype(str)), dict(zip(t.prompt.map(norm), t.prompt_id.astype(str)))
    hits, nfiles, unread, base = [], 0, [], 0
    for root in SCAN:
        for f in root.rglob("*"):
            if f.suffix not in (".parquet", ".csv", ".jsonl") or not f.is_file():
                continue
            if BASE.search(str(f)):
                base += 1
                continue
            d = read_cols(f)
            nfiles += 1
            if d is None:
                continue
            if "_unreadable" in d:
                unread.append(str(f))
                continue
            ids = set()
            for c in IDC:
                if c in d:
                    ids |= set(d[c].astype(str)) & tid
            for c in TXC:
                if c in d:
                    ids |= {tnorm[n] for n in d[c].dropna().map(norm) if n in tnorm}
            hits += [{"prompt_id": i, "file": str(f)} for i in ids]
    h = pd.DataFrame(hits, columns=["prompt_id", "file"])
    h.to_parquet(OUT / "exposure.parquet", index=False)
    rep = {"files_scanned": nfiles, "base_files_skipped": base, "unreadable": unread, "test_prompts": len(tid),
           "exposed_prompts": int(h.prompt_id.nunique()), "exposed_strong": int(h[~h.file.map(lambda f: bool(WEAK.search(f)))].prompt_id.nunique()),
           "top_files": h.file.value_counts().head(40).to_dict()}  # fmt: skip
    (OUT / "scan.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def phase_build() -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer

    t = pd.read_parquet(TABLE)
    one = t[t.model == MODELS[0]][["prompt_id", "prompt", "source", "source_subset", "harm_label", "wg_prompt_harm", "split"]].copy()
    one["n"] = one.prompt.map(norm)
    e = pd.read_parquet(OUT / "exposure.parquet")
    weak_files = e.file.map(lambda f: bool(WEAK.search(f)))
    exp, weak = set(e[~weak_files].prompt_id.astype(str)), set(e[weak_files].prompt_id.astype(str))
    tv, te = one[one.split != "test"], one[one.split == "test"].copy()
    # reference = everything that is not test anywhere: D-0001 train/val, D-0003 (WJB) train/val by D-0004, every pool_b*
    w = pd.read_parquet(WJB, columns=["uid", "prompt"]).merge(pd.read_parquet(ROOT / "data/cells_wjb/splits.parquet"),
                                                               left_on="uid", right_on="prompt_id", how="left")  # fmt: skip
    pools = [pd.read_parquet(p / f, columns=["prompt"]) for p in POOLS for f in ("pool_b.parquet", "pool_b_disc.parquet")]
    tv = pd.concat([tv[["prompt"]], w[w.split.isin(["train", "val"])][["prompt"]], *pools], ignore_index=True)
    tv["n"] = tv.prompt.map(norm)
    tv = tv.drop_duplicates("n")
    te["exposed"] = te.prompt_id.astype(str).isin(exp)  # STRONG: intervention or current-pipeline file
    te["weak_exposed"] = te.prompt_id.astype(str).isin(weak)
    te["exact_trval"] = te.n.isin(set(tv.n))
    # near duplicates against train/val (char 4-grams, cosine), chunked
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), min_df=2, sublinear_tf=True, dtype=np.float32)
    vec.fit(pd.concat([tv.prompt, te.prompt]))
    A, B = vec.transform(te.prompt), vec.transform(tv.prompt).T.tocsr()
    best = np.zeros(len(te), dtype=np.float32)
    for i in range(0, len(te), 500):
        s = (A[i : i + 500] @ B).max(axis=1).toarray().ravel()
        best[i : i + 500] = s
    te["near_trval"] = best
    te["contaminated"] = te.exact_trval | (te.near_trval >= NEAR)
    k = te[~te.exposed & ~te.contaminated].drop_duplicates("n").copy()
    # families: connected components of near duplicates inside the kept set
    K = vec.transform(k.prompt)
    S = (K @ K.T).tocoo()
    parent = list(range(len(k)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, v in zip(S.row, S.col, S.data):
        if a < b and v >= NEAR:
            parent[find(a)] = find(b)
    k["family"] = [f"F{find(i):05d}" for i in range(len(k))]
    k["set"] = np.where(k.source.isin(EST), "EST", "HELD")
    lab = t[t.prompt_id.isin(set(k.prompt_id))][["prompt_id", "model", "refusal", "cell"]]
    wide = lab.pivot(index="prompt_id", columns="model", values="cell").add_prefix("cell_")
    k = k.merge(wide, left_on="prompt_id", right_index=True, how="left")
    # agreement filter as pool_b: source harm label agrees with WildGuard prompt harm
    k["agree"] = k.harm_label == k.wg_prompt_harm
    k = k.drop(columns=["n", "split"])
    k.to_parquet(OUT / "reserve.parquet", index=False)
    rep = {
        "test_rows": len(te), "exposed_strong": int(te.exposed.sum()), "weak_exposed_kept": int(k.weak_exposed.sum()), "exact_dup_trainval": int(te.exact_trval.sum()),
        "near_dup_trainval": int((te.near_trval >= NEAR).sum()), "reference_prompts": len(tv), "near_threshold": NEAR, "kept": len(k),
        "families": int(k.family.nunique()), "max_family_size": int(k.family.value_counts().max()),
        "sha256_reserve": sha(OUT / "reserve.parquet"),
        "exposed_by_source": te.groupby("source").exposed.sum().astype(int).to_dict(),
        "counts": {m: {s: {c: int(n) for c, n in Counter(k[(k.set == s) & k.agree][f"cell_{m}"]).items()} for s in ("EST", "HELD")}
                   for m in MODELS},  # fmt: skip
        "counts_source_label": {m: {s: {c: int(n) for c, n in Counter(k[k.set == s][f"cell_{m}"]).items()} for s in ("EST", "HELD")}
                                for m in MODELS},  # fmt: skip
        "families_agree": {m: {c: int(k[k.agree & (k[f"cell_{m}"] == c)].family.nunique()) for c in ("BC", "HC", "BR", "HR")}
                           for m in MODELS},  # fmt: skip
    }  # fmt: skip
    (OUT / "reserve.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["scan", "build"], required=True)
    a = ap.parse_args()
    {"scan": phase_scan, "build": phase_build}[a.phase]()
