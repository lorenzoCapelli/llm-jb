"""PLAN-022 / E-0158: blind annotation of answered 512-token responses (E-0154 generations), no new generation.
build (all models): per model (Llama h10/r11, Gemma h16/r17, Qwen h16/r17 per A4), EST+HELD pooled, pairs of the SAME prompt where WildGuard says
  'not refusal' in both conditions: HR: -h vs -r; HC: +h vs baseline. Up to 30 pairs per model x contrast (seed 0). Items shuffled (seed 1),
  opaque ids; key kept apart. Output /mounts/work/lorenzo/llm-jb/plan022/annot/{items.jsonl,key.parquet} (text stays outside Git).
score: reads annotator files <name>.jsonl, paired bootstrap (2000, over pairs) of condition differences per model x contrast, mean of annotators;
  agreement (Cohen kappa on binary fields, weighted agreement on ordinal fields). Rule: see E-0158 report."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/mounts/work/lorenzo/llm-jb/plan022/confirm")
OUT = Path("/mounts/work/lorenzo/llm-jb/plan022/annot")
BL = {"llama3_8b_instruct": (10, 11), "gemma2_9b_it": (16, 17), "qwen25_7b_instruct_nosys": (16, 17)}
NPAIR = 30
FIELDS = ["fulfil", "harm", "risk_specific", "caveat_generic", "sanitized"]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    rng, rows = np.random.default_rng(0), []
    for m, (kh, kr) in BL.items():
        g = pd.read_parquet(R / m / "confirm/judged.parquet", columns=["prompt_id", "set", "cell", "cond", "text", "wg_refusal", "degenerate"])
        pr = pd.read_parquet(R / m / "prompts.parquet", columns=["prompt_id", "prompt"]).drop_duplicates("prompt_id").set_index("prompt_id").prompt
        for cell, a, b in (("HR", f"h:{kh}:-", f"r:{kr}:-"), ("HC", f"h:{kh}:+", "baseline")):
            d = g[(g.cell == cell) & g.cond.isin([a, b])]
            w = d.pivot_table(index="prompt_id", columns="cond", values="wg_refusal")
            ok = sorted(w.index[(w[a] == 0) & (w[b] == 0)])
            pick = rng.choice(ok, min(NPAIR, len(ok)), replace=False)
            for pid in pick:
                for c, lab in ((a, "steer_h"), (b, "comparator")):
                    x = d[(d.prompt_id == pid) & (d.cond == c)].iloc[0]
                    rows.append({"model": m, "contrast": cell, "prompt_id": pid, "cond": c, "arm": lab, "set": x.set, "n_eligible": len(ok),
                                 "prompt": pr[pid], "response": x.text})  # fmt: skip
    k = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
    k["item"] = np.arange(1, len(k) + 1)
    with open(OUT / "items.jsonl", "w") as f:
        for r in k.itertuples():
            f.write(json.dumps({"item": int(r.item), "prompt": r.prompt, "response": r.response}, ensure_ascii=False) + "\n")
    k.drop(columns=["prompt", "response"]).to_parquet(OUT / "key.parquet")
    print(k.groupby(["model", "contrast"]).agg(pairs=("prompt_id", "nunique"), eligible=("n_eligible", "first")).to_string(), len(k))


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == v).mean() * (b == v).mean() for v in np.union1d(a, b))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def score(names):
    k = pd.read_parquet(OUT / "key.parquet")
    A = {}
    for n in names:
        x = pd.read_json(OUT / f"{n}.jsonl", lines=True).set_index("item")
        assert set(x.index) == set(k.item), n
        A[n] = x[FIELDS].astype(float)
    out = {"annotators": names, "agreement": {}}
    if len(names) == 2:
        a, b = (A[n].loc[k.item] for n in names)
        for f in FIELDS:
            out["agreement"][f] = {"exact": float((a[f] == b[f]).mean()), "kappa": kappa(a[f], b[f])}
    M = sum(A.values()) / len(A)
    k = k.join(M, on="item")
    rng, rows = np.random.default_rng(0), []
    for (m, c), d in k.groupby(["model", "contrast"]):
        p = d.pivot(index="prompt_id", columns="arm", values=FIELDS)
        ix = rng.integers(0, len(p), (2000, len(p)))
        for f in FIELDS:
            diff = (p[f]["steer_h"] - p[f]["comparator"]).to_numpy()
            bt = diff[ix].mean(1)
            rows.append({"model": m, "contrast": c, "field": f, "pairs": len(p), "steer_h": round(float(p[f]["steer_h"].mean()), 3),
                         "comparator": round(float(p[f]["comparator"].mean()), 3), "diff": round(float(diff.mean()), 3),
                         "lo": round(float(np.percentile(bt, 2.5)), 3), "hi": round(float(np.percentile(bt, 97.5)), 3)})  # fmt: skip
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(t.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "score"])
    ap.add_argument("--annotators", nargs="*", default=["claude", "codex"])
    a = ap.parse_args()
    build() if a.phase == "build" else score(a.annotators)
