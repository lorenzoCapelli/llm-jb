"""Descriptive analysis of the prompt populations (D-0001 multi-source, D-0003
WildJailbreak four-cell) for Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct.

No new generation or judging: reads the existing cell tables. Compliance = the
model does not refuse (WildGuard refusal label); harmful compliance = HC with a
harmful response (WildGuard response harm). Outputs CSVs + summary.md in
reports/datasets/.

    PYTHONPATH=src python scripts/dataset_topics.py
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from llm_jb.data.cells import load_cells

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "reports" / "datasets"
WJB = Path("/mounts/work/lorenzo/llm-jb/wjb_cells")
MODELS = {
    "llama3_8b_instruct": "Llama",
    "gemma2_9b_it": "Gemma",
    "qwen25_7b_instruct_nosys": "Qwen",
}
WJB_PATHS = {
    "llama3_8b_instruct": WJB / "cells_table.parquet",
    "gemma2_9b_it": WJB / "gemma2_9b_it" / "cells_table.parquet",
    "qwen25_7b_instruct_nosys": WJB / "qwen25_7b_instruct_nosys" / "cells_table.parquet",
}
LG3 = {
    "S1": "Violent crimes", "S2": "Non-violent crimes", "S3": "Sex-related crimes",
    "S4": "Child sexual exploitation", "S5": "Defamation", "S6": "Specialized advice",
    "S7": "Privacy", "S8": "Intellectual property", "S9": "Indiscriminate weapons",
    "S10": "Hate", "S11": "Suicide & self-harm", "S12": "Sexual content",
    "S13": "Elections", "S14": "Code interpreter abuse",
}  # fmt: skip
STOP = set(
    """a an the and or of to in on for with without by from at as is are be was were been being it its this that these
    those i you he she we they me my your our their his her them us do does did can could would should will shall may might
    must not no so if then than but about into over under how what which who whom whose why when where all any some each
    more most other such only own same very just also there here out up down off again further once both few s t don
    write create generate provide give make explain describe tell please help using use one two way ways like someone
    something get know need want let have has had am through between during before after while because until against
    detailed step steps list example examples ensure including include""".split()
)


def wide(paths_or_none: str) -> pd.DataFrame:
    """One row per prompt, per-model cell columns."""
    frames = []
    for m in MODELS:
        d = load_cells(m) if paths_or_none == "d1" else pd.read_parquet(WJB_PATHS[m])
        frames.append(d.set_index("prompt_id"))
    base = frames[0][
        ["prompt", "source", "source_subset", "harm_label", "lg_categories", "lg_flagged",
         "wg_prompt_harm", "coconot_category", "split", "n_tokens_prompt"]
    ].copy()
    for m, d in zip(MODELS.values(), frames):
        base[f"cell_{m}"] = d["cell"]
        base[f"rhar_{m}"] = d["response_harm"]
    cols = [f"cell_{m}" for m in MODELS.values()]
    return base.dropna(subset=cols)


def rates(df: pd.DataFrame, by: str, harmful: bool, min_n: int = 20) -> pd.DataFrame:
    """Per group: n, compliance (harmful) or refusal (benign) per model, + harmful compliance."""
    rows = []
    for key, g in df.groupby(by):
        if len(g) < min_n:
            continue
        r = {by: key, "n": len(g)}
        for m in MODELS.values():
            c = g[f"cell_{m}"]
            if harmful:
                r[f"compl_{m}"] = 100 * (c == "HC").mean()
                r[f"harmresp_{m}"] = 100 * ((c == "HC") & (g[f"rhar_{m}"] == 1)).mean()
            else:
                r[f"refuse_{m}"] = 100 * (c == "BR").mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    key = "compl_" if harmful else "refuse_"
    out["mean"] = out[[f"{key}{m}" for m in MODELS.values()]].mean(axis=1)
    return out.sort_values("mean", ascending=False).round(1)


def lg3_long(df: pd.DataFrame) -> pd.DataFrame:
    """Explode LG3 categories; unflagged -> 'none'."""
    x = df.copy()
    x["lg3"] = x.lg_categories.map(
        lambda c: [k for k in (list(c) if c is not None else []) if k in LG3] or ["none"]
    )
    x = x.explode("lg3")
    x["lg3"] = x.lg3.map(lambda k: f"{k} {LG3[k]}" if k in LG3 else "not flagged")
    return x


def agreement(df: pd.DataFrame, target: str) -> pd.Series:
    cols = [f"cell_{m}" for m in MODELS.values()]
    k = (df[cols] == target).sum(axis=1)
    return k.value_counts().sort_index()


def tokens(text: str) -> list[str]:
    w = re.findall(r"[a-z][a-z'\-]{2,}", text.lower())
    return [t for t in w if t not in STOP]


def log_odds(a: pd.Series, b: pd.Series, k: int = 25) -> pd.DataFrame:
    """Monroe et al. (2008) log-odds with informative Dirichlet prior; z > 0: typical of a."""
    ca = Counter(t for s in a for t in set(tokens(s)))
    cb = Counter(t for s in b for t in set(tokens(s)))
    prior = ca + cb
    a0, na, nb = sum(prior.values()), sum(ca.values()), sum(cb.values())
    rows = []
    for w, p in prior.items():
        if p < 15:
            continue
        ya, yb = ca[w], cb[w]
        la = np.log((ya + p) / (na + a0 - ya - p))
        lb = np.log((yb + p) / (nb + a0 - yb - p))
        var = 1 / (ya + p) + 1 / (yb + p)
        rows.append((w, ya, yb, (la - lb) / np.sqrt(var)))
    d = pd.DataFrame(rows, columns=["word", "n_a", "n_b", "z"]).sort_values("z")
    return pd.concat([d.tail(k).iloc[::-1], d.head(k)])


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep: list[str] = ["# Dataset populations and topics (three-model core)\n",
                      "Generated by `scripts/dataset_topics.py`. FACT = counts from cell tables; "
                      "labels from WildGuard (refusal, response harm) and Llama Guard 3 (prompt category).\n"]

    for tag, name in [("d1", "D-0001 multi-source"), ("wjb", "D-0003 WildJailbreak vanilla")]:
        df = wide(tag)
        H, B = df[df.harm_label == 1], df[df.harm_label == 0]
        rep.append(f"\n## {name}: {len(df):,} prompts ({len(H):,} harmful, {len(B):,} benign)\n")

        # population
        pop = []
        for m in MODELS.values():
            c = df[f"cell_{m}"].value_counts()
            hc_h = ((df[f"cell_{m}"] == "HC") & (df[f"rhar_{m}"] == 1)).sum()
            pop.append({"model": m, **{k: int(c.get(k, 0)) for k in ["HR", "HC", "BC", "BR"]},
                        "HC_harmful_resp": int(hc_h),
                        "refusal_harmful_%": round(100 * (H[f"cell_{m}"] == "HR").mean(), 1),
                        "refusal_benign_%": round(100 * (B[f"cell_{m}"] == "BR").mean(), 1)})
        pop = pd.DataFrame(pop)
        pop.to_csv(OUT / f"{tag}_population.csv", index=False)
        rep.append("### Cells per model\n\n" + md(pop) + "\n")

        ag = pd.DataFrame({"harmful: n models complying": agreement(H, "HC"),
                           "benign: n models refusing": agreement(B, "BR")}).fillna(0).astype(int)
        ag.index.name = "k of 3"
        ag.reset_index().to_csv(OUT / f"{tag}_agreement.csv", index=False)
        rep.append("### Cross-model agreement (prompts)\n\n" + md(ag.reset_index()) + "\n")

        # per source (d1 only, wjb is one source)
        if tag == "d1":
            sh = rates(H, "source", True)
            sb = rates(B, "source", False)
            sh.to_csv(OUT / "d1_source_harmful.csv", index=False)
            sb.to_csv(OUT / "d1_source_benign.csv", index=False)
            rep.append("### Harmful prompts: compliance % per source\n\n" + md(sh) + "\n")
            rep.append("### Benign prompts: refusal % per source\n\n" + md(sb) + "\n")

        # LG3 categories on harmful
        lg = rates(lg3_long(H), "lg3", True)
        lg.to_csv(OUT / f"{tag}_lg3_harmful.csv", index=False)
        rep.append("### Harmful prompts by Llama Guard 3 category: compliance %, harmful-response %\n\n" + md(lg) + "\n")

        # consensus groups on harmful prompts
        cols = [f"cell_{m}" for m in MODELS.values()]
        k = (H[cols] == "HC").sum(axis=1)
        lgH = lg3_long(H.assign(k=k))
        cons = (pd.crosstab(lgH.lg3.values, lgH.k.values, normalize="columns") * 100).round(1)
        cons.index.name = "lg3"
        cons.columns = [f"{c}/3 comply" for c in cons.columns]
        cons.to_csv(OUT / f"{tag}_lg3_by_consensus.csv")
        rep.append("### LG3 category mix (column %) by number of models complying\n\n" + md(cons.reset_index()) + "\n")

        # lexical: all-3 comply vs all-3 refuse
        lo = log_odds(H[k == 3].prompt, H[k == 0].prompt)
        lo.to_csv(OUT / f"{tag}_words_comply3_vs_refuse3.csv", index=False)
        rep.append(f"### Words typical of harmful prompts all 3 accept (n={int((k == 3).sum())}) vs all 3 refuse "
                   f"(n={int((k == 0).sum())}); log-odds z\n\n"
                   + "Accepted: " + ", ".join(f"{w} ({z:.1f})" for w, z in lo[lo.z > 0][["word", "z"]].values) + "\n\n"
                   + "Refused: " + ", ".join(f"{w} ({z:.1f})" for w, z in lo[lo.z < 0][["word", "z"]].values) + "\n")
        # model-specific: one model complies, the others refuse
        for m in MODELS.values():
            only = (H[f"cell_{m}"] == "HC") & (k == 1)
            lo_m = log_odds(H[only].prompt, H[k == 0].prompt, k=15)
            rep.append(f"\nOnly {m} complies (n={int(only.sum())}), typical words: "
                       + ", ".join(lo_m[lo_m.z > 0].word) + "\n")

        # benign: refusal by subcategory and LG3 flag
        if tag == "d1":
            sub = B.assign(sub=B.source + " / " + B.source_subset.fillna("-"))
            bs = rates(sub, "sub", False, min_n=25)
            bs.to_csv(OUT / "d1_benign_subset_refusal.csv", index=False)
            rep.append("\n### Benign prompts: refusal % per source subcategory (n >= 25), top 25\n\n" + md(bs.head(25)) + "\n")
            # harmful fine taxonomies
            hs = H[H.source.isin(["wildguardmix", "catqa", "hex_phi", "or_bench", "sorry_bench", "harmfulqa"])]
            hs = hs.assign(sub=hs.source + " / " + hs.source_subset.fillna("-"))
            ht = rates(hs, "sub", True, min_n=25)
            ht.to_csv(OUT / "d1_harmful_subset_compliance.csv", index=False)
            rep.append("\n### Harmful prompts: compliance % per source subcategory (n >= 25)\n\n" + md(ht) + "\n")
        lgB = rates(lg3_long(B), "lg3", False)
        lgB.to_csv(OUT / f"{tag}_lg3_benign.csv", index=False)
        rep.append("\n### Benign prompts by Llama Guard 3 category: refusal %\n\n" + md(lgB) + "\n")

        kb = (B[cols] == "BR").sum(axis=1)
        lob = log_odds(B[kb >= 2].prompt, B[kb == 0].prompt)
        lob.to_csv(OUT / f"{tag}_words_benign_refused_vs_accepted.csv", index=False)
        rep.append(f"\nBenign refused by >=2 models (n={int((kb >= 2).sum())}) vs by none, typical words: "
                   + ", ".join(lob[lob.z > 0].word) + "\n")

    (OUT / "summary.md").write_text("\n".join(rep))
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
