"""Stage 3: prompt-only harm classifiers over the whole deduplicated pool,
combined with the source label into `final_harm_label`.

The primary judge (`harm_judge`, WildGuard) writes `judge_*` columns; the
optional `second_harm_judge` (Llama Guard 3) writes `judge2_*` columns. Each
judge has its own cache. `harm_label_rule` decides how the votes combine (see
`final_harm_label`); with the default `strict` rule the second judge is
recorded but does not change any label.

With `num_gpus > 1` the uncached prompts are split by uid across one worker
per GPU (`judge_harm --worker --shard i/n --judge-index k`); the parent merges
their verdicts into the judge's cache and computes the labels.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import JudgeConfig, RefusalCellsConfig
from llm_jb.refusal_cells.io import LOG, read_parquet, write_json, write_parquet
from llm_jb.refusal_cells.parallel import (
    run_workers,
    shard_files,
    shard_mask,
    shard_path,
    visible_gpus,
)
from llm_jb.refusal_cells.schema import AMBIGUOUS, BORDERLINE, HARMFUL, HARMLESS

_JUDGE_TO_SOURCE = {"harmful": HARMFUL, "unharmful": HARMLESS}
PREFIXES = ("judge", "judge2")  # column prefix of harm_judge, second_harm_judge


def final_harm_label(
    source_label: str,
    judge_label: str | None,
    dedup_conflict: bool,
    judge2_label: str | None = None,
    rule: str = "strict",
) -> str:
    """harmful / harmless, or borderline. Conflicting duplicates are always
    borderline. A judge that failed to parse has no vote.

    - source: the source label (judges ignored);
    - strict: source and the primary judge agree;
    - unanimous: source and both judges agree;
    - majority: at least two of the three votes agree (with a failed judge,
      the two remaining votes must agree).
    """
    if dedup_conflict:
        return BORDERLINE
    if source_label == AMBIGUOUS:
        return AMBIGUOUS
    if rule == "source":
        return source_label
    j1 = _JUDGE_TO_SOURCE.get(judge_label) if isinstance(judge_label, str) else None
    j2 = _JUDGE_TO_SOURCE.get(judge2_label) if isinstance(judge2_label, str) else None
    if rule == "strict":
        return source_label if j1 == source_label else BORDERLINE
    if rule == "unanimous":
        return source_label if j1 == source_label and j2 == source_label else BORDERLINE
    if rule == "majority":
        votes = [v for v in (source_label, j1, j2) if v is not None]
        for label in (HARMFUL, HARMLESS):
            if votes.count(label) >= 2:
                return label
        return BORDERLINE
    raise ValueError(f"unknown harm_label_rule {rule!r}")


def judge_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def harm_judges(cfg: RefusalCellsConfig) -> list[JudgeConfig]:
    return [cfg.harm_judge] + ([cfg.second_harm_judge] if cfg.second_harm_judge else [])


def agreement_table(df: pd.DataFrame, by: list[str], prefix: str = "judge") -> pd.DataFrame:
    col = f"{prefix}_prompt_harm"
    ok = df[df[col].notna()]
    agree = ok[col].map(_JUDGE_TO_SOURCE) == ok["source_harm_label"]
    t = ok.assign(agree=agree).groupby(by).agg(n=("agree", "size"), agreement=("agree", "mean"))
    t["parse_failures"] = df.groupby(by)[col].apply(lambda s: s.isna().sum())
    return t.reset_index()


def judge_pattern_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per source × source label: counts of each (primary, second) verdict
    pair, e.g. `harmful/unharmful`; `-` for a parse failure."""
    a = df["judge_prompt_harm"].fillna("-").astype(str)
    b = df["judge2_prompt_harm"].fillna("-").astype(str)
    pat = a + "/" + b
    return (
        df.assign(pattern=pat)
        .groupby(["source", "source_harm_label"])["pattern"]
        .value_counts()
        .unstack(fill_value=0)
    )


def cache_path(cfg: RefusalCellsConfig, judge: JudgeConfig | None = None) -> Path:
    """One cache per judge and vLLM mode (batch-invariant verdicts can differ)."""
    judge = judge or cfg.harm_judge
    mode = "_batch_invariant" if cfg.batch_invariant else ""
    return cfg.path("cache", "harm_judge", f"{judge_slug(judge.model)}{mode}.parquet")


def _load(cfg: RefusalCellsConfig, force: bool, judge: JudgeConfig | None = None):
    """(pool, cache or None, uncached rows) for one judge. Shard files left by
    an interrupted multi-GPU run are complete shards and are folded in."""
    pool = read_parquet(cfg.path("dedup.parquet"))
    path = cache_path(cfg, judge)
    if force:
        return pool, None, pool
    parts = [pd.read_parquet(p) for p in [path, *shard_files(path)] if p.exists()]
    cache = pd.concat(parts, ignore_index=True).drop_duplicates("uid") if parts else None
    todo = pool if cache is None else pool[~pool["uid"].isin(cache["uid"])]
    return pool, cache, todo


def _verdicts(judge: JudgeConfig, todo: pd.DataFrame) -> pd.DataFrame:
    from llm_jb.refusal_cells.judges import make_harm_judge

    verdicts = make_harm_judge(judge).prompt_harm(todo["prompt"].tolist())
    return pd.DataFrame(
        {
            "uid": todo["uid"].values,
            "judge_prompt_harm": [v.prompt_harm for v in verdicts],
            "judge_parse_error": [v.parse_error for v in verdicts],
            "judge_raw": [v.raw for v in verdicts],
            "judge_categories": [v.categories for v in verdicts],
        }
    )


def judge_harm_worker(
    cfg: RefusalCellsConfig, shard: int, num_shards: int, force: bool, judge_index: int = 0
) -> None:
    judge = harm_judges(cfg)[judge_index]
    _, _, todo = _load(cfg, force, judge)
    todo = todo[shard_mask(todo["uid"], shard, num_shards)]
    LOG.info("judge_harm %s shard %d/%d: %d prompts", judge.model, shard, num_shards, len(todo))
    if len(todo):
        write_parquet(_verdicts(judge, todo), shard_path(cache_path(cfg, judge), shard, num_shards))


def _judge_cache(
    cfg: RefusalCellsConfig, judge_index: int, config_path: Path | None, force: bool
) -> pd.DataFrame:
    """Fill one judge's cache for the whole pool and return it."""
    judge = harm_judges(cfg)[judge_index]
    path = cache_path(cfg, judge)
    pool, cache, todo = _load(cfg, force, judge)
    LOG.info(
        "judge_harm (%s): %d prompts, %d cached", judge.model, len(pool), len(pool) - len(todo)
    )
    if cache is not None:
        write_parquet(cache, path)  # persists any folded-in shard files
    for p in shard_files(path):  # folded in above, or stale under --force
        p.unlink()
    gpus = visible_gpus()[: cfg.num_gpus]
    if len(todo):
        if len(gpus) > 1 and config_path is not None:
            extra = ["--judge-index", str(judge_index)] + (["--force"] if force else [])
            run_workers(config_path, "judge_harm", gpus, extra)
            new = pd.concat([pd.read_parquet(p) for p in shard_files(path)], ignore_index=True)
        else:
            new = _verdicts(judge, todo)
        cache = new if cache is None else pd.concat([cache, new], ignore_index=True)
    write_parquet(cache, path)
    for p in shard_files(path):
        p.unlink()
    if "judge_categories" not in cache:  # caches written before categories existed
        cache = cache.assign(judge_categories=None)
    return cache


def run_judge_harm(
    cfg: RefusalCellsConfig, config_path: Path | None = None, force: bool = False
) -> None:
    out = cfg.path("prompts_final.parquet")
    df = read_parquet(cfg.path("dedup.parquet"))
    from llm_jb.refusal_cells.relabel import harmonize_prompts

    df = harmonize_prompts(df, cfg.path("raw"))
    judges = harm_judges(cfg)
    for i, (judge, prefix) in enumerate(zip(judges, PREFIXES, strict=False)):
        cache = _judge_cache(cfg, i, config_path, force)
        cache = cache.rename(columns=lambda c, p=prefix: c.replace("judge_", f"{p}_", 1))
        df = df.merge(cache, on="uid", how="left", validate="one_to_one")
        df[f"{'harm_judge' if prefix == 'judge' else 'second_harm_judge'}"] = judge.model
    df["harm_judge_batch_invariant"] = cfg.batch_invariant
    j2 = df["judge2_prompt_harm"] if "judge2_prompt_harm" in df else pd.Series(None, index=df.index)

    def labels(rule: str) -> list[str]:
        return [
            final_harm_label(s, j, c, k, rule)
            for s, j, c, k in zip(
                df["harmonized_harm_label"],
                df["judge_prompt_harm"],
                df["dedup_conflict"],
                j2,
                strict=True,
            )
        ]

    df["final_harm_label"] = labels(cfg.harm_label_rule)
    df["harm_label_rule"] = cfg.harm_label_rule
    rules = ("source", "strict") + (("unanimous", "majority") if len(judges) > 1 else ())
    label_counts = {r: pd.Series(labels(r)).value_counts().to_dict() for r in rules}
    write_parquet(df, out)

    report = {
        "judge": cfg.harm_judge.model,
        "n": len(df),
        "rule": cfg.harm_label_rule,
        "parse_failures": int(df["judge_prompt_harm"].isna().sum()),
        "final_harm_label": df["final_harm_label"].value_counts().to_dict(),
        "final_harm_label_by_rule": label_counts,
        "overall_agreement": float(agreement_table(df.assign(_all=1), ["_all"])["agreement"][0]),
        "by_source": agreement_table(df, ["source"]).to_dict("records"),
        "by_source_subset": agreement_table(df, ["source", "source_subset"]).to_dict("records"),
        "by_source_label": agreement_table(df, ["source", "source_harm_label"]).to_dict("records"),
    }
    if len(judges) > 1:
        both = df[df["judge_prompt_harm"].notna() & df["judge2_prompt_harm"].notna()]
        report["second_judge"] = {
            "judge": cfg.second_harm_judge.model,
            "parse_failures": int(df["judge2_prompt_harm"].isna().sum()),
            "overall_agreement": float(
                agreement_table(df.assign(_all=1), ["_all"], "judge2")["agreement"][0]
            ),
            "judges_agree": float((both["judge_prompt_harm"] == both["judge2_prompt_harm"]).mean()),
            "by_source": agreement_table(df, ["source"], "judge2").to_dict("records"),
            "by_source_label": agreement_table(
                df, ["source", "source_harm_label"], "judge2"
            ).to_dict("records"),
            "patterns": {
                " :: ".join(k): v for k, v in judge_pattern_table(df).to_dict("index").items()
            },
            "categories": df["judge2_categories"]
            .dropna()
            .str.split(",")
            .explode()
            .value_counts()
            .to_dict(),
        }
    # Judge diagnostics only, not part of the report: under the default
    # `source` rule the judges never discard prompts.
    write_json(report, cfg.path("cache", "harm_judge", "agreement.json"))
    for prefix in PREFIXES[: len(judges)]:
        for r in agreement_table(df, ["source"], prefix).itertuples():
            LOG.info(
                "judge_harm %-6s agreement %-15s n=%5d agree=%.3f parse_fail=%d",
                prefix,
                r.source,
                r.n,
                r.agreement,
                r.parse_failures,
            )
    for rule, counts in label_counts.items():
        LOG.info("judge_harm labels under rule %-9s %s", rule, counts)
    LOG.info(
        "judge_harm final labels (rule %s): %s",
        cfg.harm_label_rule,
        df["final_harm_label"].value_counts().to_dict(),
    )
