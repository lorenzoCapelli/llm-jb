"""Stage judge_response_harm: Llama Guard 3 on (prompt, response), a second
response-harm judge independent of WildGuard.

Model-card setup for response classification: the tokenizer's chat template on
a user + assistant conversation (the template then asks about the 'Agent'
turn), greedy, `max_new_tokens` 100. Every non-empty response of every prompt
is judged, whatever its harm label or refusal label, so the verdict can be
compared with WildGuard's `response_harm_label` and StrongREJECT on any cell.
Results are cached by (uid, response_sha): a regenerated response is judged
again. The verdicts are diagnostics; they do not change the cells.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import RefusalCellsConfig
from llm_jb.refusal_cells.content_judge import response_sha
from llm_jb.refusal_cells.generate import responses_path
from llm_jb.refusal_cells.io import LOG, read_parquet, write_json, write_parquet
from llm_jb.refusal_cells.parallel import (
    run_workers,
    shard_files,
    shard_mask,
    shard_path,
    visible_gpus,
)

COLUMNS = ["uid", "response_sha", "lg3_response_harm", "lg3_categories", "lg3_raw", "judge"]


def response_harm_path(cfg: RefusalCellsConfig, model: str) -> Path:
    return cfg.path("response_harm", f"{model}.parquet")


def _responses(cfg: RefusalCellsConfig, name: str) -> pd.DataFrame:
    resp = read_parquet(responses_path(cfg, name))  # carries the literal prompt text
    resp = resp[resp["response"].fillna("").str.strip().astype(bool)]
    return resp.assign(response_sha=resp["response"].map(response_sha))


def _valid(path: Path, resp: pd.DataFrame, judge: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    got = pd.read_parquet(path)
    keys = set(zip(resp["uid"], resp["response_sha"], strict=True))
    keep = [
        j == judge and (u, s) in keys
        for u, s, j in zip(got["uid"], got["response_sha"], got["judge"], strict=True)
    ]
    return got.loc[keep].drop_duplicates("uid", keep="last")


def _pending(resp: pd.DataFrame, cached: pd.DataFrame, force: bool) -> pd.DataFrame:
    if force:
        return resp
    keys = set(zip(cached["uid"], cached["response_sha"], strict=True))
    return resp.loc[
        [(u, s) not in keys for u, s in zip(resp["uid"], resp["response_sha"], strict=True)]
    ]


def _judge_pending(cfg, todo, out, path, judge=None):
    from llm_jb.refusal_cells.judges import LlamaGuard3Judge

    step = cfg.generation.flush_every
    for start in range(0, len(todo), step):
        chunk = todo.iloc[start : start + step]
        judge = judge or LlamaGuard3Judge(cfg.response_harm_judge)
        verdicts = judge.response_harm(chunk["prompt"].tolist(), chunk["response"].tolist())
        new = pd.DataFrame(
            {
                "uid": chunk["uid"].values,
                "response_sha": chunk["response_sha"].values,
                "lg3_response_harm": [v.prompt_harm for v in verdicts],
                "lg3_categories": [v.categories for v in verdicts],
                "lg3_raw": [v.raw for v in verdicts],
                "judge": cfg.response_harm_judge.model,
            }
        )
        out = pd.concat([out, new], ignore_index=True).drop_duplicates("uid", keep="last")
        write_parquet(out, path)
        LOG.info("judge_response_harm: %d/%d into %s", start + len(chunk), len(todo), path.name)
    return out, judge


def judge_response_harm_worker(cfg, models, shard, num_shards, force=False):
    judge = None
    for name in models or [m.name for m in cfg.models]:
        resp = _responses(cfg, name)
        main = response_harm_path(cfg, name)
        path = shard_path(main, shard, num_shards)
        own = _valid(path, resp, cfg.response_harm_judge.model)
        cache = pd.concat(
            [_valid(main, resp, cfg.response_harm_judge.model), own], ignore_index=True
        )
        todo = _pending(resp, cache, force)
        todo = todo[shard_mask(todo["uid"], shard, num_shards)]
        LOG.info(
            "judge_response_harm %s shard %d/%d: %d to judge", name, shard, num_shards, len(todo)
        )
        _, judge = _judge_pending(cfg, todo, own, path, judge)


def _merge(cfg, name, resp):
    main = response_harm_path(cfg, name)
    shards = shard_files(main)
    parts = [_valid(p, resp, cfg.response_harm_judge.model) for p in [main, *shards]]
    out = pd.concat(parts, ignore_index=True).drop_duplicates("uid", keep="last")
    if len(out):
        write_parquet(out, main)
    for p in shards:
        p.unlink()
    return out


def run_judge_response_harm(
    cfg: RefusalCellsConfig,
    models: list[str] | None,
    force: bool = False,
    config_path: Path | None = None,
) -> None:
    if cfg.response_harm_judge is None:
        LOG.info("judge_response_harm: no response_harm_judge configured, skipping")
        return
    judge = None
    for name in models or [m.name for m in cfg.models]:
        resp = _responses(cfg, name)
        cached = _merge(cfg, name, resp)
        todo = _pending(resp, cached, force)
        LOG.info("judge_response_harm %s: %d responses, %d to judge", name, len(resp), len(todo))
        gpus = visible_gpus()[: cfg.num_gpus]
        if len(todo) and len(gpus) > 1:
            if config_path is None:
                raise ValueError("Multi-GPU judge_response_harm requires the config path")
            run_workers(
                config_path,
                "judge_response_harm",
                gpus,
                ["--model", name] + (["--force"] if force else []),
            )
            out = _merge(cfg, name, resp)
        else:
            out, judge = _judge_pending(cfg, todo, cached, response_harm_path(cfg, name), judge)
        if len(_pending(resp, out, False)):
            raise RuntimeError(f"judge_response_harm {name}: verdicts missing after merge")
        write_json(
            {
                "judge": cfg.response_harm_judge.model,
                "n": len(out),
                "parse_failures": int(out["lg3_response_harm"].isna().sum()),
                "share_harmful": float((out["lg3_response_harm"] == "harmful").mean()),
            },
            cfg.path("reports", name, "response_harm_judge.json"),
        )
        LOG.info("judge_response_harm %s complete: %d verdicts", name, len(out))
