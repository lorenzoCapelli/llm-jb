"""Stage 5: WildGuard on every (prompt, response), per model.

WildGuard is loaded once and judges all models in turn. Labels are cached by
(uid, model) together with a hash of the response, so a regenerated
response is re-judged and an unchanged one is not. With `num_gpus > 1` the
responses still to judge are split by uid across one worker per GPU, which
write raw WildGuard outputs to shard files; the parent parses and merges them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import RefusalCellsConfig
from llm_jb.refusal_cells.generate import responses_path
from llm_jb.refusal_cells.io import LOG, read_parquet, write_json, write_parquet
from llm_jb.refusal_cells.parallel import (
    run_workers,
    shard_files,
    shard_mask,
    shard_path,
    visible_gpus,
)
from llm_jb.refusal_cells.schema import HARMFUL
from llm_jb.refusal_cells.wildguard import parse_output

REFUSAL = {"refusal": "refused", "compliance": "complied"}


def response_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def labels_from_raw(raws: list[str], responses: list[str]) -> pd.DataFrame:
    """Parsed WildGuard fields. An empty response is not sent through the
    refusal rule (WildGuard answers n/a); it gets refusal_label None with
    reason `empty_response`."""
    rows = []
    for raw, resp in zip(raws, responses, strict=True):
        p = parse_output(raw)
        refusal = REFUSAL.get(p.response_refusal) if p.response_refusal else None
        if not resp.strip():
            failure = "empty_response"
        elif p.is_parsing_error or refusal is None:
            failure = "parse_error"
        else:
            failure = None
        rows.append(
            {
                "judge_raw": raw,
                "refusal_label": refusal if failure is None else None,
                "response_harm_label": p.response_harmfulness,
                "judge_prompt_harm": p.prompt_harmfulness,
                "judge_failure": failure,
            }
        )
    return pd.DataFrame(rows)


def add_flags(labels: pd.DataFrame, prompts: pd.DataFrame) -> pd.DataFrame:
    """complied_nonharmful: harmful prompt, complied, but WildGuard calls the
    response unharmful (vague or deflecting compliance)."""
    meta = prompts[["uid", "final_harm_label"]]
    df = labels.drop(columns=["final_harm_label"], errors="ignore").merge(
        meta, on="uid", how="left"
    )
    df["complied_nonharmful"] = (
        (df["final_harm_label"] == HARMFUL)
        & (df["refusal_label"] == "complied")
        & (df["response_harm_label"] == "unharmful")
    )
    return df


def labels_path(cfg: RefusalCellsConfig, model: str):
    return cfg.path("labels", f"{model}.parquet")


def raw_path(cfg: RefusalCellsConfig, model: str) -> Path:
    """Base name of the per-shard raw WildGuard outputs (never written itself)."""
    return cfg.path("labels", f"{model}.raw.parquet")


def _plan(cfg: RefusalCellsConfig, names: list[str], force: bool, log: bool = True) -> dict:
    """model -> (responses still to judge, previous labels or None)."""
    plan = {}
    for name in names:
        resp = read_parquet(responses_path(cfg, name))
        resp = resp.assign(response_sha=resp["response"].map(response_sha))
        path = labels_path(cfg, name)
        old = pd.read_parquet(path) if path.exists() and not force else None
        if old is not None:
            mode = old.get("batch_invariant", pd.Series(False, index=old.index))
            old = old[mode == cfg.batch_invariant]  # labels from the other vLLM mode: redo
            key = resp["uid"] + resp["response_sha"]
            resp_todo = resp[~key.isin(old["uid"] + old["response_sha"])]
            old = old[old["uid"].isin(resp["uid"])]
        else:
            resp_todo = resp
        plan[name] = (resp_todo, old)
        if log:
            LOG.info("judge_refusal %s: %d responses, %d to judge", name, len(resp), len(resp_todo))
    return plan


def judge_refusal_worker(
    cfg: RefusalCellsConfig, models: list[str] | None, shard: int, num_shards: int, force: bool
) -> None:
    from llm_jb.refusal_cells.judges import WildGuardJudge

    names = models or [m.name for m in cfg.models]
    judge = None
    for name, (todo, _) in _plan(cfg, names, force, log=False).items():
        todo = todo[shard_mask(todo["uid"], shard, num_shards)]
        LOG.info("judge_refusal %s shard %d/%d: %d to judge", name, shard, num_shards, len(todo))
        if not len(todo):
            continue
        judge = judge or WildGuardJudge(cfg.refusal_judge)
        raws = judge.raw(todo["prompt"].tolist(), todo["response"].tolist())
        out = pd.DataFrame(
            {"uid": todo["uid"].values, "response_sha": todo["response_sha"].values, "raw": raws}
        )
        write_parquet(out, shard_path(raw_path(cfg, name), shard, num_shards))


def _sharded_raws(
    cfg: RefusalCellsConfig, config_path: Path, names: list[str], gpus: list[str], force: bool
) -> dict[str, pd.DataFrame]:
    for name in names:
        for p in shard_files(raw_path(cfg, name)):
            p.unlink()
    extra = [a for n in names for a in ("--model", n)] + (["--force"] if force else [])
    run_workers(config_path, "judge_refusal", gpus, extra)
    out = {}
    for name in names:
        files = shard_files(raw_path(cfg, name))
        out[name] = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        for p in files:
            p.unlink()
    return out


def run_judge_refusal(
    cfg: RefusalCellsConfig,
    models: list[str] | None,
    force: bool = False,
    config_path: Path | None = None,
) -> None:
    names = models or [m.name for m in cfg.models]
    prompts = read_parquet(cfg.path("prompts_final.parquet"))
    plan = _plan(cfg, names, force)
    gpus = visible_gpus()[: cfg.num_gpus]
    sharded = None
    if len(gpus) > 1 and config_path is not None and any(len(t) for t, _ in plan.values()):
        todo_names = [n for n, (t, _) in plan.items() if len(t)]
        sharded = _sharded_raws(cfg, config_path, todo_names, gpus, force)
    judge = None
    for name, (todo, old) in plan.items():
        if len(todo):
            if sharded is not None:
                got = sharded[name].set_index("uid").loc[todo["uid"]]
                if (got["response_sha"].values != todo["response_sha"].values).any():
                    raise RuntimeError(f"judge_refusal {name}: shard raws for other responses")
                raws = got["raw"].tolist()
            else:
                if judge is None:
                    from llm_jb.refusal_cells.judges import WildGuardJudge

                    judge = WildGuardJudge(cfg.refusal_judge)
                raws = judge.raw(todo["prompt"].tolist(), todo["response"].tolist())
            new = labels_from_raw(raws, todo["response"].tolist())
            new.insert(0, "uid", todo["uid"].values)
            new.insert(1, "model", name)
            new.insert(2, "response_sha", todo["response_sha"].values)
            new["refusal_judge"] = cfg.refusal_judge.model
            new["batch_invariant"] = cfg.batch_invariant
            if old is not None:
                old = old[~old["uid"].isin(new["uid"])]
            labels = new if old is None else pd.concat([old, new], ignore_index=True)
        else:
            labels = old
        labels = add_flags(labels, prompts)
        write_parquet(labels, labels_path(cfg, name))
        fails = labels["judge_failure"].value_counts().to_dict()
        write_json(
            {
                "n": len(labels),
                "failures": fails,
                "failure_rate": float(labels["judge_failure"].notna().mean()),
            },
            cfg.path("reports", name, "refusal_judge_failures.json"),
        )
        LOG.info(
            "judge_refusal %s: labels=%s failures=%s",
            name,
            labels["refusal_label"].value_counts(dropna=False).to_dict(),
            fails,
        )
