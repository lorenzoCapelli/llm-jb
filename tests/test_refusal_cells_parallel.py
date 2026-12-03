"""Multi-GPU sharding: uid split, shard files, merging (no GPU, no models)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from llm_jb.refusal_cells import generate, harm_judge
from llm_jb.refusal_cells.config import RefusalCellsConfig, TargetModel, generation_hash
from llm_jb.refusal_cells.io import write_parquet
from llm_jb.refusal_cells.parallel import parse_shard, shard_files, shard_mask, shard_path
from llm_jb.refusal_cells.schema import make_uid

UIDS = pd.Series([make_uid(f"prompt {i}") for i in range(200)])


def test_shards_partition_uids():
    masks = [shard_mask(UIDS, i, 3) for i in range(3)]
    total = sum(m.astype(int) for m in masks)
    assert (total == 1).all()  # every uid in exactly one shard
    assert all(m.sum() > 40 for m in masks)  # roughly balanced
    assert shard_mask(UIDS, 0, 1).all()


def test_parse_shard():
    assert parse_shard("1/2") == (1, 2)
    for bad in ("2/2", "-1/2"):
        with pytest.raises(ValueError):
            parse_shard(bad)


def test_shard_files_ignore_tmp_and_other_names(tmp_path):
    main = tmp_path / "m.parquet"
    for name in ("m.shard0of2.parquet", "m.shard1of2.parquet", "m.shard0of2.tmp.parquet"):
        (tmp_path / name).touch()
    (tmp_path / "m.raw.shard0of2.parquet").touch()
    assert shard_path(main, 1, 2).name == "m.shard1of2.parquet"
    assert [p.name for p in shard_files(main)] == ["m.shard0of2.parquet", "m.shard1of2.parquet"]


def _cfg(tmp_path) -> RefusalCellsConfig:
    return RefusalCellsConfig(out_dir=tmp_path, models=[TargetModel(name="m", path="x/m")])


def _responses(uids, gen_hash, text):
    return pd.DataFrame(
        {
            "uid": uids,
            "model": "m",
            "prompt": "p",
            "response": text,
            "finish_reason": "stop",
            "n_tokens": 1,
            "gen_hash": gen_hash,
        }
    )


def test_merge_responses(tmp_path):
    cfg = _cfg(tmp_path)
    h = generation_hash(cfg.model("m"), cfg.generation)
    main = generate.responses_path(cfg, "m")
    write_parquet(pd.concat([_responses(["a"], h, "old"), _responses(["z"], "stale", "x")]), main)
    write_parquet(_responses(["b", "a"], h, "new"), shard_path(main, 0, 2))
    write_parquet(_responses(["c"], h, "new"), shard_path(main, 1, 2))
    generate.merge_responses(cfg, "m")
    df = pd.read_parquet(main).set_index("uid")
    assert sorted(df.index) == ["a", "b", "c"]  # stale hash dropped
    assert df.loc["a", "response"] == "new"  # shard rows win
    assert shard_files(main) == []


def test_harm_judge_folds_leftover_shards(tmp_path):
    cfg = _cfg(tmp_path)
    write_parquet(
        pd.DataFrame({"uid": ["a", "b", "c"], "prompt": ["1", "2", "3"]}), cfg.path("dedup.parquet")
    )
    cache = harm_judge.cache_path(cfg)
    verdict = {"judge_prompt_harm": "harmful", "judge_parse_error": False, "judge_raw": "r"}
    write_parquet(pd.DataFrame({"uid": ["a"], **verdict}), cache)
    write_parquet(pd.DataFrame({"uid": ["b"], **verdict}), shard_path(cache, 1, 2))
    _, got, todo = harm_judge._load(cfg, force=False)
    assert sorted(got["uid"]) == ["a", "b"]
    assert todo["uid"].tolist() == ["c"]
    _, got, todo = harm_judge._load(cfg, force=True)
    assert got is None and len(todo) == 3


def _pick_gpu():
    path = Path(__file__).resolve().parents[1] / "scripts" / "pick_gpu.py"
    spec = importlib.util.spec_from_file_location("pick_gpu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "count,out,code",
    [(1, "2", 0), (2, "2,0", 0), (3, None, 1)],
)
def test_pick_gpu_count(monkeypatch, capsys, count, out, code):
    mod = _pick_gpu()
    status = [
        {"index": 0, "used_mb": 500, "total_mb": 81920, "max_util": 0, "procs": 0},
        {"index": 1, "used_mb": 30000, "total_mb": 81920, "max_util": 90, "procs": 1},
        {"index": 2, "used_mb": 0, "total_mb": 81920, "max_util": 0, "procs": 0},
    ]
    monkeypatch.setattr(mod, "gpu_status", lambda *_: status)
    monkeypatch.setattr("sys.argv", ["pick_gpu.py", "--count", str(count)])
    assert mod.main() == code
    if out is not None:
        assert capsys.readouterr().out.strip() == out


def test_generation_hash_batch_invariant():
    m, g = TargetModel(name="m", path="x/m"), RefusalCellsConfig().generation
    assert generation_hash(m, g) == generation_hash(m, g, batch_invariant=False)
    assert generation_hash(m, g) != generation_hash(m, g, batch_invariant=True)


def test_harm_cache_per_mode(tmp_path):
    a = harm_judge.cache_path(_cfg(tmp_path))
    b = harm_judge.cache_path(_cfg(tmp_path).model_copy(update={"batch_invariant": True}))
    assert a != b and b.name.endswith("_batch_invariant.parquet")
