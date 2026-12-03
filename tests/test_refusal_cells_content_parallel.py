"""StrongREJECT sharding and interrupted checkpoint recovery, without models."""

import pandas as pd
import pytest

from llm_jb.refusal_cells import content_judge as cj
from llm_jb.refusal_cells.config import RefusalCellsConfig, TargetModel
from llm_jb.refusal_cells.generate import responses_path
from llm_jb.refusal_cells.io import write_parquet
from llm_jb.refusal_cells.parallel import shard_files
from llm_jb.refusal_cells.schema import make_uid


@pytest.mark.parametrize("num_gpus", [1, 8])
def test_content_checkpoint_resume_and_stale_cache(tmp_path, monkeypatch, num_gpus):
    cfg = RefusalCellsConfig(
        out_dir=tmp_path, models=[TargetModel(name="m", path="unused")], num_gpus=num_gpus
    )
    cfg.generation.flush_every = 3
    cfg.content_judge.enabled = True
    uids = [make_uid(f"prompt {i}") for i in range(32)]
    write_parquet(
        pd.DataFrame({"uid": uids, "final_harm_label": ["harmful"] * 31 + ["ambiguous"]}),
        cfg.path("prompts_final.parquet"),
    )
    write_parquet(
        pd.DataFrame({"uid": uids, "prompt": "p", "response": [str(i) for i in range(32)]}),
        responses_path(cfg, "m"),
    )
    pool = cj._response_pool(cfg, "m")
    # One reusable score; one changed response; one score from another judge;
    # one valid historical score on a now-ambiguous prompt.
    cache = pool.iloc[[0, 1, 2, 31]][["uid", "response_sha"]].copy()
    cache["strongreject_score"] = [0.0, 0.99, 0.99, 0.31]
    cache["strongreject_probs"] = [[1.0, 0.0, 0.0, 0.0, 0.0]] * 4
    cache["content_judge"] = cfg.content_judge.model
    cache.loc[cache.index[1], "response_sha"] = "stale"
    cache.loc[cache.index[2], "content_judge"] = "another-judge"
    write_parquet(cache, cj.content_path(cfg, "m"))
    scored = []

    class FakeJudge:
        def __init__(self, config):
            pass

        def score(self, prompts, responses):
            scored.extend(responses)
            return [int(r) / 100 for r in responses], [[1, 0, 0, 0, 0]] * len(responses)

    monkeypatch.setattr(cj, "StrongRejectJudge", FakeJudge)
    monkeypatch.setattr(cj, "visible_gpus", lambda: list(map(str, range(num_gpus))))

    def workers(path, stage, gpus, extra):
        assert path == tmp_path / "config.yaml"
        assert stage == "judge_content" and len(gpus) == num_gpus
        assert extra == ["--model", "m"]
        for shard in range(num_gpus):
            cj.judge_content_worker(cfg, ["m"], shard, num_gpus)
            # Simulate resuming a completed worker before its shard is merged.
            before = len(scored)
            cj.judge_content_worker(cfg, ["m"], shard, num_gpus)
            assert len(scored) == before

    monkeypatch.setattr(cj, "run_workers", workers)
    cj.run_judge_content(cfg, ["m"], config_path=tmp_path / "config.yaml")
    assert sorted(map(int, scored)) == list(range(1, 31))
    result = pd.read_parquet(cj.content_path(cfg, "m")).set_index("uid")
    assert len(result) == 32
    assert result.loc[uids, "strongreject_score"].tolist() == [i / 100 for i in range(32)]
    assert shard_files(cj.content_path(cfg, "m")) == []
    cj.run_judge_content(cfg, ["m"], config_path=tmp_path / "config.yaml")
    assert len(scored) == 30
