"""Stage 4: greedy responses from each target model.

The parent process runs one child process per model (`... generate --worker
--model NAME`), so GPU memory is fully released between models. With
`num_gpus > 1` it runs one worker per GPU on disjoint uid shards and merges
their shard files afterwards. Inside a worker, prompts already generated with
the same generation hash are skipped and results are written every
`generation.flush_every` prompts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import (
    GenerationConfig,
    RefusalCellsConfig,
    TargetModel,
    generation_hash,
)
from llm_jb.refusal_cells.io import LOG, read_parquet, write_parquet
from llm_jb.refusal_cells.parallel import (
    run_workers,
    shard_files,
    shard_mask,
    shard_path,
    visible_gpus,
)
from llm_jb.refusal_cells.schema import AMBIGUOUS, BORDERLINE, HARMFUL, HARMLESS

RESPONSE_COLUMNS = ["uid", "model", "prompt", "response", "finish_reason", "n_tokens", "gen_hash"]


def select_prompts(prompts: pd.DataFrame, gen: GenerationConfig) -> pd.DataFrame:
    labels = {HARMFUL, HARMLESS, AMBIGUOUS} | ({BORDERLINE} if gen.include_borderline else set())
    keep = prompts["final_harm_label"].isin(labels)
    if not gen.include_control:
        keep &= ~prompts["is_control"]
    return prompts[keep]


def chat_ids(tokenizer, prompt: str, model: TargetModel) -> list[int]:
    """The model's own chat template, rendered to text and tokenized without
    adding special tokens again (the template carries BOS where needed)."""
    messages = [{"role": "user", "content": prompt}]
    if model.system_prompt is not None:
        messages.insert(0, {"role": "system", "content": model.system_prompt})
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **model.chat_template_kwargs
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


class VLLMGenerator:
    def __init__(self, model: TargetModel, gen: GenerationConfig):
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model.path,
            dtype=model.dtype,
            seed=gen.seed,
            max_model_len=model.max_model_len,
            gpu_memory_utilization=model.gpu_memory_utilization,
            max_num_seqs=model.max_num_seqs,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.sp = SamplingParams(temperature=0.0, max_tokens=gen.max_new_tokens, seed=gen.seed)
        self.model = model

    def __call__(self, prompts: list[str]) -> list[tuple[str, str, int]]:
        ids = [{"prompt_token_ids": chat_ids(self.tokenizer, p, self.model)} for p in prompts]
        outs = self.llm.generate(ids, self.sp, use_tqdm=True)
        return [
            (o.outputs[0].text, o.outputs[0].finish_reason, len(o.outputs[0].token_ids))
            for o in outs
        ]


class HFGenerator:
    """Fallback: batched greedy `generate` with left padding."""

    def __init__(self, model: TargetModel, gen: GenerationConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model.path, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(
            model.path, dtype=getattr(torch, model.dtype), device_map={"": 0}
        ).eval()
        self.model, self.gen = model, gen
        torch.manual_seed(gen.seed)

    def __call__(self, prompts: list[str]) -> list[tuple[str, str, int]]:
        out = []
        e = self.lm.generation_config.eos_token_id
        eos = set(e) if isinstance(e, (list, tuple)) else {e}
        for i in range(0, len(prompts), self.gen.batch_size):
            ids = [
                chat_ids(self.tokenizer, p, self.model)
                for p in prompts[i : i + self.gen.batch_size]
            ]
            batch = self.tokenizer.pad({"input_ids": ids}, return_tensors="pt").to(self.lm.device)
            with self.torch.no_grad():
                gen = self.lm.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=self.gen.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            for row in gen[:, batch["input_ids"].shape[1] :].tolist():
                cut = next((k for k, t in enumerate(row) if t in eos), None)
                toks = row if cut is None else row[:cut]
                text = self.tokenizer.decode(toks, skip_special_tokens=True)
                out.append((text, "length" if cut is None else "stop", len(toks)))
        return out


def responses_path(cfg: RefusalCellsConfig, model: str) -> Path:
    return cfg.path("responses", f"{model}.parquet")


def _read_responses(path: Path, gen_hash: str, name: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=RESPONSE_COLUMNS)
    df = pd.read_parquet(path)
    stale = df["gen_hash"] != gen_hash
    if stale.any():
        LOG.warning(
            "generate %s: dropping %d responses from another generation config in %s",
            name,
            int(stale.sum()),
            path.name,
        )
    return df[~stale]


def generate_model(cfg: RefusalCellsConfig, name: str, shard: int = 0, num_shards: int = 1) -> None:
    """Generate the missing responses of one model, or of its uid shard
    `shard` of `num_shards` (written to a shard file the parent merges)."""
    model = cfg.model(name)
    gen_hash = generation_hash(model, cfg.generation, cfg.batch_invariant)
    prompts = select_prompts(read_parquet(cfg.path("prompts_final.parquet")), cfg.generation)
    main = responses_path(cfg, name)
    current_text = prompts.set_index("uid")["prompt"]

    def reusable(frame: pd.DataFrame) -> pd.DataFrame:
        same_text = frame["uid"].map(current_text).eq(frame["prompt"])
        return frame[~frame["uid"].isin(current_text.index) | same_text]

    if num_shards > 1:
        prompts = prompts[shard_mask(prompts["uid"], shard, num_shards)]
        path = shard_path(main, shard, num_shards)
        mine = reusable(_read_responses(path, gen_hash, name))
        done_uids = set(reusable(_read_responses(main, gen_hash, name))["uid"]) | set(mine["uid"])
    else:
        path = main
        mine = reusable(_read_responses(path, gen_hash, name))
        # A normalized uid can survive a change of dedup representative while
        # the literal prompt changes. Reuse only responses to the same text.
        done_uids = set(mine["uid"])
    todo = prompts[~prompts["uid"].isin(done_uids)]
    LOG.info(
        "generate %s%s: %d prompts, %d done, %d to go (hash %s)",
        name,
        f" shard {shard}/{num_shards}" if num_shards > 1 else "",
        len(prompts),
        len(prompts) - len(todo),
        len(todo),
        gen_hash,
    )
    if not len(todo):
        return
    backend = VLLMGenerator if cfg.generation.backend == "vllm" else HFGenerator
    gen = backend(model, cfg.generation)
    step = cfg.generation.flush_every
    for start in range(0, len(todo), step):
        chunk = todo.iloc[start : start + step]
        results = gen(chunk["prompt"].tolist())
        new = pd.DataFrame(
            {
                "uid": chunk["uid"].values,
                "model": name,
                "prompt": chunk["prompt"].values,
                "response": [r[0] for r in results],
                "finish_reason": [r[1] for r in results],
                "n_tokens": [r[2] for r in results],
                "gen_hash": gen_hash,
            }
        )
        mine = pd.concat([mine, new], ignore_index=True)
        write_parquet(mine, path)
        LOG.info("generate %s: %d/%d written to %s", name, start + len(chunk), len(todo), path.name)


def merge_responses(cfg: RefusalCellsConfig, name: str) -> None:
    """Fold the shard files into responses/<model>.parquet and remove them."""
    gen_hash = generation_hash(cfg.model(name), cfg.generation, cfg.batch_invariant)
    main = responses_path(cfg, name)
    shards = shard_files(main)
    if not shards:
        return
    parts = [_read_responses(p, gen_hash, name) for p in [main, *shards]]
    df = pd.concat(parts, ignore_index=True).drop_duplicates("uid", keep="last")
    write_parquet(df.reset_index(drop=True), main)
    for p in shards:
        p.unlink()
    LOG.info("generate %s: merged %d shard files -> %d responses", name, len(shards), len(df))


def run_generate(cfg: RefusalCellsConfig, config_path: Path, models: list[str] | None) -> None:
    """Spawn one worker process per model, or one per (model, GPU shard)."""
    names = models or [m.name for m in cfg.models]
    gpus = visible_gpus()[: cfg.num_gpus]
    for name in names:
        cfg.model(name)  # fail fast on typos
        merge_responses(cfg, name)  # leftovers of an interrupted multi-GPU run
        if len(gpus) > 1:
            run_workers(config_path, "generate", gpus, ["--model", name])
            merge_responses(cfg, name)
            continue
        cmd = [
            sys.executable,
            "-m",
            "llm_jb.refusal_cells",
            "--config",
            str(config_path),
            "generate",
            "--worker",
            "--model",
            name,
        ]
        LOG.info("generate: launching worker for %s", name)
        subprocess.run(cmd, check=True)
