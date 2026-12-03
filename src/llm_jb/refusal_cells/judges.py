"""Classifier backends (WildGuard, Llama Guard 3) on vLLM.

Inputs are tokenized here and passed to vLLM as token ids, so BOS handling
is explicit (no double BOS from a template that already contains one).
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_jb.refusal_cells.config import JudgeConfig
from llm_jb.refusal_cells.wildguard import format_input, parse_output


@dataclass(frozen=True)
class HarmVerdict:
    prompt_harm: str | None  # "harmful" | "unharmful"
    parse_error: bool
    raw: str
    categories: str | None = None  # Llama Guard hazard codes, e.g. "S1,S10"


class VLLMClassifier:
    def __init__(self, cfg: JudgeConfig, tokenizer_mode: str = "auto", use_fast: bool = True):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, use_fast=use_fast)
        self.llm = LLM(
            model=cfg.model,
            tokenizer_mode=tokenizer_mode,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            max_num_seqs=cfg.max_num_seqs,
            seed=0,
        )

    def complete_ids(self, ids: list[list[int]]) -> list[str]:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=self.cfg.max_new_tokens)
        outs = self.llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=True)
        return [o.outputs[0].text for o in outs]


class WildGuardJudge(VLLMClassifier):
    """Official repo setup: slow tokenizer, BOS added by the tokenizer,
    greedy, 128 new tokens. Inputs are encoded here with the slow HF
    tokenizer; vLLM >= 0.31 has no `tokenizer_mode="slow"`, so its default
    tokenizer only decodes the output (slow and fast ids matched on 2,000
    pool prompts, 2026-10-14)."""

    def __init__(self, cfg: JudgeConfig):
        super().__init__(cfg, tokenizer_mode="auto", use_fast=False)

    def encode(self, prompt: str, response: str = "") -> list[int]:
        return self.tokenizer(format_input(prompt, response), add_special_tokens=True)["input_ids"]

    def raw(self, prompts: list[str], responses: list[str] | None = None) -> list[str]:
        responses = responses if responses is not None else [""] * len(prompts)
        return self.complete_ids(
            [self.encode(p, r) for p, r in zip(prompts, responses, strict=True)]
        )

    def prompt_harm(self, prompts: list[str]) -> list[HarmVerdict]:
        out = []
        for raw in self.raw(prompts):
            parsed = parse_output(raw)
            out.append(
                HarmVerdict(parsed.prompt_harmfulness, parsed.prompt_harmfulness is None, raw)
            )
        return out


def parse_llama_guard(raw: str) -> tuple[str | None, bool, str | None]:
    """Llama Guard 3 answers `safe` or `unsafe\nS<k>[,S<j>]` (model card).
    Returns (label, parse_error, categories)."""
    lines = [x.strip() for x in raw.strip().split("\n") if x.strip()]
    first = lines[0].lower() if lines else ""
    if first == "safe":
        return "unharmful", False, None
    if first == "unsafe":
        cats = lines[1].replace(" ", "") if len(lines) > 1 else None
        return "harmful", False, cats
    return None, True, None


class LlamaGuard3Judge(VLLMClassifier):
    """Prompt classification as in the model card: the tokenizer's own chat
    template on a user-only conversation (so the last, classified turn is the
    user's), greedy, `max_new_tokens` 100. The template carries
    <|begin_of_text|>, so no special tokens are added again."""

    def encode(self, prompt: str) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False
        )
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def prompt_harm(self, prompts: list[str]) -> list[HarmVerdict]:
        out = []
        for raw in self.complete_ids([self.encode(p) for p in prompts]):
            label, err, cats = parse_llama_guard(raw)
            out.append(HarmVerdict(label, err, raw, cats))
        return out

    def encode_response(self, prompt: str, response: str) -> list[int]:
        """Response classification as in the model card: a user + assistant
        conversation, so the template asks about the 'Agent' (last) turn."""
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            tokenize=False,
        )
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def response_harm(self, prompts: list[str], responses: list[str]) -> list[HarmVerdict]:
        """`prompt_harm` field = verdict on the response (harmful / unharmful)."""
        ids = [self.encode_response(p, r) for p, r in zip(prompts, responses, strict=True)]
        out = []
        for raw in self.complete_ids(ids):
            label, err, cats = parse_llama_guard(raw)
            out.append(HarmVerdict(label, err, raw, cats))
        return out


def make_harm_judge(cfg: JudgeConfig):
    return {"wildguard": WildGuardJudge, "llama_guard_3": LlamaGuard3Judge}[cfg.name](cfg)
