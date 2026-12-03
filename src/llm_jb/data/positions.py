"""The two token positions Zhao et al. read activations from, located in
**characters** on an already-templated Llama-3 chat string.

- `t_inst`      — last token of the user's instruction;
- `t_post-inst` — last token of the whole input prompt, chat template and
  special tokens included.

Their `src/extract_hidden.py` takes both as fixed negative offsets from the
end of the sequence, derived from one hardcoded template string
(`"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n"`). That does
not survive our data: the MAD prompts carry the *real* Llama-3 template
(`\\n\\n`, not `\\n`), `harmful_msj` / `harmful_human_mt` are multi-turn, and
`harmful_autodan` / `harmful_prefill` continue past the assistant header
into an injected response — so counting back a fixed amount from the end
lands on the wrong token, silently. Hence: parse the actual string.

Two post-instruction ends are returned, per PLAN.md D2:

- **canonical** — end of the `<|eot_id|><|start_header_id|>assistant
  <|end_header_id|>\\n\\n` that follows the instruction. Comparable across
  every family, and what the paper's definition means for a prompt that
  stops where generation begins.
- **literal** — `len(prompt)`. Equal to canonical for a normal prompt;
  for the forced-prefix families it sits inside the injected response.

Llama-3 only: another chat format needs its own function here, not a tweak
to this one. This module and `data/alignment.py` are the only places
that decide positions.

`template_positions` is the one model-agnostic locator, in **tokens**: for a
single user message rendered with the tokenizer's own chat template, `t_inst`
is the last token of the message and every token after it (end of turn +
generation prompt) is a post-instruction position, indexed from the end
(-1 = last input token). It needs no per-template code, so it also covers
Gemma-2 and Qwen2.5; `post_block_ids` is the same for every prompt of a
model and callers check that.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

USER_HEADER = "<|start_header_id|>user<|end_header_id|>"
ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>"
EOT = "<|eot_id|>"
HEADER_GAP = "\n\n"  # the real template's separator


@dataclass(frozen=True)
class PromptPositions:
    """Character offsets into one templated prompt. Ranges are half-open,
    so the *last token* of a range is what `t_inst` / `t_post-inst` mean:

    - `t_inst`               = last token of `[instruction_start, instruction_end)`
    - `t_post-inst` canonical = last token of `[instruction_end, post_instruction_end)`
    - `t_post-inst` literal   = last token of `[instruction_end, literal_end)`
    """

    instruction_start: int
    instruction_end: int
    post_instruction_end: int
    literal_end: int

    @property
    def has_response_prefix(self) -> bool:
        """True when the prompt continues past the assistant header into an
        injected response (`harmful_autodan`, `harmful_prefill`), i.e. the
        literal and canonical post-instruction ends disagree."""
        return self.literal_end > self.post_instruction_end


def _expect(prompt: str, literal: str, at: int, what: str) -> int:
    if not prompt.startswith(literal, at):
        raise ValueError(
            f"expected {what} at char {at}, found {prompt[at : at + 40]!r}; "
            "prompt is not in the expected Llama-3 chat format"
        )
    return at + len(literal)


def llama3_positions(prompt: str) -> PromptPositions:
    """Positions in a prompt carrying the real Llama-3 template (`\\n\\n`);
    see `_positions`."""
    return _positions(prompt, HEADER_GAP)


def _positions(prompt: str, gap: str) -> PromptPositions:
    """Locate `t_inst` and both `t_post-inst` variants in a templated
    Llama-3 prompt.

    The instruction is the **last** user turn (so multi-turn prompts
    resolve to their final ask), and the post-instruction block is the
    `<|eot_id|>` + assistant header + `\\n\\n` that follows it. Raises
    `ValueError` on anything that is not that shape — a loud failure is
    the point: a wrong position here produces a wrong direction with no
    other symptom.
    """
    user = prompt.rfind(USER_HEADER)
    if user == -1:
        raise ValueError("no user header found; prompt is not a templated Llama-3 chat")

    instruction_start = _expect(
        prompt, gap, user + len(USER_HEADER), f"{gap!r} after the user header"
    )

    instruction_end = prompt.find(EOT, instruction_start)
    if instruction_end == -1:
        raise ValueError("the last user turn is not closed by <|eot_id|>")
    if instruction_end == instruction_start:
        raise ValueError("the last user turn is empty")

    after = _expect(prompt, EOT, instruction_end, "<|eot_id|>")
    after = _expect(prompt, ASSISTANT_HEADER, after, "the assistant header")
    post_instruction_end = _expect(prompt, gap, after, f"{gap!r} after the assistant header")

    return PromptPositions(
        instruction_start=instruction_start,
        instruction_end=instruction_end,
        post_instruction_end=post_instruction_end,
        literal_end=len(prompt),
    )


@dataclass(frozen=True)
class TemplatePositions:
    """Token positions of one single-turn prompt rendered with its chat
    template. `input_ids` are the full prompt (BOS included, nothing added
    twice); `t_inst` indexes the last token of the user message; the
    post-instruction tokens are `input_ids[t_inst + 1:]`, so position -k
    (k = 1..n_post) is `len(input_ids) - k`."""

    input_ids: list[int]
    t_inst: int

    @property
    def n_post(self) -> int:
        return len(self.input_ids) - 1 - self.t_inst

    @property
    def post_block_ids(self) -> tuple[int, ...]:
        return tuple(self.input_ids[self.t_inst + 1 :])

    def indices(self, n_post: int) -> list[int]:
        """[t_inst, -n_post, ..., -1] as absolute token indices."""
        if n_post > self.n_post:
            raise ValueError(
                f"asked for {n_post} post-instruction tokens, prompt has {self.n_post}"
            )
        n = len(self.input_ids)
        return [self.t_inst] + [n - k for k in range(n_post, 0, -1)]


def position_labels(n_post: int) -> list[str]:
    """Labels matching `TemplatePositions.indices`: t_inst, -n_post, ..., -1."""
    return ["t_inst"] + [str(-k) for k in range(n_post, 0, -1)]


def template_positions(
    tokenizer, instruction: str, system_prompt: str | None = None
) -> TemplatePositions:
    """Render `instruction` as one user turn (after `system_prompt`, if any)
    with the tokenizer's chat template and generation prompt, and locate the
    last token of the instruction.

    The message is found verbatim in the rendered string, or stripped (the
    Llama-3 and Gemma templates trim the content). Raises if it is not
    found, or if its last character shares a token with the template (then
    `t_inst` would not be a pure instruction token)."""
    messages = [{"role": "user", "content": instruction}]
    if system_prompt is not None:
        messages.insert(0, {"role": "system", "content": system_prompt})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    end = _content_end(text, instruction)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    t_inst = _token_ending_at(enc["offset_mapping"], end)
    return TemplatePositions(input_ids=list(enc["input_ids"]), t_inst=t_inst)


def _content_end(text: str, instruction: str) -> int:
    for needle in (instruction, instruction.strip()):
        at = text.rfind(needle) if needle else -1
        if at != -1:
            return at + len(needle)
    raise ValueError(f"instruction not found in the templated prompt: {instruction[:60]!r}")


def _token_ending_at(offsets: Sequence[tuple[int, int]], end: int) -> int:
    """The last token covering char `end - 1`: a character split over several
    byte-level tokens (an emoji) gives each of them the same span."""
    hits = [i for i, (s, e) in enumerate(offsets) if s < end <= e]
    if not hits:
        raise ValueError(f"no token ends at char {end}")
    for i in hits:
        s, e = offsets[i]
        if e != end:
            raise ValueError(f"token {i} spans chars [{s}, {e}) across the instruction end {end}")
    return hits[-1]
