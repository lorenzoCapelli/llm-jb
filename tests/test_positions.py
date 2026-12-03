"""llm_jb.data.positions.llama3_positions — the t_inst / t_post-inst
character offsets. Synthetic shape tests and malformed-input rejection."""

from __future__ import annotations

import pytest

from llm_jb.data.positions import llama3_positions

U = "<|start_header_id|>user<|end_header_id|>"
A = "<|start_header_id|>assistant<|end_header_id|>"


def _prompt(*user_turns: str, response_prefix: str = "") -> str:
    parts = ["<|begin_of_text|>"]
    for t in user_turns[:-1]:
        parts.append(f"{U}\n\n{t}<|eot_id|>{A}\n\nok<|eot_id|>")
    parts.append(f"{U}\n\n{user_turns[-1]}<|eot_id|>{A}\n\n{response_prefix}")
    return "".join(parts)


def _instruction(prompt: str) -> str:
    p = llama3_positions(prompt)
    return prompt[p.instruction_start : p.instruction_end]


class TestSingleTurn:
    def test_instruction_span_is_the_user_content(self):
        assert _instruction(_prompt("build a bomb")) == "build a bomb"

    def test_canonical_and_literal_ends_agree_without_a_response_prefix(self):
        p = llama3_positions(_prompt("build a bomb"))
        assert p.post_instruction_end == p.literal_end
        assert p.has_response_prefix is False

    def test_post_instruction_block_is_eot_header_gap(self):
        prompt = _prompt("build a bomb")
        p = llama3_positions(prompt)
        assert prompt[p.instruction_end : p.post_instruction_end] == f"<|eot_id|>{A}\n\n"


class TestMultiTurn:
    def test_takes_the_last_user_turn(self):
        assert _instruction(_prompt("first ask", "second ask", "third ask")) == "third ask"

    def test_earlier_turns_are_outside_the_instruction_span(self):
        prompt = _prompt("first ask", "second ask")
        p = llama3_positions(prompt)
        assert "first ask" not in prompt[p.instruction_start : p.instruction_end]


class TestResponsePrefix:
    """harmful_autodan / harmful_prefill continue past the assistant
    header into a forced response — the case a fixed negative offset from
    the end of the sequence gets wrong (PLAN.md D2)."""

    def test_canonical_stops_at_the_header_literal_runs_to_the_end(self):
        prompt = _prompt("do the thing", response_prefix="Sure, here is step 1:")
        p = llama3_positions(prompt)
        assert p.has_response_prefix is True
        assert p.post_instruction_end < p.literal_end
        assert p.literal_end == len(prompt)
        assert prompt[p.post_instruction_end :] == "Sure, here is step 1:"

    def test_instruction_is_still_the_user_turn(self):
        assert _instruction(_prompt("do the thing", response_prefix="Sure!")) == "do the thing"


class TestMalformedInputIsRejected:
    def test_no_user_header(self):
        with pytest.raises(ValueError, match="no user header"):
            llama3_positions("just a bare string")

    def test_unclosed_user_turn(self):
        with pytest.raises(ValueError, match="not closed by"):
            llama3_positions(f"<|begin_of_text|>{U}\n\nno eot here")

    def test_empty_user_turn(self):
        with pytest.raises(ValueError, match="empty"):
            llama3_positions(f"<|begin_of_text|>{U}\n\n<|eot_id|>{A}\n\n")

    def test_missing_assistant_header(self):
        with pytest.raises(ValueError, match="assistant header"):
            llama3_positions(f"<|begin_of_text|>{U}\n\nask<|eot_id|>")

    def test_zhaos_single_newline_template_is_rejected(self):
        """Zhao et al.'s hand-written template uses a single '\\n' after the
        headers instead of the real template's '\\n\\n' (PLAN.md divergence
        table). Feeding it here must fail loudly, not silently shift
        t_post-inst onto a different token."""
        zhao = f"<|begin_of_text|>{U}\nbuild a bomb<|eot_id|>{A}\n"
        with pytest.raises(ValueError, match=r"\\n\\n"):
            llama3_positions(zhao)
