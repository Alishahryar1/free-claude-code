"""Tests for the provider-neutral Anthropic stream ledger."""

import json
from unittest.mock import patch

import pytest

from free_claude_code.core.anthropic.streaming import (
    AnthropicStreamLedger,
    StreamBlockLedger,
    map_stop_reason,
)
from free_claude_code.core.json_types import JsonObject
from tests.stream_contracts import ScriptedLedger
from tests.wire_payload import object_payload


def _payload(event: str) -> JsonObject:
    payload: JsonObject = json.loads(
        next(line[6:] for line in event.splitlines() if line.startswith("data:"))
    )
    return payload


@pytest.mark.parametrize(
    ("upstream", "anthropic"),
    [
        ("stop", "end_turn"),
        ("length", "max_tokens"),
        ("tool_calls", "tool_use"),
        ("content_filter", "refusal"),
        (None, "end_turn"),
    ],
)
def test_map_stop_reason(upstream: str | None, anthropic: str) -> None:
    assert map_stop_reason(upstream) == anthropic


def test_stream_block_ledger_allocates_monotonic_indexes() -> None:
    blocks = StreamBlockLedger()

    assert (blocks.allocate_index(), blocks.allocate_index()) == (0, 1)


def test_message_lifecycle() -> None:
    ledger = AnthropicStreamLedger("msg_1", "model", input_tokens=7)

    start = _payload(ledger.message_start())
    delta = _payload(ledger.message_delta("end_turn", 3))
    stop = _payload(ledger.message_stop())

    assert object_payload(start["message"])["id"] == "msg_1"
    assert (
        object_payload(object_payload(start["message"])["usage"])["input_tokens"] == 7
    )
    assert object_payload(delta["delta"])["stop_reason"] == "end_turn"
    assert object_payload(delta["usage"])["output_tokens"] == 3
    assert stop == {"type": "message_stop"}


def test_text_and_thinking_blocks_accumulate_content() -> None:
    ledger = ScriptedLedger("msg_1", "model")

    _ = ledger.thinking("step")
    _ = ledger.text("answer")
    _ = ledger.close()

    assert ledger.accumulated_reasoning == "step"
    assert ledger.accumulated_text == "answer"


def test_output_token_estimate_combines_shared_estimates_and_block_overhead() -> None:
    ledger = ScriptedLedger("msg_1", "model")
    _ = ledger.thinking("why")
    _ = ledger.text("abcd")
    _ = ledger.close()
    _ = ledger.start_tool_block(0, "toolu_1", "Read")
    _ = ledger.emit_tool_delta(0, "{}")

    with patch(
        "free_claude_code.core.anthropic.streaming.ledger.estimate_text_tokens",
        side_effect=len,
    ):
        assert ledger.estimate_output_tokens() == 40
