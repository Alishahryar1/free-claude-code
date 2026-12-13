"""Portable history preserves originals while adapting each destination copy."""

import json
from copy import deepcopy
from typing import Any, Literal, cast

import pytest

from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.history_replay import (
    AssociatedReplayRecord,
    HistoryMode,
    HistoryProtocol,
    HistoryReplayError,
    ReplayOrigin,
    ReplayRecord,
    decode_replay,
    encode_replay,
    prepare_history,
    resolve_messages_replay,
)
from free_claude_code.core.json_types import JsonObject
from tests.wire_payload import decode_object, object_array


def _origin(
    provider: str = "a",
    protocol: HistoryProtocol = "responses",
    connection: str = "connection-a",
    model: str = "arbitrary",
):
    return ReplayOrigin(provider, protocol, "https://example.org/v1", connection, model)


def _native() -> JsonObject:
    return {
        "type": "reasoning",
        "id": "rs_native:original",
        "summary": [],
        "encrypted_content": "opaque-native",
        "native_extension": {"v": 17},
    }


def test_response_history_roundtrip_across_providers_and_restart() -> None:
    native = _native()
    item = {
        **native,
        "encrypted_content": encode_replay(ReplayRecord(_origin(), native)),
    }
    saved = {
        "input": [
            item,
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "continue"},
        ]
    }
    original = deepcopy(saved)
    foreign = prepare_history(saved, _origin("b"))
    assert foreign["input"] == saved["input"][1:]
    restored = cast(
        dict[str, Any],
        prepare_history(
            decode_object(json.dumps(saved)), _origin(model="completely-different")
        ),
    )
    assert restored["input"][0] == native
    assert saved == original
    assert prepare_history(saved, _origin("b")) == foreign


@pytest.mark.parametrize("protocol", ["responses", "messages", "chat"])
def test_foreign_readable_reasoning_keeps_context_without_ciphertext(
    protocol: WireProtocol,
) -> None:
    native: JsonObject = {
        **_native(),
        "summary": [{"type": "summary_text", "text": "Search for the value."}],
    }
    carrier = encode_replay(ReplayRecord(_origin(), native))
    if protocol == "responses":
        saved = {
            "input": [
                {
                    "type": "reasoning",
                    "encrypted_content": carrier,
                    "summary": native["summary"],
                },
                {"role": "user", "content": "continue"},
            ]
        }
    elif protocol == "messages":
        saved = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "redacted_thinking", "data": carrier}],
                },
                {"role": "user", "content": "continue"},
            ]
        }
    else:
        saved = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_details": [
                        {"type": "reasoning.encrypted", "data": carrier}
                    ],
                },
                {"role": "user", "content": "continue"},
            ]
        }
    result = prepare_history(saved, _origin("b", protocol))
    rendered = json.dumps(result)
    assert ("Search for the value." in rendered) == (protocol == "responses")
    assert "[Earlier reasoning summary]" not in rendered
    assert "opaque-native" not in rendered
    assert "fcc:" not in rendered
    assert all(
        item.get("role") not in {"system", "developer"}
        for item in object_array(result.get("input", result.get("messages", [])))
    )


@pytest.mark.parametrize(
    "block",
    [
        {
            "type": "thinking",
            "thinking": "",
            "signature": "empty-signed",
            "extension": 17,
        },
        {"type": "thinking", "thinking": "keep exactly", "signature": "signature"},
        {"type": "redacted_thinking", "data": "hidden"},
    ],
)
def test_messages_native_blocks_are_exact_after_carrier_replay(
    block: JsonObject,
) -> None:
    origin = _origin(protocol="messages")
    carrier = encode_replay(ReplayRecord(origin, block))
    public = (
        {**block, "signature": carrier}
        if block["type"] == "thinking"
        else {"type": "redacted_thinking", "data": carrier}
    )
    saved = {"messages": [{"role": "assistant", "content": [public]}]}
    result = cast(dict[str, Any], prepare_history(saved, origin))
    assert result["messages"][0]["content"] == [block]


def test_native_replay_connection_is_scoped_but_model_name_is_not_a_rule() -> None:
    item = {
        **_native(),
        "encrypted_content": encode_replay(ReplayRecord(_origin(), _native())),
    }
    assert (
        prepare_history({"input": [item]}, _origin(connection="other"))["input"] == []
    )
    assert prepare_history({"input": [item]}, _origin(model="any-model"))["input"] == [
        _native()
    ]


def test_codec_rejects_malformed_and_nonfinite_payloads() -> None:
    with pytest.raises(HistoryReplayError):
        decode_replay("fcc:history:v1:broken")
    with pytest.raises(HistoryReplayError):
        encode_replay(
            ReplayRecord(_origin(), {"type": "reasoning", "extension": float("nan")})
        )


def test_legacy_naked_opaque_history_is_tried_unchanged() -> None:
    saved = {"input": [_native()]}
    assert prepare_history(saved, _origin("other")) == saved


@pytest.mark.parametrize("native_text", ["Full reasoning.", "Short summary."])
def test_legacy_chat_replay_materializes_all_readable_thinking_once(
    native_text: str,
) -> None:
    native: JsonObject = {
        "reasoning_content": native_text,
        "reasoning_details": [
            {"type": "reasoning.summary", "summary": "Short summary.", "index": 0}
        ],
    }
    carrier = encode_replay(ReplayRecord(_origin(protocol="chat"), native))
    body = {
        "messages": [
            {
                "role": "assistant",
                "content": "answer",
                "reasoning_details": [{"type": "reasoning.encrypted", "data": carrier}],
            }
        ]
    }
    original = deepcopy(body)
    prepared = prepare_history(body, _origin("b", "chat"), scope=HistoryMode.ALL)
    result = object_array(prepared["messages"])[0]
    assert result["content"] == "answer"
    assert "reasoning_details" not in result
    assert result["reasoning_content"] == (
        "Short summary."
        if native_text == "Short summary."
        else "Full reasoning.\nShort summary."
    )
    assert body == original


@pytest.mark.parametrize(
    "thinking",
    ["  Read first.\nThen edit.  ", "[Earlier reasoning]\nOriginal text.", ""],
)
def test_plain_reasoning_context_preserves_original_text_and_history(
    thinking: str,
) -> None:
    body = {
        "messages": [
            {"role": "assistant", "content": "Answer.", "reasoning_content": thinking},
            {"role": "user", "content": "Continue."},
        ]
    }
    original = deepcopy(body)

    result = prepare_history(body, _origin(protocol="chat"))

    assert result["messages"] == [
        {
            "role": "assistant",
            "content": "Answer.",
            "reasoning_content": thinking,
        },
        {"role": "user", "content": "Continue."},
    ]
    assert body == original


def _associated(
    part: Literal["anchor", "final"],
    data: str,
    *,
    group_id: str = "group-a",
    origin: ReplayOrigin | None = None,
):
    return encode_replay(
        AssociatedReplayRecord(
            origin or _origin(protocol="chat"),
            {"reasoning_details": [{"type": "reasoning.encrypted", "data": data}]},
            group_id,
            part,
        )
    )


@pytest.mark.parametrize("readable", [False, True])
def test_late_replay_replaces_snapshot_at_original_position(readable: bool) -> None:
    anchor = (
        {
            "type": "thinking",
            "thinking": "Plan.",
            "signature": _associated("anchor", "first"),
        }
        if readable
        else {"type": "redacted_thinking", "data": _associated("anchor", "first")}
    )
    text = {"type": "text", "text": "answer"}
    blocks = [
        anchor,
        text,
        {"type": "redacted_thinking", "data": _associated("final", "firstsecond")},
    ]
    original = deepcopy(blocks)
    resolved = resolve_messages_replay(blocks)
    assert len(resolved) == 2
    assert resolved[1] == text
    first = resolved[0]
    assert isinstance(first, dict)
    key = "signature" if readable else "data"
    value = first[key]
    assert isinstance(value, str)
    record = decode_replay(value)
    assert not isinstance(record, AssociatedReplayRecord)
    assert record.native["reasoning_details"] == [
        {"type": "reasoning.encrypted", "data": "firstsecond"}
    ]
    if readable:
        assert first["thinking"] == "Plan."
    assert blocks == original
    assert resolve_messages_replay(resolved) == resolved


@pytest.mark.parametrize("part", ["anchor", "final"])
def test_unpaired_replay_preserves_available_data(
    part: Literal["anchor", "final"],
) -> None:
    resolved = resolve_messages_replay(
        [{"type": "redacted_thinking", "data": _associated(part, "available")}]
    )
    block = resolved[0]
    assert isinstance(block, dict)
    value = block["data"]
    assert isinstance(value, str)
    assert decode_replay(value).native["reasoning_details"] == [
        {"type": "reasoning.encrypted", "data": "available"}
    ]
    assert not isinstance(decode_replay(value), AssociatedReplayRecord)


@pytest.mark.parametrize(
    "case",
    [
        "duplicate_anchor",
        "duplicate_final",
        "reversed",
        "different_model",
        "different_connection",
        "final_in_thinking",
    ],
)
def test_conflicting_replay_associations_are_rejected(case: str) -> None:
    anchor = {
        "type": "thinking",
        "thinking": "plan",
        "signature": _associated("anchor", "first"),
    }
    final = {"type": "redacted_thinking", "data": _associated("final", "firstsecond")}
    blocks = [anchor, final]
    if case == "duplicate_anchor":
        blocks.insert(1, deepcopy(anchor))
    elif case == "duplicate_final":
        blocks.append(deepcopy(final))
    elif case == "reversed":
        blocks.reverse()
    elif case in {"different_model", "different_connection"}:
        origin = (
            _origin(protocol="chat", model="other")
            if case == "different_model"
            else _origin(protocol="chat", connection="other")
        )
        final["data"] = _associated("final", "firstsecond", origin=origin)
    else:
        blocks[1] = {"type": "thinking", "thinking": "plan", "signature": final["data"]}
    with pytest.raises(HistoryReplayError):
        resolve_messages_replay(blocks)


def test_unrelated_native_and_older_replay_blocks_are_unchanged() -> None:
    blocks = [
        {"type": "thinking", "thinking": "native", "signature": "upstream-signature"},
        {
            "type": "redacted_thinking",
            "data": encode_replay(ReplayRecord(_origin(), _native())),
        },
    ]
    assert resolve_messages_replay(blocks) == blocks
