"""Native signatures retain their Part association across client protocols."""

from copy import deepcopy
from typing import Any, cast

import pytest

from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.history_replay import (
    GEMINI_SKIP_VALIDATOR,
    HistoryMode,
    HistoryReplayError,
    ReplayOrigin,
    ReplayRecord,
    decode_replay,
    encode_replay,
    prepare_history,
)
from free_claude_code.core.json_types import JsonObject
from tests.wire_payload import object_array

ORIGIN = ReplayOrigin(
    "gemini",
    "gemini",
    "https://generativelanguage.googleapis.com/v1beta",
    "key-hash",
    "models/model",
)


def test_native_signature_record_round_trip_keeps_every_part() -> None:
    native: dict[str, Any] = {
        "role": "model",
        "parts": [
            {"text": "editable thought", "thought": True},
            {"text": "signed answer", "thoughtSignature": "actual-google-signature"},
            {
                "functionCall": {"id": "call_1", "name": "read", "args": {}},
                "thoughtSignature": "call-signature",
            },
            {"thoughtSignature": "late-signature"},
        ],
    }
    record = ReplayRecord(ORIGIN, native)
    assert decode_replay(encode_replay(record)) == record


@pytest.mark.parametrize("mode", list(HistoryMode))
def test_native_signature_parts_survive_history_projection(mode: HistoryMode) -> None:
    body: JsonObject = {
        "model": "models/model",
        "contents": [
            {
                "role": "model",
                "parts": [
                    {"text": "old thought", "thought": True},
                    {"text": "protected", "thought": True, "thoughtSignature": "sig"},
                    {"text": "answer"},
                ],
            },
            {"role": "user", "parts": [{"text": "next"}]},
            {
                "role": "model",
                "parts": [
                    {"text": "current", "thought": True},
                    {"functionCall": {"id": "call_1", "name": "read", "args": {}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call_1",
                            "name": "read",
                            "response": {"output": "ok"},
                        }
                    }
                ],
            },
        ],
    }
    original = deepcopy(body)
    result = cast(dict[str, Any], prepare_history(body, ORIGIN, scope=mode))
    assert body == original
    assert {"text": "protected", "thought": True, "thoughtSignature": "sig"} in result[
        "contents"
    ][0]["parts"]
    assert (
        {"text": "old thought", "thought": True} in result["contents"][0]["parts"]
    ) == (mode is HistoryMode.ALL)
    assert ({"text": "current", "thought": True} in result["contents"][2]["parts"]) == (
        mode is not HistoryMode.NONE
    )


def test_restore_native_content_from_messages_echo_and_reject_edits() -> None:
    native: dict[str, Any] = {
        "role": "model",
        "parts": [
            {"text": "thinking", "thought": True},
            {"text": "answer", "thoughtSignature": "sig"},
        ],
    }
    carrier = encode_replay(ReplayRecord(ORIGIN, native))
    body = {
        "contents": [
            {
                "role": "model",
                "parts": [{"text": "answer"}, {"thoughtSignature": carrier}],
            }
        ]
    }
    result = cast(dict[str, Any], prepare_history(body, ORIGIN, scope=HistoryMode.NONE))
    assert result["contents"] == [
        {"role": "model", "parts": [{"text": "answer", "thoughtSignature": "sig"}]}
    ]
    body["contents"][0]["parts"][0]["text"] = "edited"
    with pytest.raises(HistoryReplayError, match="edited"):
        prepare_history(body, ORIGIN)


def test_native_record_does_not_cross_credentials() -> None:
    carrier = encode_replay(
        ReplayRecord(
            ORIGIN,
            {"role": "model", "parts": [{"text": "answer", "thoughtSignature": "sig"}]},
        )
    )
    other = ReplayOrigin(
        "gemini", "gemini", ORIGIN.endpoint, "different-key", ORIGIN.model
    )
    body = {
        "contents": [
            {
                "role": "model",
                "parts": [{"text": "answer"}, {"thoughtSignature": carrier}],
            }
        ]
    }
    assert prepare_history(body, other, scope=HistoryMode.NONE)["contents"] == [
        {"role": "model", "parts": [{"text": "answer"}]}
    ]
    assert prepare_history(body, ORIGIN)["contents"] == [decode_replay(carrier).native]


@pytest.mark.parametrize("protocol", ["messages", "responses", "chat"])
def test_foreign_gemini_record_never_reconstructs_hidden_content(
    protocol: WireProtocol,
) -> None:
    carrier = encode_replay(
        ReplayRecord(
            ORIGIN,
            {
                "role": "model",
                "parts": [{"text": "protected answer", "thoughtSignature": "sig"}],
            },
        )
    )
    if protocol == "messages":
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "redacted_thinking", "data": carrier}],
                }
            ]
        }
    elif protocol == "responses":
        body = {"input": [{"type": "reasoning", "encrypted_content": carrier}]}
    else:
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "public answer",
                    "reasoning_details": [
                        {"type": "reasoning.encrypted", "data": carrier}
                    ],
                }
            ]
        }
    destination = ReplayOrigin("different", protocol, "different", "different", "model")
    projected = prepare_history(body, destination, scope=HistoryMode.NONE)
    if protocol == "chat":
        assert projected == {
            "messages": [{"role": "assistant", "content": "public answer"}]
        }
    else:
        assert projected == {"input" if protocol == "responses" else "messages": []}


@pytest.mark.parametrize("added", [False, True])
def test_native_signed_call_accepts_only_declared_default_additions(
    added: bool,
) -> None:
    native: dict[str, Any] = {
        "role": "model",
        "parts": [
            {
                "functionCall": {
                    "id": "call",
                    "name": "edit",
                    "args": {"text": "original"},
                },
                "thoughtSignature": "sig",
            }
        ],
    }
    body = {
        "model": ORIGIN.model,
        "contents": [
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": "call",
                            "name": "edit",
                            "args": {"text": "original", "replace_all": added},
                        }
                    },
                    {
                        "thoughtSignature": encode_replay(
                            ReplayRecord(
                                ORIGIN,
                                native,
                                tool_defaults={"edit": {"replace_all": False}},
                            )
                        )
                    },
                ],
            }
        ],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "edit",
                        "parametersJsonSchema": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "replace_all": {"type": "boolean", "default": False},
                            },
                        },
                    }
                ]
            }
        ],
    }
    body.pop("tools")
    if added:
        with pytest.raises(HistoryReplayError, match="edited"):
            prepare_history(body, ORIGIN)
    else:
        assert (
            cast(dict[str, Any], prepare_history(body, ORIGIN))["contents"][0] == native
        )


@pytest.mark.parametrize("native", [False, True])
def test_only_missing_active_imported_calls_get_migration_marker(native: bool) -> None:
    rows: list[JsonObject] = []
    for call_id, signature in [
        ("old", None),
        ("one", None),
        ("two", "real"),
        ("three", None),
    ]:
        if call_id in {"old", "one"}:
            rows.append({"role": "user", "parts": [{"text": "question"}]})
        call: JsonObject = {"functionCall": {"id": call_id, "name": "echo", "args": {}}}
        if signature:
            call["thoughtSignature"] = signature
        rows.extend(
            [
                {"role": "model", "parts": [call]},
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": call_id,
                                "name": "echo",
                                "response": {"ok": True},
                            }
                        }
                    ],
                },
            ]
        )
    rows.append({"role": "user", "parts": [{"text": "Continue without repeating."}]})
    original = deepcopy(rows)
    wire = prepare_history(
        {"contents": rows},
        ORIGIN,
        native_wire=native,
        continuation=True,
        scope=HistoryMode.NONE,
    )
    marker = None if native else GEMINI_SKIP_VALIDATOR
    assert [
        object_array(row["parts"])[0].get("thoughtSignature")
        for row in object_array(wire["contents"])
        if row["role"] == "model"
    ] == [None, marker, "real", marker]
    assert rows == original
