"""A thought signature preserves source state without swallowing caller text."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from free_claude_code.application.response_collection import WireProtocol
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.gemini.replay import (
    CallReplay,
    ReplayBundle,
    decode_bundle,
    encode_bundle,
)
from free_claude_code.core.gemini.response import (
    GeminiOutput,
    GeminiResponseAccumulator,
)
from free_claude_code.core.history_replay import (
    HistoryMode,
    HistoryReplayError,
    ReplayOrigin,
    ReplayRecord,
    decode_replay,
    encode_replay,
    prepare_history,
    readable_reasoning,
)
from free_claude_code.core.json_types import JsonObject
from tests.core.test_gemini_requests import build, request
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_payload,
    string_payload,
)

ORIGIN = ReplayOrigin("provider", "chat", "https://source.invalid", "account", "model")


def generated():
    # Persisted v1 fixture, written before unsigned replay emission was removed.
    return [
        {"text": "native thought", "thought": True},
        {"text": "answer"},
        {
            "thoughtSignature": encode_bundle(
                ReplayBundle(
                    "response",
                    (ReplayRecord(ORIGIN, {"reasoning_content": "native thought"}),),
                    thought_echo_sha256=sha256(b"native thought").hexdigest(),
                )
            )
        },
    ]


@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize(
    "echo",
    [
        "coalesced",
        "fragmented",
        "relocated",
        "duplicate_bundle",
        "changed",
        "missing_digest",
        "multiple_bundles",
    ],
)
def test_only_exact_single_bundle_echo_is_suppressed(
    protocol: WireProtocol, echo: str
) -> None:
    parts = generated()
    signature = parts[-1]["thoughtSignature"]
    assert isinstance(signature, str)
    bundle = decode_bundle(signature)
    assert bundle is not None
    assert bundle.thought_echo_sha256
    if echo == "fragmented":
        parts[:1] = [
            {"text": "nat", "thought": True},
            {"text": "ive thought", "thought": True},
        ]
    elif echo == "relocated":
        parts[0]["thoughtSignature"] = signature
        parts.pop()
    elif echo == "duplicate_bundle":
        parts[0]["thoughtSignature"] = signature
    elif echo == "changed":
        parts[0]["text"] = "different thought"
    elif echo == "missing_digest":
        parts[-1]["thoughtSignature"] = encode_bundle(
            replace(bundle, thought_echo_sha256=None)
        )
    elif echo == "multiple_bundles":
        parts.append(
            {
                "thoughtSignature": encode_bundle(
                    ReplayBundle(
                        "second",
                        (
                            ReplayRecord(
                                ORIGIN, {"reasoning_content": "independent thought"}
                            ),
                        ),
                    )
                )
            }
        )
    source = request(
        contents=[{"role": "model", "parts": parts}, {"parts": [{"text": "next"}]}]
    )
    original = source.model_dump(mode="json")
    prepared = build(source, protocol).body
    final = prepare_history(
        prepared, replace(ORIGIN, protocol=protocol), scope=HistoryMode.ALL
    )
    wire = json.dumps(final)
    assert wire.count("answer") == 1
    assert wire.count("native thought") == (
        2 if echo in {"missing_digest", "multiple_bundles"} else 1
    )
    if echo == "changed":
        assert wire.count("different thought") == 1
    if echo == "multiple_bundles":
        assert wire.count("independent thought") == 1
    assert source.model_dump(mode="json") == original


@pytest.mark.parametrize(
    "native",
    [
        {"reasoning": "text"},
        {"reasoning_content": "text"},
        {"reasoning": "a", "reasoning_content": "b", "reasoning_details": []},
    ],
)
def test_plain_native_chat_replay_round_trips(native: JsonObject) -> None:
    record = ReplayRecord(ORIGIN, native)
    assert decode_replay(encode_replay(record)) == record


@pytest.mark.parametrize(
    "native",
    [
        {},
        {"reasoning": []},
        {"reasoning_content": 7},
        {"reasoning_details": [], "reasoning": None},
        {"reasoning_details": "bad", "reasoning_content": "good"},
    ],
)
def test_native_chat_replay_rejects_invalid_recognized_fields(
    native: JsonObject,
) -> None:
    with pytest.raises(HistoryReplayError):
        encode_replay(ReplayRecord(ORIGIN, native))


@pytest.mark.parametrize("digest", [None, "bad", 17, "g" * 64])
def test_bundle_rejects_invalid_echo_digest(digest: int | str | None) -> None:
    import base64

    from free_claude_code.core.gemini import GeminiConversionError

    value = base64.b64decode(encode_bundle(ReplayBundle("response")))
    prefix, payload = value.split(b":v1:", 1)
    data = decode_object(payload)
    data["thought_echo_sha256"] = digest
    invalid = base64.b64encode(prefix + b":v1:" + json.dumps(data).encode()).decode()
    with pytest.raises(GeminiConversionError):
        decode_bundle(invalid)


def test_native_aggregate_alias_does_not_duplicate_structured_full_text() -> None:
    native = {
        "reasoning_content": "firstsecond",
        "reasoning_details": [
            {"type": "reasoning.text", "text": "first"},
            {"type": "reasoning.text", "text": "second"},
            {"type": "reasoning.summary", "summary": "brief"},
        ],
    }
    assert readable_reasoning(native) == [
        ("first", False),
        ("second", False),
        ("brief", True),
    ]


@pytest.mark.parametrize("native", [False, True])
def test_echo_digest_requires_replay_coverage_of_all_thought_text(native: bool) -> None:
    output = GeminiOutput("response", "model", include_thoughts=True)
    output.capture_call(
        CallReplay(ORIGIN, "call", {"google": {"thought_signature": "opaque"}})
    )
    frames = []
    if native:
        output.capture(ReplayRecord(ORIGIN, {"reasoning_content": "native"}))
        frames.extend(output.part({"text": "native", "thought": True}))
    frames.extend(output.part({"text": "parsed thought", "thought": True}))
    frames.extend(
        output.part({"functionCall": {"id": "call", "name": "read", "args": {}}})
    )
    frames.extend(output.finish("STOP"))
    aggregate = GeminiResponseAccumulator()
    for event in parse_sse_text("".join(frames)):
        aggregate.feed(event.data)
    content = object_payload(array_payload(aggregate.result()["candidates"])[0])[
        "content"
    ]
    bundle = decode_bundle(
        string_payload(
            object_payload(array_payload(object_payload(content)["parts"])[-1])[
                "thoughtSignature"
            ]
        )
    )
    assert bundle is not None and bundle.thought_echo_sha256 is None
    value = request(
        contents=[
            content,
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call",
                            "name": "read",
                            "response": {"ok": True},
                        }
                    }
                ],
            },
        ]
    )
    assert "parsed thought" in json.dumps(build(value, "chat").body)


@pytest.mark.parametrize("protocol", ["chat", "messages", "responses"])
@pytest.mark.parametrize("placement", ["text", "standalone", "call"])
def test_foreign_native_gemini_signature_preserves_public_siblings(
    protocol: str, placement: str
) -> None:

    part: JsonObject = {"thoughtSignature": "AP8="}
    if placement == "text":
        part["text"] = "signed text"
    elif placement == "call":
        call: JsonObject = {"id": "call", "name": "read", "args": {}}
        part["functionCall"] = call
    contents: list[JsonObject] = [{"role": "model", "parts": [part]}]
    if placement == "call":
        contents.append(
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call",
                            "name": "read",
                            "response": {"ok": True},
                        }
                    }
                ],
            }
        )
    contents.append({"role": "user", "parts": [{"text": "continue"}]})
    sent = json.dumps(build(request(contents=contents), protocol).body)
    assert "continue" in sent and "AP8=" not in sent
    if placement == "text":
        assert sent.count("signed text") == 1
    elif placement == "call":
        assert "read" in sent and "ok" in sent
