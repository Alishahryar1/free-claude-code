"""Provider corrections target explicit history failures, never arbitrary 400s."""

from copy import deepcopy

import httpx2
import pytest
from openai import BadRequestError

from free_claude_code.core.history_replay import (
    HistoryPath,
    HistoryProtocol,
    ReplayOrigin,
    ReplayRecord,
    encode_replay,
    prepare_history,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.endpoint_types import HttpEndpoint
from free_claude_code.providers.history_replay import history_retry_body, replay_origin
from tests.wire_payload import array_payload, object_payload, string_payload


def _error(
    message: str,
    *,
    code: str | None = "invalid_request_error",
    param: str | None = None,
    status: int = 400,
) -> BadRequestError:
    return BadRequestError(
        message,
        response=httpx2.Response(
            status, request=httpx2.Request("POST", "https://example.invalid")
        ),
        body={"error": {"message": message, "code": code, "param": param}},
    )


def test_legacy_invalid_id_then_ciphertext_rejection_keeps_original() -> None:
    body = {
        "model": "synthetic",
        "input": [
            {"role": "user", "content": "hello"},
            {
                "type": "reasoning",
                "id": "rs_a:rs_b",
                "encrypted_content": "opaque-a",
                "summary": [{"type": "summary_text", "text": "look up 17"}],
            },
            {"role": "assistant", "content": "17"},
            {"role": "user", "content": "continue"},
        ],
    }
    original = deepcopy(body)
    fixed = history_retry_body(
        _error(
            "Invalid 'input[1].id': 'rs_a:rs_b'. Expected an ID that contains letters, numbers, underscores, or dashes",
            code="invalid_value",
            param="input[1].id",
        ),
        body,
        "responses",
    )
    assert fixed is not None
    assert ":" not in string_payload(
        object_payload(array_payload(fixed["input"])[1])["id"]
    )
    assert (
        object_payload(array_payload(fixed["input"])[1])["encrypted_content"]
        == "opaque-a"
    )
    cleaned = history_retry_body(
        _error(
            "The encrypted content could not be verified.",
            code="invalid_encrypted_content",
        ),
        fixed,
        "responses",
    )
    assert cleaned is not None
    assert array_payload(cleaned["input"])[1] == {
        "role": "assistant",
        "content": "look up 17",
    }
    assert array_payload(cleaned["input"])[2:] == original["input"][2:]
    assert body == original


@pytest.mark.parametrize("code", [None, "invalid_request_error"])
def test_named_ciphertext_rejection_without_specific_error_code(
    code: str | None,
) -> None:
    body = {
        "input": [
            {"type": "reasoning", "id": "rs_other", "encrypted_content": "keep"},
            {
                "type": "reasoning",
                "id": "rs_rejected",
                "encrypted_content": "rejected",
                "summary": [{"type": "summary_text", "text": "Saved context"}],
            },
            {"role": "assistant", "content": "Answer"},
        ]
    }
    original = deepcopy(body)
    corrected = history_retry_body(
        _error(
            "The encrypted content for item rs_rejected could not be verified. "
            "Reason: Encrypted content could not be decrypted or parsed.",
            code=code,
        ),
        body,
        "responses",
    )
    assert corrected is not None
    items = array_payload(corrected["input"])
    assert items[0] == original["input"][0]
    assert items[1] == {"role": "assistant", "content": "Saved context"}
    assert items[2] == original["input"][2]
    assert body == original


@pytest.mark.parametrize("protocol", ["responses", "messages"])
def test_rejected_replay_keeps_text_held_only_by_its_wrapper(
    protocol: HistoryProtocol,
) -> None:
    origin = replay_origin("openai", protocol, "synthetic")
    native: JsonObject
    wrapper: JsonObject
    expected: JsonObject
    source: JsonObject
    if protocol == "responses":
        native = {
            "type": "reasoning",
            "id": "rs_rejected",
            "encrypted_content": "rejected",
            "summary": [],
        }
        wrapper = {
            "type": "reasoning",
            "id": "rs_wrapper",
            "content": [{"type": "reasoning_text", "text": "Saved context"}],
            "summary": [],
            "encrypted_content": encode_replay(ReplayRecord(origin, native)),
        }
        expected = {"role": "assistant", "content": "Saved context"}
        source = {"model": "synthetic", "input": [wrapper]}
    else:
        native = {"type": "thinking", "thinking": "", "signature": "rejected"}
        wrapper = {
            "type": "thinking",
            "thinking": "Saved context",
            "signature": encode_replay(ReplayRecord(origin, native)),
        }
        expected = {"type": "text", "text": "Saved context"}
        source = {
            "model": "synthetic",
            "messages": [{"role": "assistant", "content": [wrapper]}],
        }
    original = deepcopy(source)
    paths: dict[HistoryPath, HistoryPath] = {}
    wire = prepare_history(source, origin, source_paths=paths)
    message = (
        "The encrypted content for item rs_rejected could not be verified."
        if protocol == "responses"
        else "messages.0.content.0: Invalid signature in thinking block"
    )
    corrected = history_retry_body(
        _error(message), wire, protocol, source=source, source_paths=paths
    )
    assert corrected is not None
    items = (
        array_payload(corrected["input"])
        if protocol == "responses"
        else array_payload(
            object_payload(array_payload(corrected["messages"])[0])["content"]
        )
    )
    assert items == [expected]
    assert source == original


@pytest.mark.parametrize("native_text", ["", "Saved context"])
def test_repaired_context_never_precedes_following_thinking(
    native_text: str,
) -> None:
    origin = replay_origin("anthropic", "messages", "synthetic")
    native: JsonObject = {
        "type": "thinking",
        "thinking": native_text,
        "signature": "rejected",
    }
    wrapper: JsonObject = {
        "type": "thinking",
        "thinking": "Saved context",
        "signature": encode_replay(ReplayRecord(origin, native)),
    }
    kept: JsonObject = {"type": "thinking", "thinking": "Next", "signature": "valid"}
    call: JsonObject = {"type": "tool_use", "id": "t1", "name": "Read", "input": {}}
    source: JsonObject = {
        "model": "synthetic",
        "messages": [{"role": "assistant", "content": [wrapper, kept, call]}],
    }
    paths: dict[HistoryPath, HistoryPath] = {}
    wire = prepare_history(source, origin, source_paths=paths)
    corrected = history_retry_body(
        _error("messages.0.content.0: Invalid signature in thinking block"),
        wire,
        "messages",
        source=source,
        source_paths=paths,
    )
    assert corrected is not None
    message = object_payload(array_payload(corrected["messages"])[0])
    assert array_payload(message["content"]) == [
        kept,
        {"type": "text", "text": "Saved context"},
        call,
    ]


@pytest.mark.parametrize(
    "following,expected",
    [
        (["foreign"], ["A", "B"]),
        (["dropped", "native"], ["native", "A"]),
    ],
)
def test_repaired_context_moves_only_past_blocks_not_sent_as_text(
    following: list[str],
    expected: list[str],
) -> None:
    here = replay_origin("anthropic", "messages", "synthetic")
    there = replay_origin("other", "messages", "synthetic")

    def wrapper(origin: ReplayOrigin, text: str, signature: str) -> JsonObject:
        native: JsonObject = {
            "type": "thinking",
            "thinking": "",
            "signature": signature,
        }
        return {
            "type": "thinking",
            "thinking": text,
            "signature": encode_replay(ReplayRecord(origin, native)),
        }

    blocks: dict[str, JsonObject] = {
        "foreign": wrapper(there, "B", "foreign"),
        "dropped": wrapper(there, "", "unreadable"),
        "native": {"type": "thinking", "thinking": "native", "signature": "valid"},
    }
    source: JsonObject = {
        "model": "synthetic",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    wrapper(here, "A", "rejected"),
                    *(blocks[name] for name in following),
                ],
            }
        ],
    }
    paths: dict[HistoryPath, HistoryPath] = {}
    wire = prepare_history(source, here, source_paths=paths)
    corrected = history_retry_body(
        _error("messages.0.content.0: Invalid signature in thinking block"),
        wire,
        "messages",
        source=source,
        source_paths=paths,
    )
    assert corrected is not None
    sent = object_payload(
        array_payload(prepare_history(corrected, here)["messages"])[0]
    )
    assert [
        block.get("text", block.get("thinking"))
        for block in map(object_payload, array_payload(sent["content"]))
    ] == expected


@pytest.mark.parametrize(
    "message,code",
    [
        ("Invalid request", "invalid_request_error"),
        ("Tool schema has invalid parameters", "invalid_request_error"),
        ("Too many tokens", "context_length_exceeded"),
    ],
)
def test_unrelated_validation_does_not_drop_history(message: str, code: str) -> None:
    body = {
        "input": [{"type": "reasoning", "id": "rs_a", "encrypted_content": "opaque"}]
    }
    assert history_retry_body(_error(message, code=code), body, "responses") is None


def test_unidentified_cipher_failure_with_multiple_records_is_not_guessed() -> None:
    body = {
        "input": [
            {"type": "reasoning", "id": f"rs_{i}", "encrypted_content": f"opaque{i}"}
            for i in range(2)
        ]
    }
    assert (
        history_retry_body(
            _error(
                "Cannot decrypt encrypted content", code="invalid_encrypted_content"
            ),
            body,
            "responses",
        )
        is None
    )


@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_encrypted_rejection_matches_exact_named_item(quote: str) -> None:
    body = {
        "input": [
            {
                "type": "reasoning",
                "id": name,
                "encrypted_content": name,
                "summary": [{"type": "summary_text", "text": name}],
            }
            for name in ("rs_a", "rs_ab")
        ]
    }
    original = deepcopy(body)
    result = history_retry_body(
        _error(
            f"The encrypted content for item {quote}rs_ab{quote} could not be verified. Reason: Encrypted content item_id did not match the target item id.",
            code="invalid_encrypted_content",
        ),
        body,
        "responses",
    )
    assert result == {
        "input": [body["input"][0], {"role": "assistant", "content": "rs_ab"}]
    }
    assert body == original


@pytest.mark.parametrize(
    "ids,message",
    [
        (["rs_a"], "The encrypted content for item rs_unknown could not be verified."),
        (
            ["rs_a", "rs_a"],
            "The encrypted content for item rs_a could not be verified.",
        ),
        (
            ["rs_a", "rs_b"],
            "The encrypted content for item rs_a and item rs_b could not be verified.",
        ),
    ],
)
def test_named_rejection_never_guesses(ids: list[str], message: str) -> None:
    body = {
        "input": [
            {"type": "reasoning", "id": id_, "encrypted_content": "opaque"}
            for id_ in ids
        ]
    }
    assert (
        history_retry_body(
            _error(message, code="invalid_encrypted_content"), body, "responses"
        )
        is None
    )


def test_missing_reference_targets_its_item_only() -> None:
    body = {
        "input": [
            {"type": "reasoning", "id": f"rs_{i}", "encrypted_content": f"opaque{i}"}
            for i in range(2)
        ]
    }
    result = history_retry_body(
        _error("Referenced reasoning item 'rs_1' was not found or has expired."),
        body,
        "responses",
    )
    assert result is not None
    assert result["input"] == [body["input"][0]]


@pytest.mark.parametrize("quote", ["'", '"'])
@pytest.mark.parametrize("item_id", ["rs_a:rs_b", "rs_a.part", "rs_a/part"])
def test_quoted_legacy_id_recovers_without_matching_its_prefix(
    quote: str, item_id: str
) -> None:
    body = {
        "input": [
            {"type": "reasoning", "id": "rs_a", "encrypted_content": "keep"},
            {
                "type": "reasoning",
                "id": item_id,
                "encrypted_content": "reject",
                "summary": [{"type": "summary_text", "text": "Keep context"}],
            },
        ]
    }
    original = deepcopy(body)
    result = history_retry_body(
        _error(
            f"Referenced reasoning item {quote}{item_id}{quote} was not found or has expired."
        ),
        body,
        "responses",
    )
    assert result == {
        "input": [body["input"][0], {"role": "assistant", "content": "Keep context"}]
    }
    assert body == original


@pytest.mark.parametrize(
    "ids,message",
    [
        (
            ["rs_a"],
            "The encrypted content for item 'rs_a:unknown' could not be verified.",
        ),
        (
            ["rs_a:rs_b", "rs_a:rs_b"],
            'The encrypted content for item "rs_a:rs_b" could not be verified.',
        ),
        (
            ["rs_a:rs_b", "rs_other"],
            "The encrypted content for item 'rs_a:rs_b' and item rs_other could not be verified.",
        ),
    ],
)
def test_quoted_legacy_id_recovery_remains_unambiguous(
    ids: list[str], message: str
) -> None:
    body = {
        "input": [
            {"type": "reasoning", "id": item_id, "encrypted_content": "opaque"}
            for item_id in ids
        ]
    }
    assert (
        history_retry_body(
            _error(message, code="invalid_encrypted_content"), body, "responses"
        )
        is None
    )


def test_messages_signature_path_retains_readable_text_and_other_blocks() -> None:
    body = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "read the file",
                        "signature": "old-signature",
                    },
                    {"type": "text", "text": "answer"},
                ],
            }
        ]
    }
    result = history_retry_body(
        _error(
            "messages.0.content.0: Invalid signature in thinking block. The block is bound to a different conversation."
        ),
        body,
        "messages",
    )
    assert result is not None
    assert object_payload(array_payload(result["messages"])[0])["content"] == [
        {"type": "text", "text": "read the file"},
        body["messages"][0]["content"][1],
    ]


def test_origin_does_not_expose_credentials_and_survives_account_token_refresh() -> (
    None
):
    first = replay_origin(
        "provider",
        "responses",
        "actual",
        endpoint=HttpEndpoint(
            "https://example.org/v1",
            {"Authorization": "Bearer secret1"},
            account_id="account1",
        ),
    )
    refreshed = replay_origin(
        "provider",
        "responses",
        "different-model",
        endpoint=HttpEndpoint(
            "https://example.org/v1",
            {"Authorization": "Bearer secret2"},
            account_id="account1",
        ),
    )
    other = replay_origin(
        "provider",
        "responses",
        "actual",
        endpoint=HttpEndpoint(
            "https://example.org/v1",
            {"Authorization": "Bearer secret3"},
            account_id="account2",
        ),
    )
    assert first.accepts(refreshed)
    assert not first.accepts(other)
    assert "secret" not in repr(first) and "account1" not in repr(first)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_non_validation_failures_cannot_discard_history(status: int) -> None:
    body = {"input": [{"type": "reasoning", "encrypted_content": "opaque"}]}
    assert (
        history_retry_body(
            _error(
                "Could not verify encrypted content",
                code="invalid_encrypted_content",
                status=status,
            ),
            body,
            "responses",
        )
        is None
    )
