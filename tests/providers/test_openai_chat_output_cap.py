"""Tests for OpenAI-compatible output-token cap recovery (issue #955).

Covers the pure parse/clamp helpers and the provider behavior that clamps
``max_completion_tokens``/``max_tokens`` to the upstream maximum, retries once,
and learns the cap so later requests clamp proactively.
"""

from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat import ChatCompletionChunk

from free_claude_code.config.provider_catalog import GROQ_DEFAULT_BASE
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.groq import GroqProvider
from free_claude_code.providers.openai_chat.output_cap import (
    clamp_output_tokens,
    parse_output_token_cap,
)
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    SDKStreamDouble,
    completed_chat_stream,
    immediate_admission,
    make_provider_config,
)


class _BadRequest(Exception):
    """Stand-in for openai.BadRequestError (status_code + optional JSON body)."""

    def __init__(self, message: str, body: object | None = None):
        super().__init__(message)
        self.status_code = 400
        self.body = body


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def test_parse_cap_from_groq_message() -> None:
    error = _BadRequest(
        "`max_completion_tokens` must be less than or equal to `16384`, the maximum "
        "value for `max_completion_tokens` is less than the `context_window` for this "
        "model"
    )
    assert parse_output_token_cap(error) == 16384


@pytest.mark.parametrize(
    "message,expected",
    [
        ("max_tokens: maximum value is 8192", 8192),
        ("max_tokens must not exceed 16000", 16000),
        ("`max_completion_tokens` <= 4096 required", 4096),
        ("max_tokens at most 2048 allowed", 2048),
        ("maximum allowed value of 32768 for max_tokens", 32768),
    ],
)
def test_parse_cap_various_phrasings(message: str, expected: int) -> None:
    assert parse_output_token_cap(_BadRequest(message)) == expected


def test_parse_cap_reads_json_body() -> None:
    error = _BadRequest(
        "invalid request",
        body={"error": {"param": "max_completion_tokens", "message": "<= 12000"}},
    )
    assert parse_output_token_cap(error) == 12000


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Range of max_tokens should be [1, 32768]", 32768),
        ("range of max_completion_tokens should be [ 1 , `8192` ]", 8192),
    ],
)
def test_parse_cap_from_inclusive_range(message: str, expected: int) -> None:
    assert parse_output_token_cap(_BadRequest(message)) == expected


@pytest.mark.parametrize(
    "message",
    [
        "Range of temperature should be [0, 2] for max_tokens requests",
        "Range of max_tokens should be [0, 4096]",
        "Range of max_tokens should be [1, unlimited]",
        "Range of max_tokens is [1, 4096]",
    ],
)
def test_parse_cap_ignores_unrecognized_ranges(message: str) -> None:
    assert parse_output_token_cap(_BadRequest(message)) is None


def test_parse_cap_ignores_non_400() -> None:
    error = _BadRequest("max_tokens must be less than or equal to 40960")
    error.status_code = 500
    assert parse_output_token_cap(error) is None


def test_parse_cap_ignores_unrelated_400() -> None:
    assert parse_output_token_cap(_BadRequest("temperature must be <= 2")) is None


@pytest.mark.parametrize(
    "message",
    [
        "temperature must be <= 2; max_tokens is invalid",
        "max_completion_tokens is invalid; temperature at most 2",
        "maximum allowed value of 2 for temperature; max_tokens is invalid",
    ],
)
def test_parse_cap_does_not_bind_unrelated_comparator_to_output_field(
    message: str,
) -> None:
    assert parse_output_token_cap(_BadRequest(message)) is None


def test_parse_cap_uses_only_the_structured_output_parameter_message() -> None:
    error = _BadRequest(
        "max_tokens is invalid",
        body={
            "errors": [
                {"param": "temperature", "message": "must not exceed 2"},
                {"param": "top_p", "message": "<= 1"},
            ]
        },
    )

    assert parse_output_token_cap(error) is None


def test_parse_cap_respects_structured_non_output_parameter() -> None:
    body = {
        "param": "temperature",
        "message": "max_tokens must not exceed 2",
    }
    error = _BadRequest(
        f"Error code: 400 - {body}",
        body=body,
    )

    assert parse_output_token_cap(error) is None


def test_parse_cap_does_not_escape_structured_parameter_scope() -> None:
    error = _BadRequest(
        "invalid request",
        body={
            "param": "temperature",
            "details": {"message": "max_tokens must not exceed 2"},
        },
    )

    assert parse_output_token_cap(error) is None


def test_parse_cap_ignores_text_outside_structured_error_schema() -> None:
    error = _BadRequest(
        "invalid request",
        body={"request": {"message": "max_tokens must not exceed 2"}},
    )

    assert parse_output_token_cap(error) is None


def test_parse_cap_reads_unscoped_structured_message() -> None:
    error = _BadRequest(
        "invalid request",
        body={"message": "max_tokens must not exceed 8192"},
    )

    assert parse_output_token_cap(error) == 8192


def test_parse_cap_selects_matching_parameter_from_structured_error_list() -> None:
    error = _BadRequest(
        "invalid request",
        body={
            "errors": [
                {
                    "param": "temperature",
                    "message": "max_tokens must not exceed 2",
                },
                {"param": "max_tokens", "message": "<= 8192"},
            ]
        },
    )

    assert parse_output_token_cap(error) == 8192


def test_parse_cap_returns_none_without_number() -> None:
    assert (
        parse_output_token_cap(_BadRequest("max_tokens is larger than allowed")) is None
    )


def test_clamp_reduces_max_completion_tokens() -> None:
    assert clamp_output_tokens({"max_completion_tokens": 64000}, 40960) == {
        "max_completion_tokens": 40960
    }


def test_clamp_reduces_max_tokens() -> None:
    assert clamp_output_tokens({"max_tokens": 100000}, 8192) == {"max_tokens": 8192}


def test_clamp_noop_when_within_cap_returns_none() -> None:
    assert clamp_output_tokens({"max_completion_tokens": 1000}, 40960) is None


def test_clamp_does_not_mutate_input() -> None:
    body: JsonObject = {"max_tokens": 99999, "model": "m"}
    clamped = clamp_output_tokens(body, 8192)
    assert body["max_tokens"] == 99999
    assert clamped is not None
    assert clamped["max_tokens"] == 8192


def test_clamp_ignores_bool_values() -> None:
    assert clamp_output_tokens({"max_tokens": True}, 8192) is None


# --------------------------------------------------------------------------- #
# Provider integration (via Groq's profile, which uses max_completion_tokens)
# --------------------------------------------------------------------------- #


@pytest.fixture
def groq_provider() -> GroqProvider:
    return GroqProvider(
        make_provider_config(
            api_key="test_groq_key",
            base_url=GROQ_DEFAULT_BASE,
        ),
        admission=immediate_admission(),
    )


async def _send(provider: GroqProvider, max_tokens: int = 64000) -> None:
    _ = [
        frame
        async for event in provider.stream_messages(
            make_messages_request(
                "llama-3.3-70b-versatile",
                max_tokens=max_tokens,
                thinking={"enabled": False},
            ),
            provider_call("llama-3.3-70b-versatile"),
        )
        for frame in event.frames
    ]


def _sent_caps(create: AsyncMock) -> list[int]:
    return [call.kwargs["max_completion_tokens"] for call in create.await_args_list]


def _ok() -> SDKStreamDouble[ChatCompletionChunk]:
    return completed_chat_stream()


@pytest.mark.asyncio
async def test_cap_rejection_clamps_and_learns_for_the_next_request(
    groq_provider: GroqProvider,
) -> None:
    error = _BadRequest(
        "invalid request",
        body={
            "message": (
                "`max_completion_tokens` must be less than or equal to `16384`, "
                "the maximum value for `max_completion_tokens` is less than the "
                "`context_window` for this model"
            ),
            "type": "invalid_request_error",
            "param": "max_completion_tokens",
        },
    )
    create = AsyncMock(side_effect=[error, _ok(), _ok()])

    with patch.object(groq_provider._client.chat.completions, "create", create):
        await _send(groq_provider)
        await _send(groq_provider)

    assert _sent_caps(create) == [64000, 16384, 16384]


@pytest.mark.asyncio
async def test_learned_cap_clamps_a_later_request_without_a_rejection(
    groq_provider: GroqProvider,
) -> None:
    error = _BadRequest("max_completion_tokens must be less than or equal to 40960")
    create = AsyncMock(side_effect=[error, _ok(), _ok()])

    with patch.object(groq_provider._client.chat.completions, "create", create):
        await _send(groq_provider)
        await _send(groq_provider, max_tokens=50000)

    assert _sent_caps(create) == [64000, 40960, 40960]


@pytest.mark.asyncio
async def test_unrelated_400_is_not_clamped_and_propagates(
    groq_provider: GroqProvider,
) -> None:
    create = AsyncMock(
        side_effect=[_BadRequest("messages: invalid role 'wizard'"), _ok()]
    )

    with (
        patch.object(groq_provider._client.chat.completions, "create", create),
        pytest.raises(ExecutionFailure),
    ):
        await _send(groq_provider)
    with patch.object(groq_provider._client.chat.completions, "create", create):
        await _send(groq_provider)

    assert _sent_caps(create) == [64000, 64000]


@pytest.mark.asyncio
async def test_mixed_field_400_does_not_retry_or_poison_learned_cap(
    groq_provider: GroqProvider,
) -> None:
    error_body = {
        "param": "temperature",
        "message": "max_completion_tokens must not exceed 2",
    }
    create = AsyncMock(
        side_effect=[
            _BadRequest(f"Error code: 400 - {error_body}", body=error_body),
            _ok(),
        ]
    )

    with (
        patch.object(groq_provider._client.chat.completions, "create", create),
        pytest.raises(ExecutionFailure),
    ):
        await _send(groq_provider)
    with patch.object(groq_provider._client.chat.completions, "create", create):
        await _send(groq_provider)

    assert _sent_caps(create) == [64000, 64000]
