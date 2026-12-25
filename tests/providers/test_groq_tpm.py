"""Groq request-local recovery from exact TPM-size rejections."""

from collections.abc import AsyncIterator
from copy import deepcopy
from unittest.mock import MagicMock

import openai
import pytest
from openai.types.chat import ChatCompletionChunk

from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.failure_reporting import finalize_provider_failure
from free_claude_code.providers.groq import GroqProvider
from free_claude_code.providers.groq.client import GroqChatBehavior
from free_claude_code.providers.groq.tpm import correct_tpm_completion_budget
from tests.provider_calls import provider_call
from tests.providers.groq_support import (
    GROQ_MODEL,
    ITPM_MESSAGE,
    ORIGINAL_MAX,
    groq_error_detail,
    groq_provider,
    groq_status_error,
)
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    SDKStreamDouble,
    scripted_chat,
    sdk_chat_chunk,
)

_LIMIT = 8_000
_REQUESTED = 26_206
_CORRECTED_MAX = 6_370


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("message", [ITPM_MESSAGE, "Token allowance exceeded"])
def test_token_limit_failure_is_actionable_without_parsing_prose(
    wrapped: bool, message: str
) -> None:
    error = groq_status_error(detail=groq_error_detail(message), wrapped=wrapped)
    failure = finalize_provider_failure(
        error,
        provider_name="GROQ",
        read_timeout_s=30,
        request_id="req_quota",
        provider_failure_override=GroqChatBehavior().failure_override,
    )
    assert failure.status_code == 400
    assert failure.kind == FailureKind.INVALID_REQUEST
    assert failure.retryable is False
    assert message in failure.message
    assert "req_quota" in failure.message
    assert "higher" in failure.message


@pytest.mark.parametrize(
    "error",
    [
        groq_status_error(status=429),
        groq_status_error(status=401),
        groq_status_error(detail=groq_error_detail(error_type="invalid_request_error")),
        groq_status_error(detail=groq_error_detail(code="request_too_large")),
        groq_status_error(detail={"message": "body too large"}),
        groq_status_error(detail={**groq_error_detail(), "message": 42}),
        groq_status_error(detail={**groq_error_detail(), "error": groq_error_detail()}),
        groq_status_error(detail="not JSON"),
    ],
)
def test_unrelated_or_ambiguous_errors_defer_to_shared_policy(error: Exception) -> None:
    assert GroqChatBehavior().failure_override(error) is None


def _body(max_completion_tokens: JsonValue = ORIGINAL_MAX) -> JsonObject:
    return {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "max_completion_tokens": max_completion_tokens,
    }


def _chunk(
    *, content: str | None = None, finish_reason: str | None = None
) -> ChatCompletionChunk:
    return sdk_chat_chunk(
        MagicMock(
            choices=[
                MagicMock(
                    delta=MagicMock(
                        content=content,
                        reasoning_content=None,
                        tool_calls=None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )
    )


async def _successful_stream() -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk(content="working")
    yield _chunk(finish_reason="stop")


async def _drain(
    provider: GroqProvider,
    *,
    max_tokens: int = ORIGINAL_MAX,
    reasoning: ReasoningPolicy = ReasoningPolicy.off(),
) -> None:
    _ = [
        frame
        async for event in provider.stream_messages(
            make_messages_request(GROQ_MODEL, max_tokens=max_tokens),
            provider_call(GROQ_MODEL, reasoning=reasoning),
        )
        for frame in event.frames
    ]


@pytest.mark.parametrize("wrapped", [False, True], ids=["sdk-detail", "wire-wrapper"])
def test_exact_tpm_rejection_corrects_only_completion_budget(wrapped: bool) -> None:
    body = _body()
    original = deepcopy(body)

    correction = correct_tpm_completion_budget(
        groq_status_error(wrapped=wrapped),
        body,
    )

    assert correction is not None
    assert correction.limit == _LIMIT
    assert correction.requested == _REQUESTED
    assert correction.previous_max_completion_tokens == ORIGINAL_MAX
    assert correction.corrected_max_completion_tokens == _CORRECTED_MAX
    assert correction.body == {**body, "max_completion_tokens": _CORRECTED_MAX}
    assert correction.body is not body
    assert body == original


@pytest.mark.parametrize(
    "quota", ["input tokens per minute (ITPM)", "output tokens per minute (OTPM)"]
)
def test_separate_token_quotas_do_not_use_combined_tpm_arithmetic(quota: str) -> None:
    error = groq_status_error(
        detail=groq_error_detail(f"{quota}: Limit 8000, Requested 26206")
    )
    assert correct_tpm_completion_budget(error, _body()) is None
    failure = GroqChatBehavior().failure_override(error)
    assert failure is not None
    assert failure.status_code == 400


@pytest.mark.parametrize(
    ("error", "body"),
    [
        (groq_status_error(status=429), _body()),
        (groq_status_error(detail=groq_error_detail(error_type="rate_limit")), _body()),
        (
            groq_status_error(detail=groq_error_detail(code="context_length_exceeded")),
            _body(),
        ),
        (groq_status_error(detail=groq_error_detail("Request too large")), _body()),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 8000, Requested 26206garbage"
                )
            ),
            _body(),
        ),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 8000, Requested 26206,000"
                )
            ),
            _body(),
        ),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 8000, Requested 26206, 000"
                )
            ),
            _body(),
        ),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 8000, Requested 26206; "
                    "tokens per minute (TPM): Limit 8000, Requested 26206"
                )
            ),
            _body(),
        ),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 8000, Requested 8000"
                )
            ),
            _body(),
        ),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 8000, Requested 9000"
                )
            ),
            _body(),
        ),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 8000, Requested 24576"
                )
            ),
            _body(),
        ),
        (
            groq_status_error(
                detail=groq_error_detail(
                    "tokens per minute (TPM): Limit 80000000000000000000, "
                    "Requested 90000000000000000000"
                )
            ),
            _body(),
        ),
        (groq_status_error(), _body(None)),
        (groq_status_error(), _body(True)),
        (groq_status_error(), _body(10_000)),
        (
            groq_status_error(),
            {**_body(), "extra_body": {"max_completion_tokens": ORIGINAL_MAX}},
        ),
        (
            groq_status_error(),
            {**_body(), "extra_body": {"max_tokens": ORIGINAL_MAX}},
        ),
    ],
    ids=[
        "wrong-status",
        "wrong-type",
        "wrong-code",
        "missing-clause",
        "malformed-requested-boundary",
        "grouped-requested-no-space",
        "grouped-requested-with-space",
        "ambiguous-clause",
        "no-overage",
        "requested-under-output-cap",
        "requested-equals-output-cap",
        "oversized-number",
        "non-integer-max",
        "boolean-max",
        "prompt-alone-too-large",
        "extra-max-completion-tokens",
        "extra-max-tokens",
    ],
)
def test_non_authoritative_tpm_rejection_is_not_corrected(
    error: Exception,
    body: JsonObject,
) -> None:
    assert correct_tpm_completion_budget(error, body) is None


@pytest.mark.asyncio
async def test_tpm_correction_emits_one_downstream_lifecycle() -> None:
    async with scripted_chat(groq_provider) as (provider, create):
        request = make_messages_request(GROQ_MODEL, max_tokens=ORIGINAL_MAX)
        create.side_effect = [
            groq_status_error(),
            SDKStreamDouble(_successful_stream()),
        ]

        raw = "".join(
            [
                frame
                async for event in provider.stream_messages(
                    request,
                    provider_call(request.model, reasoning=ReasoningPolicy.off()),
                )
                for frame in event.frames
            ]
        )

        events = parse_sse_text(raw)
        assert create.await_count == 2
        assert create.await_args_list[0].kwargs["max_completion_tokens"] == ORIGINAL_MAX
        assert (
            create.await_args_list[1].kwargs["max_completion_tokens"] == _CORRECTED_MAX
        )
        assert "working" in raw
        assert "event: error" not in raw
        assert sum(event.event == "message_start" for event in events) == 1
        assert sum(event.event == "message_stop" for event in events) == 1


@pytest.mark.asyncio
async def test_tpm_correction_is_one_shot_per_request() -> None:
    async with scripted_chat(groq_provider) as (provider, create):
        create.side_effect = [groq_status_error(), groq_status_error()]

        with pytest.raises(ExecutionFailure):
            await _drain(provider)

        assert create.await_count == 2


@pytest.mark.asyncio
async def test_tpm_correction_does_not_use_an_attempt() -> None:
    async with scripted_chat(groq_provider, max_attempts=1) as (provider, create):
        create.side_effect = [
            groq_status_error(),
            SDKStreamDouble(_successful_stream()),
        ]

        await _drain(provider)

        assert create.await_count == 2


def _reasoning_error() -> openai.APIStatusError:
    message = "`reasoning_effort` value `high` must be one of `none` or `default`"
    return groq_status_error(
        status=400,
        detail={"message": message, "type": "invalid_request_error"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("errors", [("tpm", "reasoning"), ("reasoning", "tpm")])
async def test_tpm_and_reasoning_corrections_compose(
    errors: tuple[str, str],
) -> None:
    async with scripted_chat(groq_provider) as (provider, create):
        failures = {
            "tpm": groq_status_error(),
            "reasoning": _reasoning_error(),
        }
        create.side_effect = [
            *(failures[name] for name in errors),
            SDKStreamDouble(_successful_stream()),
        ]

        await _drain(
            provider, reasoning=ReasoningPolicy.on(effort=ReasoningEffort.HIGH)
        )

        assert create.await_count == 3
        accepted = create.await_args_list[2].kwargs
        assert accepted["max_completion_tokens"] == _CORRECTED_MAX
        assert accepted["reasoning_effort"] == "default"


@pytest.mark.asyncio
async def test_distinct_requests_get_independent_tpm_corrections() -> None:
    async with scripted_chat(groq_provider) as (provider, create):
        second_error = groq_status_error(
            detail=groq_error_detail(
                "tokens per minute (TPM): Limit 8000, Requested 22000"
            )
        )
        create.side_effect = [
            groq_status_error(),
            SDKStreamDouble(_successful_stream()),
            second_error,
            SDKStreamDouble(_successful_stream()),
        ]

        await _drain(provider)
        await _drain(provider, max_tokens=20_000)

        assert create.await_count == 4
        assert (
            create.await_args_list[1].kwargs["max_completion_tokens"] == _CORRECTED_MAX
        )
        assert create.await_args_list[3].kwargs["max_completion_tokens"] == 6_000
