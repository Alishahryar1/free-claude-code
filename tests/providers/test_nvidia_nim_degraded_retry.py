"""NVIDIA Cloud Function deployment failures use provider-owned retry semantics."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx2
import openai
import pytest
import pytest_asyncio
from openai.types.chat import ChatCompletionChunk

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderOperationKind,
)
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.canonical_failures import overloaded_provider_failure
from free_claude_code.providers.failure_classification import classify
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.providers.open_router import OpenRouterProvider
from tests.provider_calls import provider_call
from tests.providers.http_support import mock_provider_http
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    SDKStreamDouble,
    immediate_admission,
    make_provider_config,
    scripted_chat,
    sdk_chat_chunk,
)

_FUNCTION_ID = "87ea0ddc-cff1-4bca-bf8b-3bd98a35ddd0"
_DEGRADED_DETAIL = f"Function id '{_FUNCTION_ID}': DEGRADED function cannot be invoked"


def _config(base_url: str) -> ProviderConfig:
    return make_provider_config(
        api_key="test_key",
        base_url=base_url,
        http_read_timeout=30.0,
        http_write_timeout=15.0,
        http_connect_timeout=5.0,
    )


def _bad_request(
    detail: str = _DEGRADED_DETAIL,
    *,
    body_extra: dict[str, str] | None = None,
) -> openai.BadRequestError:
    request = httpx2.Request(
        "POST", "https://integrate.api.nvidia.com/v1/chat/completions"
    )
    response = httpx2.Response(400, request=request)
    body: dict[str, object] = {
        "status": 400,
        "title": "Bad Request",
        "detail": detail,
    }
    if body_extra is not None:
        body.update(body_extra)
    return openai.BadRequestError("Bad Request", response=response, body=body)


def _bad_request_payload(body_extra: dict[str, str] | None = None) -> JsonObject:
    body: JsonObject = {
        "status": 400,
        "title": "Bad Request",
        "detail": _DEGRADED_DETAIL,
    }
    if body_extra is not None:
        body.update(body_extra)
    return body


def _context_window_error(
    *,
    message: str = (
        "max_tokens must be at least 1, got -853. (parameter=max_tokens, value=-853)"
    ),
    param: str = "max_tokens",
    nested: bool = False,
    status_code: int = 400,
) -> openai.BadRequestError | openai.InternalServerError:
    request = httpx2.Request(
        "POST", "https://integrate.api.nvidia.com/v1/chat/completions"
    )
    response = httpx2.Response(status_code, request=request)
    error_body: dict[str, object] = {
        "message": message,
        "type": "BadRequestError",
        "param": param,
        "code": status_code,
    }
    body = {"error": error_body} if nested else error_body
    if status_code == 500:
        return openai.InternalServerError(
            "Internal Server Error", response=response, body=body
        )
    return openai.BadRequestError("Bad Request", response=response, body=body)


def _successful_stream(text: str = "Recovered") -> SDKStreamDouble[ChatCompletionChunk]:
    chunk = MagicMock()
    chunk.choices = [
        MagicMock(
            delta=MagicMock(content=text, reasoning_content=""),
            finish_reason="stop",
        )
    ]
    chunk.usage = None

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(chunk)

    return SDKStreamDouble(stream())


def _admission(
    *, max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT
) -> ProviderAdmissionController:
    return ProviderAdmissionController(
        provider_name="nvidia_nim",
        rate_limit=1_000_000,
        rate_window=1.0,
        max_concurrency=1_000,
        max_attempts=max_attempts,
        base_delay=0.0,
        max_delay=0.0,
        jitter=0.0,
    )


def _nim(admission: ProviderAdmissionController) -> NvidiaNimProvider:
    return NvidiaNimProvider(
        _config("https://integrate.api.nvidia.com/v1"),
        admission=admission,
    )


@pytest_asyncio.fixture
async def degraded_chat() -> AsyncIterator[tuple[NvidiaNimProvider, AsyncMock]]:
    config = _config("https://integrate.api.nvidia.com/v1")
    async with scripted_chat(
        NvidiaNimProvider,
        config,
        admission=immediate_admission(provider_name="nvidia_nim"),
    ) as chat:
        yield chat


@pytest.mark.asyncio
async def test_degraded_function_does_not_retry_same_model(
    degraded_chat: tuple[NvidiaNimProvider, AsyncMock],
) -> None:
    provider, create = degraded_chat

    create.side_effect = _bad_request()
    with pytest.raises(ExecutionFailure):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(),
                provider_call("test-model", request_id="req_recovered"),
            )
            for frame in event.frames
        ]

    assert create.await_count == 1


@pytest.mark.asyncio
async def test_degraded_function_failure_is_detailed_redacted_overload(
    degraded_chat: tuple[NvidiaNimProvider, AsyncMock],
) -> None:
    provider, create = degraded_chat
    error = _bad_request(
        body_extra={
            "authorization": "Bearer NIM_AUTH_SECRET",
            "api_key": "NIM_API_SECRET",
        }
    )

    create.side_effect = error
    with (
        patch("free_claude_code.providers.attempt_loop.loop.trace_event") as trace,
        pytest.raises(ExecutionFailure) as exc_info,
    ):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(),
                provider_call("test-model", request_id="req_degraded"),
            )
            for frame in event.frames
        ]

    assert create.await_count == 1

    failure = exc_info.value
    assert failure.kind is FailureKind.OVERLOADED
    assert failure.status_code == 529
    assert failure.retryable is True
    assert "Upstream provider NIM returned HTTP 400." in failure.message
    assert (
        "Mapped message: NVIDIA cannot run this model right now. "
        "Choose another model if this continues." in failure.message
    )
    assert _DEGRADED_DETAIL in failure.message
    assert "Request ID: req_degraded" in failure.message
    assert "NIM_AUTH_SECRET" not in failure.message
    assert "NIM_API_SECRET" not in failure.message

    error_traces = [
        call.kwargs
        for call in trace.call_args_list
        if call.kwargs.get("event") == "provider.response.error"
    ]
    assert error_traces[-1]["exc_type"] == "BadRequestError"
    assert error_traces[-1]["failure_kind"] == "overloaded"
    assert error_traces[-1]["status_code"] == 529
    assert error_traces[-1]["provider_retryable"] is True
    assert "error_message" not in error_traces[-1]


@pytest.mark.parametrize(
    "detail,message",
    [
        (
            f"Function '{_FUNCTION_ID}': Not found for account 'test-account'",
            "NVIDIA does not offer this model to your account. Choose another model.",
        ),
        ("Page not found", "Provider API request failed."),
    ],
)
@pytest.mark.asyncio
async def test_model_missing_from_account_asks_for_another_model(
    degraded_chat: tuple[NvidiaNimProvider, AsyncMock], detail: str, message: str
) -> None:
    provider, create = degraded_chat
    request = httpx2.Request(
        "POST", "https://integrate.api.nvidia.com/v1/chat/completions"
    )
    create.side_effect = openai.NotFoundError(
        "Not Found",
        response=httpx2.Response(404, request=request),
        body={"status": 404, "title": "Not Found", "detail": detail},
    )
    with pytest.raises(ExecutionFailure) as exc_info:
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(),
                provider_call("test-model", request_id="req_missing"),
            )
            for frame in event.frames
        ]

    assert create.await_count == 1
    failure = exc_info.value
    assert failure.kind is FailureKind.UPSTREAM
    assert failure.status_code == 404
    assert failure.retryable is False
    assert f"Mapped message: {message}" in failure.message


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.asyncio
async def test_negative_derived_max_tokens_is_context_window_failure(
    degraded_chat: tuple[NvidiaNimProvider, AsyncMock],
    nested: bool,
) -> None:
    provider, create = degraded_chat

    create.side_effect = _context_window_error(nested=nested)
    with pytest.raises(ExecutionFailure) as exc_info:
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(),
                provider_call("test-model", request_id="req_context"),
            )
            for frame in event.frames
        ]

    assert create.await_count == 1
    failure = exc_info.value
    assert failure.kind is FailureKind.CONTEXT_WINDOW_EXCEEDED
    assert failure.status_code == 400
    assert failure.retryable is False
    assert "Mapped message: Provider input exceeds the model context window." in (
        failure.message
    )
    assert "max_tokens must be at least 1, got -853" in failure.message
    assert "Request ID: req_context" in failure.message
    assert "prompt is too long" not in failure.message


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.asyncio
async def test_negative_derived_max_tokens_is_context_window_failure_on_500(
    degraded_chat: tuple[NvidiaNimProvider, AsyncMock],
    nested: bool,
) -> None:
    provider, create = degraded_chat

    create.side_effect = _context_window_error(nested=nested, status_code=500)
    with pytest.raises(ExecutionFailure) as exc_info:
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(),
                provider_call("test-model", request_id="req_context_500"),
            )
            for frame in event.frames
        ]

    assert create.await_count == 1
    failure = exc_info.value
    assert failure.kind is FailureKind.CONTEXT_WINDOW_EXCEEDED
    assert failure.status_code == 400
    assert failure.retryable is False
    assert "Mapped message: Provider input exceeds the model context window." in (
        failure.message
    )
    assert "max_tokens must be at least 1, got -853" in failure.message
    assert "Request ID: req_context_500" in failure.message
    assert "prompt is too long" not in failure.message


@pytest.mark.parametrize(
    ("message", "param"),
    [
        ("max_tokens must be at least 1, got 0", "max_tokens"),
        ("max_tokens must be at least 1, got -853", "temperature"),
        ("max_tokens must be less than or equal to 8192", "max_tokens"),
    ],
)
@pytest.mark.asyncio
async def test_other_nim_max_token_errors_remain_invalid_requests(
    degraded_chat: tuple[NvidiaNimProvider, AsyncMock],
    message: str,
    param: str,
) -> None:
    provider, create = degraded_chat

    create.side_effect = _context_window_error(message=message, param=param)
    with pytest.raises(ExecutionFailure) as exc_info:
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(), provider_call("test-model")
            )
            for frame in event.frames
        ]

    assert create.await_count == 1
    assert exc_info.value.kind is FailureKind.INVALID_REQUEST
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "detail",
    [
        "Unsupported field: top_k",
        "Validation failed: DEGRADED function cannot be invoked",
        f"Function id '{_FUNCTION_ID}': DEGRADING function cannot be invoked",
        f"Function id '{_FUNCTION_ID}': DEGRADED function is waiting",
    ],
)
@pytest.mark.asyncio
async def test_unrelated_nim_bad_request_is_not_retried(
    degraded_chat: tuple[NvidiaNimProvider, AsyncMock], detail: str
) -> None:
    provider, create = degraded_chat

    create.side_effect = _bad_request(detail)
    with pytest.raises(ExecutionFailure) as exc_info:
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(), provider_call("test-model")
            )
            for frame in event.frames
        ]

    assert create.await_count == 1
    assert exc_info.value.kind is FailureKind.INVALID_REQUEST
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_degraded_wording_remains_non_retryable_for_other_providers() -> None:
    config = _config("https://openrouter.ai/api/v1")
    admission = immediate_admission(provider_name="nvidia_nim")
    error = _bad_request()

    assert classify(error).transient_status is None

    async with scripted_chat(OpenRouterProvider, config, admission=admission) as (
        provider,
        create,
    ):
        create.side_effect = error
        with pytest.raises(ExecutionFailure) as exc_info:
            [
                frame
                async for event in provider.stream_messages(
                    make_messages_request(), provider_call("test-model")
                )
                for frame in event.frames
            ]

    assert create.await_count == 1
    assert exc_info.value.kind is FailureKind.INVALID_REQUEST
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_admission_override_preserves_raw_exception_after_exhaustion() -> None:
    admission = immediate_admission(provider_name="nvidia_nim", max_attempts=2)
    errors = (_bad_request(), _bad_request())
    attempts = 0

    async def fail() -> None:
        nonlocal attempts
        error = errors[attempts]
        attempts += 1
        raise error

    override = Mock(return_value=overloaded_provider_failure())
    with (
        pytest.raises(openai.BadRequestError) as exc_info,
    ):
        await admission.start_execution().run_call(
            fail,
            operation_kind=ProviderOperationKind.GENERATION,
            provider_failure_override=override,
        )

    assert attempts == 2
    assert override.call_count == 2
    assert exc_info.value is errors[-1]


@pytest.mark.asyncio
async def test_degraded_function_http_400_does_not_retry_same_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admission = _admission()
    requests: list[object] = []

    def reject(_request: object) -> tuple[int, JsonObject]:
        requests.append(None)
        return 400, _bad_request_payload()

    mock_provider_http(monkeypatch, reject)
    provider = _nim(admission)
    with pytest.raises(ExecutionFailure):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(),
                provider_call("test-model", request_id="req_recovered"),
            )
            for frame in event.frames
        ]

    assert len(requests) == 1


@pytest.mark.asyncio
async def test_degraded_function_http_400_keeps_detailed_redacted_overload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admission = _admission()
    requests: list[object] = []

    def reject(_request: object) -> tuple[int, JsonObject]:
        requests.append(None)
        return 400, _bad_request_payload(
            body_extra={
                "authorization": "Bearer NIM_AUTH_SECRET",
                "api_key": "NIM_API_SECRET",
            }
        )

    mock_provider_http(monkeypatch, reject)
    provider = _nim(admission)

    with (
        patch("free_claude_code.providers.attempt_loop.loop.trace_event") as trace,
        pytest.raises(ExecutionFailure) as exc_info,
    ):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(),
                provider_call("test-model", request_id="req_degraded"),
            )
            for frame in event.frames
        ]

    assert len(requests) == 1

    failure = exc_info.value
    assert failure.kind is FailureKind.OVERLOADED
    assert failure.status_code == 529
    assert failure.retryable is True
    assert "Upstream provider NIM returned HTTP 400." in failure.message
    assert _DEGRADED_DETAIL in failure.message
    assert "Request ID: req_degraded" in failure.message
    assert "NIM_AUTH_SECRET" not in failure.message
    assert "NIM_API_SECRET" not in failure.message

    error_traces = [
        call.kwargs
        for call in trace.call_args_list
        if call.kwargs.get("event") == "provider.response.error"
    ]
    assert error_traces[-1]["exc_type"] == "BadRequestError"
    assert error_traces[-1]["failure_kind"] == "overloaded"
    assert error_traces[-1]["status_code"] == 529
    assert error_traces[-1]["provider_retryable"] is True
    assert "error_message" not in error_traces[-1]
