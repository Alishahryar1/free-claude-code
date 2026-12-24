"""Tests for credential-safe provider transport logging."""

import logging
from unittest.mock import AsyncMock, patch

import httpx2
import openai
import pytest

from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
)


def _provider(*, verbose: bool = False) -> NvidiaNimProvider:
    return NvidiaNimProvider(
        make_provider_config(
            api_key="k",
            base_url="http://localhost:1/v1",
            log_api_error_tracebacks=verbose,
        ),
        admission=immediate_admission(),
    )


@pytest.mark.asyncio
async def test_stream_failure_default_logs_exclude_exception_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = _provider()
    with (
        patch.object(
            provider._chat,
            "_open_stream",
            new_callable=AsyncMock,
            side_effect=RuntimeError("SECRET_OPENAI_COMPAT"),
        ),
        caplog.at_level(logging.ERROR),
        pytest.raises(ExecutionFailure),
    ):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(), provider_call("test-model")
            )
            for frame in event.frames
        ]

    messages = " | ".join(record.getMessage() for record in caplog.records)
    assert "SECRET_OPENAI_COMPAT" not in messages
    assert "exc_type=RuntimeError" in messages


@pytest.mark.asyncio
async def test_stream_failure_default_logs_cause_types_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = _provider()
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "http://localhost:1/v1/chat/completions")
    )
    error.__cause__ = httpx2.ConnectError("SECRET_CAUSE_DETAIL")
    with (
        patch.object(
            provider._chat,
            "_open_stream",
            new_callable=AsyncMock,
            side_effect=error,
        ),
        caplog.at_level(logging.ERROR),
        pytest.raises(ExecutionFailure),
    ):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(), provider_call("test-model")
            )
            for frame in event.frames
        ]

    messages = " | ".join(record.getMessage() for record in caplog.records)
    assert "SECRET_CAUSE_DETAIL" not in messages
    assert "exc_type=APIConnectionError" in messages
    assert "cause_types=ConnectError" in messages


@pytest.mark.asyncio
async def test_http_failure_logs_status_without_upstream_response_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = _provider()
    request = httpx2.Request("POST", "http://localhost:1/v1/chat/completions")
    error = openai.APIStatusError(
        "503 upstream unavailable",
        response=httpx2.Response(503, request=request),
        body={"error": {"message": "inference queue unavailable", "token": "SECRET"}},
    )
    with (
        patch.object(
            provider._chat,
            "_open_stream",
            new_callable=AsyncMock,
            side_effect=error,
        ),
        caplog.at_level(logging.ERROR),
        pytest.raises(ExecutionFailure),
    ):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(), provider_call("test-model")
            )
            for frame in event.frames
        ]

    messages = " | ".join(record.getMessage() for record in caplog.records)
    assert "http_status=503" in messages
    assert "inference queue unavailable" not in messages
    assert "api_key" not in messages
    assert "SECRET" not in messages


@pytest.mark.asyncio
async def test_stream_failure_verbose_mode_keeps_error_logs_metadata_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = _provider(verbose=True)
    with (
        patch.object(
            provider._chat,
            "_open_stream",
            new_callable=AsyncMock,
            side_effect=RuntimeError(
                "api_key=SECRET_OPENAI_COMPAT useful traceback detail"
            ),
        ),
        caplog.at_level(logging.ERROR),
        pytest.raises(ExecutionFailure),
    ):
        [
            frame
            async for event in provider.stream_messages(
                make_messages_request(), provider_call("test-model")
            )
            for frame in event.frames
        ]

    messages = " | ".join(record.getMessage() for record in caplog.records)
    assert "exc_type=RuntimeError" in messages
    assert "api_key" not in messages
    assert "useful traceback detail" not in messages
    assert "SECRET_OPENAI_COMPAT" not in messages
