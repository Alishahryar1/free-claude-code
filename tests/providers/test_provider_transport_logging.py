"""Tests for credential-safe provider transport logging."""

import logging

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
    scripted_chat,
)


async def _failure_logs(
    caplog: pytest.LogCaptureFixture, error: Exception, *, verbose: bool = False
) -> str:
    config = make_provider_config(
        api_key="k",
        base_url="http://localhost:1/v1",
        log_api_error_tracebacks=verbose,
    )
    async with scripted_chat(
        NvidiaNimProvider, config, admission=immediate_admission()
    ) as (provider, create):
        create.side_effect = error
        with caplog.at_level(logging.ERROR), pytest.raises(ExecutionFailure):
            async for _ in provider.stream_messages(
                make_messages_request(), provider_call("test-model")
            ):
                pass
    return " | ".join(record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_stream_failure_default_logs_exclude_exception_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    messages = await _failure_logs(caplog, RuntimeError("SECRET_OPENAI_COMPAT"))
    assert "SECRET_OPENAI_COMPAT" not in messages
    assert "exc_type=RuntimeError" in messages


@pytest.mark.asyncio
async def test_stream_failure_default_logs_cause_types_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "http://localhost:1/v1/chat/completions")
    )
    error.__cause__ = httpx2.ConnectError("SECRET_CAUSE_DETAIL")
    messages = await _failure_logs(caplog, error)
    assert "SECRET_CAUSE_DETAIL" not in messages
    assert "exc_type=APIConnectionError" in messages
    assert "cause_types=ConnectError" in messages


@pytest.mark.asyncio
async def test_stream_failure_verbose_traceback_redacts_credentials(
    caplog: pytest.LogCaptureFixture,
) -> None:
    messages = await _failure_logs(
        caplog,
        RuntimeError("api_key=SECRET_OPENAI_COMPAT useful traceback detail"),
        verbose=True,
    )
    assert "api_key=<redacted>" in messages
    assert "useful traceback detail" in messages
    assert "SECRET_OPENAI_COMPAT" not in messages


@pytest.mark.asyncio
async def test_http_failure_logs_status_without_upstream_response_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    request = httpx2.Request("POST", "http://localhost:1/v1/chat/completions")
    error = openai.APIStatusError(
        "503 upstream unavailable",
        response=httpx2.Response(503, request=request),
        body={"error": {"message": "inference queue unavailable", "token": "SECRET"}},
    )
    messages = await _failure_logs(caplog, error)
    assert "http_status=503" in messages
    assert "inference queue unavailable" not in messages
    assert "api_key" not in messages
    assert "SECRET" not in messages
