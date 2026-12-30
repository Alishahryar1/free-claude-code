"""Groq quota error and output cap fixtures."""

from unittest.mock import AsyncMock

import httpx2
import openai
from openai.types.chat import ChatCompletionChunk

from free_claude_code.config.provider_catalog import GROQ_DEFAULT_BASE
from free_claude_code.providers.groq import GroqProvider
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    SDKStreamDouble,
    completed_chat_stream,
    immediate_admission,
    make_provider_config,
)

GROQ_MODEL = "openai/gpt-oss-120b"


ORIGINAL_MAX = 24_576


ITPM_MESSAGE = (
    "Request too large for model `qwen/qwen3.8-27b` on input tokens per minute "
    "(ITPM): Limit 7000, Requested 23253, please reduce your message size"
)


def groq_error_detail(
    message: str = (
        "Request too large for model `openai/gpt-oss-120b` on tokens per minute "
        "(TPM): Limit 8000, Requested 26206, please reduce your message size"
    ),
    *,
    error_type: str = "tokens",
    code: str = "rate_limit_exceeded",
) -> dict[str, str]:
    return {"message": message, "type": error_type, "code": code}


def groq_status_error(
    *,
    status: int = 413,
    detail: object | None = None,
    wrapped: bool = False,
) -> openai.APIStatusError:
    request = httpx2.Request("POST", f"{GROQ_DEFAULT_BASE}/chat/completions")
    response = httpx2.Response(status, request=request)
    body = groq_error_detail() if detail is None else detail
    if wrapped:
        body = {"error": body}
    return openai.APIStatusError(
        "Groq request rejected",
        response=response,
        body=body,
    )


def groq_provider(*, max_attempts: int = 5) -> GroqProvider:
    return GroqProvider(
        make_provider_config("test-groq-key", GROQ_DEFAULT_BASE),
        admission=immediate_admission(
            provider_name="GROQ",
            max_attempts=max_attempts,
        ),
    )


class BadRequest(Exception):
    """Stand-in for openai.BadRequestError (status_code + optional JSON body)."""

    def __init__(self, message: str, body: object | None = None):
        super().__init__(message)
        self.status_code = 400
        self.body = body


async def send_chat(provider: GroqProvider, max_tokens: int = 64000) -> None:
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


def sent_output_caps(create: AsyncMock) -> list[int]:
    return [call.kwargs["max_completion_tokens"] for call in create.await_args_list]


def successful_stream() -> SDKStreamDouble[ChatCompletionChunk]:
    return completed_chat_stream()
