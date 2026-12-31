"""OpenAI Responses fixtures shared by transport and replay tests."""

import json
from collections.abc import AsyncIterator, Callable, Mapping

import httpx2
from openai import AsyncOpenAI

from free_claude_code.application.response_collection import collect_response
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ResponsesToolPolicy,
)
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.openai_api.provider import OpenAIAPIProvider
from free_claude_code.providers.openai_codex.auth import OpenAIAccess
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport
from tests.provider_calls import provider_call
from tests.providers.support import immediate_admission, make_provider_config
from tests.public_stream import delivered


def completed_response(
    *,
    model: str = "upstream-model",
    input_tokens: int = 8,
    cached_tokens: int = 3,
    output_tokens: int = 2,
) -> JsonObject:
    return {
        "id": "resp_test",
        "created_at": 0,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": None,
        "model": model,
        "object": "response",
        "output": [],
        "parallel_tool_calls": True,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "background": False,
        "conversation": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "previous_response_id": None,
        "prompt": None,
        "prompt_cache_key": None,
        "reasoning": None,
        "safety_identifier": None,
        "service_tier": "default",
        "status": "completed",
        "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "top_logprobs": 0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        },
        "user": None,
        "store": False,
    }


def text_delta(text: str, *, sequence: int = 0) -> JsonObject:
    return {
        "type": "response.output_text.delta",
        "sequence_number": sequence,
        "item_id": "item_text",
        "output_index": 0,
        "content_index": 0,
        "delta": text,
        "logprobs": [],
    }


def completed_event(*, sequence: int = 1) -> JsonObject:
    return {
        "type": "response.completed",
        "sequence_number": sequence,
        "response": completed_response(),
    }


def responses_sse(*events: Mapping[str, object]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


TEST_OPENAI_BASE_URL = "https://provider.invalid/v1"


def responses_client(
    handler: Callable[[httpx2.Request], httpx2.Response],
    *,
    api_key: str = "test-key",
) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=api_key,
        base_url=TEST_OPENAI_BASE_URL,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )


def responses_transport(
    client: AsyncOpenAI,
    *,
    max_attempts: int = 5,
    admission: ProviderAdmission | None = None,
    tool_policy: ResponsesToolPolicy = ResponsesToolPolicy(),
) -> OpenAIResponsesTransport:
    return OpenAIResponsesTransport(
        client=client,
        admission=admission
        if admission is not None
        else immediate_admission(
            provider_name="TEST_RESPONSES",
            max_attempts=max_attempts,
        ),
        provider_name="TEST_RESPONSES",
        read_timeout_s=120.0,
        log_raw_sse_events=False,
        tool_policy=tool_policy,
    )


async def collect_native(
    transport: OpenAIResponsesTransport,
    request: OpenAIResponsesRequest,
    *,
    reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    public: bool = False,
) -> list[str]:
    stream = transport.stream_responses(
        request,
        provider_call(
            "public-model",
            request_id="req_native_responses",
            reasoning=reasoning,
            input_tokens=11,
        ),
    )
    if public:
        return [await delivered(stream, "responses")]
    return list(await collect_response(stream, protocol="responses"))


def response_events(*events: tuple[str, JsonObject]) -> str:
    return "".join(
        f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events
    )


def complete_stream(text: str) -> str:
    return response_events(
        (
            "response.created",
            {"type": "response.created", "response": {"id": "resp_1"}},
        ),
        (
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": text},
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "usage": {"input_tokens": 3, "output_tokens": 2},
                },
            },
        ),
    )


def openai_api_provider(
    handler: httpx2.MockTransport, *, max_attempts: int = 1
) -> OpenAIAPIProvider:
    return OpenAIAPIProvider(
        make_provider_config("platform-key", "https://api.openai.com/v1"),
        admission=immediate_admission(
            provider_name="openai_api", max_attempts=max_attempts
        ),
        transport=handler,
    )


async def collect_stream(stream: AsyncIterator[StreamOutput]) -> str:
    return "".join([frame async for chunk in stream for frame in chunk.frames])


class FakeCodexAuth:
    def __init__(self) -> None:
        self.access_calls = 0
        self.recovery_calls = 0
        self.current_token = "access_1"

    async def access(self) -> OpenAIAccess:
        self.access_calls += 1
        return OpenAIAccess(self.current_token, "account_1", False)

    async def recover_unauthorized(self, rejected_token: str) -> OpenAIAccess:
        assert rejected_token == self.current_token
        self.recovery_calls += 1
        self.current_token = "access_2"
        return OpenAIAccess(self.current_token, "account_1", False)


def codex_config() -> ProviderConfig:
    return make_provider_config(
        api_key="",
        base_url="https://chatgpt.com/backend-api/codex",
    )
