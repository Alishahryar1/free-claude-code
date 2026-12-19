"""Provider test helpers with explicit admission ownership."""

import asyncio
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
)
from contextlib import asynccontextmanager
from inspect import isawaitable
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import httpx2
from openai import AsyncOpenAI
from openai._models import construct_type
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.completion_create_params import CompletionCreateParamsStreaming
from pydantic import BaseModel

from free_claude_code.application.connected_accounts import (
    ConnectedAccountPort,
    ConnectedAccountState,
)
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.reasoning import client_reasoning_policy
from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.async_iterators import AsyncCloseable
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
    is_list_or_tuple,
    is_wire_dict,
    json_text,
)
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderAdmissionController,
    _ClientAdmission,
)
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.openai_chat import (
    OpenAIChatProvider,
    create_openai_chat_provider,
)
from free_claude_code.providers.openai_chat.client import create_chat_client
from free_claude_code.providers.opencode import OpenCodeProvider
from tests.factories import capture_instances
from tests.provider_calls import provider_call
from tests.providers.admission_support import admission_controller
from tests.wire_payload import (
    decode_object,
    int_payload,
    object_array,
    object_payload,
    string_payload,
)

type MockResponse = httpx.Response | httpx2.Response
type MockHandler[RequestT] = Callable[
    [RequestT], MockResponse | Awaitable[MockResponse]
]


async def mock_response[ResponseT: (httpx.Response, httpx2.Response)](
    result: MockResponse | Awaitable[MockResponse],
    expected: type[ResponseT],
) -> ResponseT:
    response = await result if isawaitable(result) else result
    assert isinstance(response, expected)
    return response


REASONING_DEFAULT = ReasoningPolicy.provider_default()
REASONING_ON = ReasoningPolicy.on()
REASONING_OFF = ReasoningPolicy.off()


def stream_provider_request(
    provider: BaseProvider,
    wire: str,
    request: ChatRequest | MessagesRequest | OpenAIResponsesRequest | GeminiRequest,
    *,
    request_id: str = "test-request",
    response_model: str | None = None,
    reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    continuation: ContinuationSeed | None = None,
) -> AsyncIterator[StreamOutput]:
    call = provider_call(
        response_model if response_model not in (None, "") else request.model,
        request_id=request_id,
        reasoning=reasoning,
        continuation=continuation,
    )
    if wire == "messages":
        assert isinstance(request, MessagesRequest)
        return provider.stream_messages(request, call)
    if wire == "responses":
        assert isinstance(request, OpenAIResponsesRequest)
        return provider.stream_responses(request, call)
    if wire == "gemini":
        assert isinstance(request, GeminiRequest)
        return provider.stream_gemini(request, call)
    assert wire == "chat" and isinstance(request, ChatRequest)
    return provider.stream_chat(request, call)


def sdk_chat_chunk(value: object) -> ChatCompletionChunk:
    """Use the SDK's permissive wire construction for explicitly populated fixtures."""
    if isinstance(value, ChatCompletionChunk):
        return value

    def plain(item: object) -> JsonValue:
        if isinstance(item, (Mock, SimpleNamespace)):
            attributes: dict[str, object] = vars(item)
            return {
                key: plain(value)
                for key, value in attributes.items()
                if not key.startswith("_") and key not in {"method_calls"}
            }
        if isinstance(item, BaseModel):
            data: JsonObject = item.model_dump(mode="json")
            return data
        if is_wire_dict(item):
            return {json_text(key): plain(value) for key, value in item.items()}
        if is_list_or_tuple(item):
            return [plain(value) for value in item]
        assert item is None or isinstance(item, (str, int, float, bool)), type(item)
        return item

    payload: JsonObject = {
        "id": "chat_fixture",
        "object": "chat.completion.chunk",
        "model": "test",
        "created": 0,
        **object_payload(plain(value)),
    }
    for choice in object_array(payload.get("choices", [])):
        _ = choice.setdefault("index", 0)
    if isinstance(usage := payload.get("usage"), dict):
        usage.update(object_payload(usage.pop("model_extra", {})))
        if "total_tokens" not in usage:
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            usage["total_tokens"] = (
                int_payload(prompt) if prompt is not None else 0
            ) + (int_payload(completion) if completion is not None else 0)
    chunk = construct_type(value=payload, type_=ChatCompletionChunk)
    assert isinstance(chunk, ChatCompletionChunk)
    return chunk


def build_chat_provider[T: OpenAIChatProvider, **P](
    build: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> tuple[T, AsyncOpenAI]:
    """Capture just the client created during this provider's construction."""
    with capture_instances(
        "free_claude_code.providers.openai_chat.provider.create_chat_client",
        create_chat_client,
    ) as clients:
        provider = build(*args, **kwargs)
    (client,) = clients
    return provider, client


@asynccontextmanager
async def provider_client[T: OpenAIChatProvider, **P](
    build: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> AsyncGenerator[tuple[T, AsyncOpenAI]]:
    provider, client = build_chat_provider(build, *args, **kwargs)
    try:
        yield provider, client
    finally:
        await provider.cleanup()


@asynccontextmanager
async def scripted_chat[T: OpenAIChatProvider, **P](
    build: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> AsyncGenerator[tuple[T, AsyncMock]]:
    """Intercept only this provider's Chat completions."""
    async with provider_client(build, *args, **kwargs) as (provider, client):
        create = AsyncMock()
        with patch.object(client.chat.completions, "create", create):
            yield provider, create


def assert_chat_client(
    provider: OpenAIChatProvider, *, api_key: str, base_url: str
) -> None:
    """Check what the OpenAI SDK will use for requests."""
    client = provider._client
    assert client.api_key == api_key
    assert str(client.base_url).removesuffix("/") == base_url


def assert_chat_client_created(
    provider: OpenAIChatProvider, constructor: Mock, *, api_key: str, base_url: str
) -> None:
    """Check the exact constructor inputs before the SDK normalizes the URL."""
    constructor.assert_called_once()
    assert_chat_client(provider, api_key=api_key, base_url=base_url)
    assert constructor.call_args.kwargs["base_url"] == base_url


async def assert_cleanup_closes_client(provider: OpenAIChatProvider) -> None:
    client = provider._client
    assert not client.is_closed()
    close = AsyncMock(wraps=client.close)
    with patch.object(client, "close", close):
        await provider.cleanup()
    close.assert_called_once_with()
    close.assert_awaited_once_with()
    assert client.is_closed()


class SDKStreamDouble[EventT](AsyncIterator[EventT]):
    """Model the SDK iterator and async close API at mocked create boundaries."""

    def __init__(
        self,
        source: AsyncIterable[EventT],
        *,
        close: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._iterator = aiter(source)
        self._close = close

    def __aiter__(self) -> AsyncIterator[EventT]:
        return self

    async def __anext__(self) -> EventT:
        return await anext(self._iterator)

    async def close(self) -> None:
        try:
            if isinstance(self._iterator, AsyncCloseable):
                await self._iterator.aclose()
        finally:
            if self._close is not None:
                await self._close()


def completed_chat_stream(text: str = "ok") -> SDKStreamDouble[ChatCompletionChunk]:
    """Return an SDK stream that completes one text reply."""

    async def chunks() -> AsyncIterator[ChatCompletionChunk]:
        yield sdk_chat_chunk(
            {"choices": [{"delta": {"role": "assistant", "content": text}}]}
        )
        yield sdk_chat_chunk({"choices": [{"delta": {}, "finish_reason": "stop"}]})

    return SDKStreamDouble(chunks())


def make_provider_config(
    api_key: str | None,
    base_url: str,
    http_read_timeout: float = 120.0,
    http_write_timeout: float = 10.0,
    http_connect_timeout: float = 10.0,
    proxy: str | None = None,
    log_raw_sse_events: bool = False,
    log_api_error_tracebacks: bool = False,
) -> ProviderConfig:
    """Build a complete resolved config for isolated provider tests."""

    return ProviderConfig(
        api_key=api_key,
        base_url=base_url,
        http_read_timeout=http_read_timeout,
        http_write_timeout=http_write_timeout,
        http_connect_timeout=http_connect_timeout,
        proxy=proxy,
        log_raw_sse_events=log_raw_sse_events,
        log_api_error_tracebacks=log_api_error_tracebacks,
    )


class PreparedChatRequest(CompletionCreateParamsStreaming, closed=True):
    """Configured provider options sent through the OpenAI SDK."""


async def capture_openai_chat_wire_body(body: JsonObject) -> JsonObject:
    """Return the JSON body serialized by the OpenAI chat client."""
    if "stream" in body:
        raise TypeError("Prepared chat body already contains stream")

    captured: list[JsonObject] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        payload = decode_object(request.content)
        assert isinstance(payload, dict)
        captured.append(payload)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="data: [DONE]\n\n",
        )

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://provider.invalid/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    try:
        # The provider prepared these SDK options, including provider extensions.
        params = cast(PreparedChatRequest, {**body, "stream": True})
        stream = await client.chat.completions.create(**params)
        await stream.close()
    finally:
        await client.close()

    assert len(captured) == 1
    return captured[0]


def bound_controller(admission: ProviderAdmission) -> ProviderAdmissionController:
    """Compare credential recovery ownership independently of the client's slot."""
    assert isinstance(admission, _ClientAdmission)
    return admission._controller


def immediate_admission(
    *,
    provider_name: str = "TEST",
    max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT,
) -> ProviderAdmissionController:
    """Return a real controller with deterministic zero-delay recovery."""
    return admission_controller(provider_name=provider_name, max_attempts=max_attempts)


def profiled_provider(
    provider_id: str,
    config: ProviderConfig,
    *,
    admission: ProviderAdmissionController | None = None,
) -> OpenAIChatProvider:
    """Construct one declarative provider for a focused behavior test."""
    return create_openai_chat_provider(
        provider_id,
        config,
        admission
        if admission is not None
        else immediate_admission(provider_name=provider_id),
    )


async def list_standard_models(
    provider: OpenAIChatProvider, payload: JsonObject
) -> frozenset[ProviderModelInfo]:
    """Read one standard /models page through the provider's SDK and parser."""
    response = httpx2.Response(200, json=payload)
    infos = await list_models_with_responses(provider, response)
    assert response.request.url.path.endswith("/models")
    assert response.request.url.query == b""
    return infos


async def wait_for_login(manager: ConnectedAccountPort) -> None:
    async with asyncio.timeout(5):
        while manager.status().state is ConnectedAccountState.CONNECTING:
            await asyncio.sleep(0)


async def list_http_models(
    provider: BaseProvider, *responses: httpx.Response
) -> tuple[frozenset[ProviderModelInfo], list[httpx.Request]]:
    """Observe the native discovery requests made outside the OpenAI SDK."""
    pending = iter(responses)
    requests: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return next(pending)

    transport = httpx.MockTransport(reply)
    try:
        with patch.object(
            httpx.AsyncHTTPTransport,
            "handle_async_request",
            transport.handle_async_request,
        ):
            models = await provider.list_model_infos()
    finally:
        await provider.cleanup()
    assert all(request.method == "GET" for request in requests)
    return models, requests


async def list_models_with_responses(
    provider: OpenAIChatProvider, *responses: httpx2.Response
) -> frozenset[ProviderModelInfo]:
    """Serve one response per catalog GET and close the provider after discovery."""
    pending = iter(responses)
    methods: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        methods.append(request.method)
        return next(pending)

    transport = httpx2.MockTransport(reply)
    try:
        with patch.object(
            httpx2.AsyncHTTPTransport,
            "handle_async_request",
            transport.handle_async_request,
        ):
            return await provider.list_model_infos()
    finally:
        await provider.cleanup()
        assert methods == ["GET"] * len(responses)


def messages_chat_body(
    provider: OpenAIChatProvider | OpenCodeProvider,
    request: MessagesRequest,
    *,
    reasoning: ReasoningPolicy | None = None,
) -> JsonObject:
    """Build the Chat body using client intent unless a test supplies the policy."""
    if reasoning is None:
        reasoning = client_reasoning_policy(request)
    body, _ = provider._chat._build_request_body(request, reasoning=reasoning)
    return body


def without_empty_reasoning(value: JsonValue) -> JsonValue:
    """Compare unrelated wire contracts without negotiated empty placeholders.

    Populated reasoning and all other request fields remain observable. Projection
    tests assert the empty representations themselves.
    """
    empty_items: tuple[JsonObject, ...] = (
        {"type": "thinking", "thinking": ""},
        {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": ""}],
            "summary": [],
        },
    )
    if isinstance(value, list):
        return [
            without_empty_reasoning(item) for item in value if item not in empty_items
        ]
    if isinstance(value, dict):
        return {
            key: without_empty_reasoning(item)
            for key, item in value.items()
            if not (
                value.get("role") == "assistant"
                and key in {"reasoning_content", "reasoning"}
                and item == ""
            )
        }
    return value


def continuation_seed(text: str = "", thinking: str = "") -> ContinuationSeed:
    from free_claude_code.core.stream_recovery import ContinuationSeed

    items: list[JsonObject] = []
    if thinking != "":
        items.append({"type": "thinking", "thinking": thinking})
    if text != "":
        items.append({"type": "text", "text": text})
    return ContinuationSeed("messages", tuple(items))


def assistant_history_text(rows: JsonValue) -> str:
    """Read actual assistant answer text across both upstream request formats."""
    parts = []
    for row in object_array(rows):
        if row.get("role") != "assistant":
            continue
        content = row.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(
                string_payload(part.get("text", ""))
                for part in object_array(content)
                if part.get("type") in {"text", "output_text"}
            )
    return "".join(parts)
