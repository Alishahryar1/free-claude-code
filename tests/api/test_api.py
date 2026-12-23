from collections.abc import AsyncIterator, Iterator
from typing import Never, override
from unittest.mock import MagicMock, patch

import pytest
from fastapi.applications import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from free_claude_code.application.ports import ProviderCall
from free_claude_code.config.constants import DEFAULT_MODEL
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
)
from tests.api.support import create_test_app
from tests.providers.support import immediate_admission, make_provider_config
from tests.wire_payload import (
    array_payload,
    object_payload,
    response_object,
    string_payload,
)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("prefix", ["", "anthropic/", "claude-3-freecc-no-thinking/"])
@pytest.mark.parametrize(
    "ref,upstream",
    [
        ("github_models/vendor/opus", DEFAULT_MODEL.split("/", 1)[1]),
        (
            "nvidia_nim/nvidia/nemotron-3-super-120b-a12b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
        ),
    ],
)
def test_retired_model_ingress_calls_replacement(
    client: TestClient, stream: bool, prefix: str, ref: str, upstream: str
) -> None:
    original = f"{prefix}{ref}"
    _stream_messages_calls.clear()
    response = client.post(
        "/v1/messages",
        json={
            "model": original,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
        },
    )
    assert response.status_code == 200
    assert len(_stream_messages_calls) == 1
    request, call = _stream_messages_calls[0]
    assert request.model == upstream
    assert call.response_model == original
    if prefix == "claude-3-freecc-no-thinking/":
        assert call.reasoning == ReasoningPolicy.off()


@pytest.fixture
def app() -> FastAPI:
    return create_test_app(Settings())


# Mock provider
mock_provider = MagicMock(spec=NvidiaNimProvider)

# Track stream_messages calls for test_model_mapping
_stream_messages_calls: list[tuple[MessagesRequest, ProviderCall]] = []


async def _mock_stream_messages(
    request: MessagesRequest, call: ProviderCall
) -> AsyncIterator[StreamOutput]:
    """Minimal async generator for streaming tests."""
    _stream_messages_calls.append((request, call))
    yield StreamOutput(
        (
            'event: message_start\ndata: {"type":"message_start","message":{"type":"message","id":"m","role":"assistant","content":[],"model":"test"}}\n\n',
        )
    )
    yield StreamOutput(
        (
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n',
        )
    )


async def _mock_pre_start_rate_limit(
    request: MessagesRequest, call: ProviderCall
) -> AsyncIterator[StreamOutput]:
    """Provider stream that fails before any downstream-visible SSE chunk."""
    _stream_messages_calls.append((request, call))
    raise ExecutionFailure(
        kind=FailureKind.RATE_LIMIT,
        status_code=429,
        message="upstream is busy",
        retryable=True,
    )
    yield StreamOutput(("unreachable",))


async def _mock_empty_stream(
    request: MessagesRequest, call: ProviderCall
) -> AsyncIterator[StreamOutput]:
    """Provider stream that completes without a protocol frame."""
    _stream_messages_calls.append((request, call))
    if False:
        yield StreamOutput(("unreachable",))


def _invalid_request_error(response: Response) -> JsonObject:
    assert response.status_code == 400
    payload = response_object(response)
    assert payload["type"] == "error"
    assert payload["request_id"] == response.headers["request-id"]
    error = object_payload(payload["error"])
    assert error["type"] == "invalid_request_error"
    return error


def _terminal_json_error(response: Response, *, status_code: int) -> JsonObject:
    assert response.status_code == status_code
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["x-should-retry"] == "false"
    request_id = response.headers["request-id"]
    payload = response_object(response)
    assert payload["request_id"] == request_id
    return object_payload(payload["error"])


mock_provider.stream_messages = _mock_stream_messages


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    """HTTP client with provider resolution stubbed; patch only for this file."""
    with (
        patch(
            "free_claude_code.api.routes.resolve_provider",
            return_value=mock_provider,
        ),
        TestClient(app) as test_client,
    ):
        yield test_client


def test_root(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["request-id"].startswith("req_")


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.headers["request-id"].startswith("req_")


def test_models_list(client: TestClient) -> None:
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response_object(response)
    assert data["has_more"] is False
    ids = [object_payload(item)["id"] for item in array_payload(data["data"])]
    assert "claude-sonnet-5-6" in ids
    assert data["first_id"] == ids[0]
    assert data["last_id"] == ids[-1]
    assert response.headers["x-request-id"] == response.headers["request-id"]


def test_probe_endpoints_return_204_with_allow_headers(client: TestClient) -> None:
    responses = [
        client.head("/"),
        client.options("/"),
        client.head("/health"),
        client.options("/health"),
        client.head("/v1/messages"),
        client.options("/v1/messages"),
        client.head("/v1/messages/count_tokens"),
        client.options("/v1/messages/count_tokens"),
    ]

    for response in responses:
        assert response.status_code == 204
        assert "Allow" in response.headers


def test_create_message_stream(client: TestClient) -> None:
    """Create message returns streaming response."""
    _stream_messages_calls.clear()
    payload = {
        "model": "claude-3-sonnet",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 100,
        "stream": True,
    }
    response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    assert "text/event-stream" in response.headers.get("content-type", "")
    content = b"".join(response.iter_bytes())
    assert b"message_start" in content or b"event:" in content
    assert _stream_messages_calls[0][1].request_id == response.headers["request-id"]


def test_auto_mode_classifier_without_stream_returns_json(client: TestClient) -> None:
    """Claude side queries omit stream and require one complete Message object."""
    _stream_messages_calls.clear()
    payload = {
        "model": "claude-opus-4-8",
        "max_tokens": 64,
        "system": (
            "You are a security monitor. Respond with <block>yes</block> "
            "or <block>no</block>."
        ),
        "messages": [
            {
                "role": "user",
                "content": "<transcript>\nBash curl example.com\n</transcript>",
            }
        ],
    }

    response = client.post("/v1/messages?beta=true", json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    body = response_object(response)
    assert body["type"] == "message"
    assert body["usage"] == {"input_tokens": 0, "output_tokens": 0}
    routed_request = _stream_messages_calls[0][0]
    assert routed_request.stream is False
    assert _stream_messages_calls[0][1].reasoning == ReasoningPolicy.prefer_off()


def test_create_message_ingress_error_has_request_id_without_terminal_header(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/messages",
        json={"model": "test", "messages": [], "max_tokens": 10, "stream": True},
    )

    assert response.status_code == 400
    assert "x-should-retry" not in response.headers
    assert response.json()["request_id"] == response.headers["request-id"]


def test_create_message_rejects_unportable_image_as_invalid_request() -> None:
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI",
        return_value=MagicMock(),
    ):
        provider = OpenAIChatProvider(
            make_provider_config(
                api_key="test-key",
                base_url="https://provider.invalid/v1",
            ),
            profile=OpenAIChatProfile(
                OpenAIChatRequestPolicy(
                    provider_name="TEST_CHAT",
                    reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
                ),
                NO_REASONING,
            ),
            admission=immediate_admission(provider_name="TEST_CHAT"),
        )
    test_app = create_test_app()
    with (
        patch("free_claude_code.api.routes.resolve_provider", return_value=provider),
        TestClient(test_app) as test_client,
    ):
        response = test_client.post(
            "/v1/messages",
            json={
                "model": "nvidia_nim/test-model",
                "max_tokens": 32,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "file", "file_id": "file_1"},
                            }
                        ],
                    }
                ],
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "file" in response.json()["error"]["message"]


def test_create_message_schema_validation_has_request_id_without_terminal_header(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/messages",
        json={"model": "test", "messages": "not-a-list"},
    )

    assert response.status_code == 422
    assert response.headers["request-id"].startswith("req_")
    assert "x-should-retry" not in response.headers


def test_create_message_pre_start_provider_error_returns_terminal_json(
    client: TestClient,
) -> None:
    """Pre-start provider failures keep status without enabling client retries."""
    mock_provider.stream_messages = _mock_pre_start_rate_limit
    _stream_messages_calls.clear()
    payload = {
        "model": "claude-3-sonnet",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 100,
        "stream": True,
    }

    with (
        patch("free_claude_code.api.response_streams.trace_event") as trace,
        patch("free_claude_code.application.execution.trace_event") as execution_trace,
    ):
        response = client.post("/v1/messages", json=payload)

    error = _terminal_json_error(response, status_code=429)
    assert error == {"type": "rate_limit_error", "message": "upstream is busy"}
    request_id = response.headers["request-id"]
    assert _stream_messages_calls[0][1].request_id == request_id
    route_trace = next(
        call.kwargs
        for call in execution_trace.call_args_list
        if call.kwargs.get("event") == "free_claude_code.api.route.resolved"
    )
    assert route_trace["request_id"] == request_id
    terminal_trace = next(
        call.kwargs
        for call in trace.call_args_list
        if call.kwargs.get("event")
        == "free_claude_code.api.response.terminal_execution_error"
    )
    assert terminal_trace == {
        "stage": "egress",
        "event": "free_claude_code.api.response.terminal_execution_error",
        "source": "api",
        "wire_api": "messages",
        "request_id": request_id,
        "status_code": 429,
        "error_type": "rate_limit_error",
        "client_should_retry": False,
        "exc_type": "ExecutionFailure",
        "failure_kind": "rate_limit",
        "provider_retryable": True,
    }
    mock_provider.stream_messages = _mock_stream_messages


@pytest.mark.parametrize(
    ("system_turn", "expected_text"),
    [
        ({"role": "system", "content": "system prompt"}, "system prompt"),
        (
            {
                "role": "system",
                "content": [{"type": "text", "text": "reminder"}],
                "clear_at": "next_user_message",
            },
            "reminder",
        ),
    ],
    ids=["text", "clear-at"],
)
@pytest.mark.parametrize("leading", [True, False], ids=["leading", "mid"])
def test_system_role_messages_are_moved_to_top_level(
    client: TestClient, system_turn: JsonObject, expected_text: str, leading: bool
) -> None:
    """Inline system turns are moved to ``system`` before reaching the provider."""
    _stream_messages_calls.clear()
    messages: list[JsonObject] = [{"role": "user", "content": "Hi"}]
    messages.insert(0 if leading else 1, system_turn)
    if not leading:
        messages.append({"role": "user", "content": "again"})

    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-sonnet",
            "messages": messages,
            "max_tokens": 100,
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert len(_stream_messages_calls) == 1
    request, _call = _stream_messages_calls[0]
    assert request.system == expected_text
    assert all(message.role != "system" for message in request.messages)
    assert len(request.messages) == (1 if leading else 2)


@pytest.mark.parametrize(
    ("existing_system", "expected_text", "expected_blocks"),
    [
        ("existing top-level", "existing top-level\ninline reminder", None),
        (
            [
                {
                    "type": "text",
                    "text": "cached block",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            None,
            [
                {
                    "type": "text",
                    "text": "cached block",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": "inline reminder"},
            ],
        ),
    ],
    ids=["string-system", "list-system-with-cache-control"],
)
def test_system_role_messages_merge_with_existing_system(
    client: TestClient,
    existing_system: object,
    expected_text: str | None,
    expected_blocks: list[JsonObject] | None,
) -> None:
    """Inline system text is appended without dropping existing block fields."""
    _stream_messages_calls.clear()
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-sonnet",
            "system": existing_system,
            "messages": [
                {"role": "user", "content": "Hi"},
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "inline reminder"}],
                },
            ],
            "max_tokens": 100,
        },
    )

    assert response.status_code == 200
    assert len(_stream_messages_calls) == 1
    request, _call = _stream_messages_calls[0]
    assert all(message.role != "system" for message in request.messages)
    if expected_text is not None:
        assert request.system == expected_text
    else:
        assert isinstance(request.system, list)
        assert [block.model_dump() for block in request.system] == expected_blocks


@pytest.mark.parametrize(
    "empty_content",
    ["", [], [{"type": "text", "text": ""}]],
    ids=["empty-string", "empty-list", "empty-text"],
)
def test_empty_system_turns_are_removed(
    client: TestClient, empty_content: object
) -> None:
    """Empty inline system turns are removed without changing ``system``."""
    _stream_messages_calls.clear()
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-sonnet",
            "system": "existing top-level",
            "messages": [
                {"role": "system", "content": empty_content},
                {"role": "user", "content": "Hi"},
            ],
            "max_tokens": 100,
        },
    )

    assert response.status_code == 200
    assert len(_stream_messages_calls) == 1
    request, _call = _stream_messages_calls[0]
    assert request.system == "existing top-level"
    assert all(message.role != "system" for message in request.messages)


@pytest.mark.parametrize(
    "invalid_block",
    [
        {"type": "text", "text": False},
        {"type": "text"},
    ],
    ids=["non-string-text", "missing-text"],
)
def test_system_turn_with_invalid_text_block_is_rejected(
    client: TestClient, invalid_block: JsonObject
) -> None:
    """A text block with invalid text is rejected instead of treated as empty."""
    _stream_messages_calls.clear()
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-sonnet",
            "messages": [
                {"role": "system", "content": [invalid_block]},
                {"role": "user", "content": "Hi"},
            ],
            "max_tokens": 100,
        },
    )

    error = _invalid_request_error(response)
    assert "System turns must contain only text content blocks" in string_payload(
        error["message"]
    )
    assert error["details"] == {"error_code": "mid_conversation_system_not_supported"}
    assert _stream_messages_calls == []


@pytest.mark.parametrize(
    ("path", "bad_system_json"),
    [
        ("/v1/messages", "42"),
        ("/v1/messages", "1e400"),
        ("/v1/messages/count_tokens", "42"),
        ("/v1/messages/count_tokens", "1e400"),
    ],
    ids=[
        "messages-int",
        "messages-inf",
        "count-tokens-int",
        "count-tokens-inf",
    ],
)
def test_malformed_existing_system_is_not_replaced(
    client: TestClient, path: str, bad_system_json: str
) -> None:
    """An inline system turn cannot mask a malformed top-level ``system``."""
    max_tokens = ', "max_tokens": 100' if path == "/v1/messages" else ""
    content = (
        '{"model": "claude-3-sonnet", "system": '
        + bad_system_json
        + ', "messages": [{"role": "system", "content": "reminder"}, '
        '{"role": "user", "content": "Hi"}]' + max_tokens + "}"
    )

    response = client.post(
        path, content=content, headers={"Content-Type": "application/json"}
    )

    error = _invalid_request_error(response)
    assert "System must be a string or a list of text blocks" in string_payload(
        error["message"]
    )
    assert error["details"] == {"error_code": "mid_conversation_system_not_supported"}


@pytest.mark.parametrize(
    "path",
    ["/v1/messages", "/v1/messages/count_tokens"],
    ids=["messages", "count-tokens"],
)
def test_non_finite_system_never_returns_500(client: TestClient, path: str) -> None:
    """Non-finite system values yield a serializable error, never a 500."""
    max_tokens = ', "max_tokens": 100' if path == "/v1/messages" else ""
    cases = [
        # Empty inline turn with malformed top-level system.
        '{"model": "claude-3-sonnet", "system": 1e400, '
        '"messages": [{"role": "system", "content": ""}, '
        '{"role": "user", "content": "Hi"}]' + max_tokens + "}",
        # Non-finite float nested inside a top-level system list.
        '{"model": "claude-3-sonnet", "system": [1e400], '
        '"messages": [{"role": "system", "content": "reminder"}, '
        '{"role": "user", "content": "Hi"}]' + max_tokens + "}",
        # Retry without inline turns still leaves a non-finite top-level system.
        '{"model": "claude-3-sonnet", "system": 1e400, '
        '"messages": [{"role": "user", "content": "Hi"}]' + max_tokens + "}",
    ]
    for content in cases:
        response = client.post(
            path, content=content, headers={"Content-Type": "application/json"}
        )
        assert response.status_code in (400, 422)
        assert response.json()


def test_validation_error_decodes_text_plain_bytes(client: TestClient) -> None:
    """A UTF-8 text/plain body produces a readable 422 detail."""
    response = client.post(
        "/v1/messages",
        content=b"hello",
        headers={"Content-Type": "text/plain"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["input"] == "hello"


def test_system_turn_with_unsupported_content_is_rejected(
    client: TestClient,
) -> None:
    """A system turn with non-text blocks is rejected instead of dropped."""
    _stream_messages_calls.clear()
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-3-sonnet",
            "messages": [
                {"role": "user", "content": "Hi"},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "reminder"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "AAAA",
                            },
                        },
                    ],
                },
            ],
            "max_tokens": 100,
        },
    )

    error = _invalid_request_error(response)
    assert "System turns must contain only text content blocks" in string_payload(
        error["message"]
    )
    assert error["details"] == {"error_code": "mid_conversation_system_not_supported"}
    assert _stream_messages_calls == []


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/messages",
            {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10},
        ),
        (
            "/v1/messages/count_tokens",
            {"messages": [{"role": "user", "content": "Hi"}]},
        ),
        ("/v1/responses", {"input": "Hi"}),
    ],
    ids=["messages", "count-tokens", "responses"],
)
def test_empty_model_is_rejected(
    client: TestClient, path: str, body: JsonObject
) -> None:
    """Every response names a model, so an empty one cannot be accepted."""
    _stream_messages_calls.clear()

    response = client.post(path, json={"model": " ", **body})

    assert response.status_code == 400
    assert "model must not be empty" in response.text
    assert _stream_messages_calls == []


def test_count_tokens_moves_system_role_messages(client: TestClient) -> None:
    """Token counting also moves inline system turns into ``system``."""
    captured: list[object] = []

    def _capture_token_count(messages: object, system: object, tools: object) -> int:
        captured.append(system)
        return 1

    with patch(
        "free_claude_code.api.routes.get_token_count",
        side_effect=_capture_token_count,
    ):
        response = client.post(
            "/v1/messages/count_tokens",
            headers={"User-Agent": "claude-cli/2.1.288 (external, cli)"},
            json={
                "model": "test",
                "messages": [
                    {"role": "system", "content": "reminder"},
                    {"role": "user", "content": "Hello"},
                ],
            },
        )

    assert response.status_code == 200
    assert captured == ["reminder"]


def test_model_mapping(client: TestClient) -> None:
    # Test Haiku mapping
    _stream_messages_calls.clear()
    payload_haiku = {
        "model": "claude-3-haiku-20240307",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 100,
        "stream": True,
    }
    assert client.post("/v1/messages", json=payload_haiku).status_code == 200
    assert len(_stream_messages_calls) == 1
    request, call = _stream_messages_calls[0]
    assert request.model != "claude-3-haiku-20240307"
    assert call.reasoning == ReasoningPolicy.provider_default()


@pytest.mark.parametrize(
    ("failure", "expected_type"),
    [
        (
            ExecutionFailure(
                FailureKind.AUTHENTICATION, 401, "Invalid Key", retryable=False
            ),
            "authentication_error",
        ),
        (
            ExecutionFailure(
                FailureKind.INVALID_REQUEST,
                400,
                "Invalid request api_key=SECRET useful detail",
                retryable=False,
            ),
            "invalid_request_error",
        ),
        (
            ExecutionFailure(
                FailureKind.RATE_LIMIT, 429, "Too Many Requests", retryable=True
            ),
            "rate_limit_error",
        ),
        (
            ExecutionFailure(
                FailureKind.OVERLOADED, 529, "Server Overloaded", retryable=True
            ),
            "overloaded_error",
        ),
        (
            ExecutionFailure(
                FailureKind.UPSTREAM, 503, "Upstream failed", retryable=True
            ),
            "api_error",
        ),
    ],
)
def test_provider_execution_errors_preserve_status_and_type(
    client: TestClient,
    failure: ExecutionFailure,
    expected_type: str,
) -> None:
    base_payload = {
        "model": "test",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 10,
        "stream": True,
    }

    def _raise_provider_error(*args: object, **kwargs: object) -> Never:
        raise failure

    try:
        mock_provider.stream_messages = _raise_provider_error
        response = client.post("/v1/messages", json=base_payload)
        error = _terminal_json_error(response, status_code=failure.status_code)
        assert error["type"] == expected_type
        message = string_payload(error["message"])
        assert "SECRET" not in message
        if expected_type == "invalid_request_error":
            assert "useful detail" in message
    finally:
        mock_provider.stream_messages = _mock_stream_messages


def test_empty_provider_stream_returns_terminal_json(client: TestClient) -> None:
    mock_provider.stream_messages = _mock_empty_stream
    try:
        response = client.post(
            "/v1/messages",
            json={
                "model": "test",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 10,
                "stream": True,
            },
        )
        error = _terminal_json_error(response, status_code=500)
        assert error["type"] == "api_error"
        assert error["message"] == "Stream ended before emitting a response."
    finally:
        mock_provider.stream_messages = _mock_stream_messages


def test_generic_stream_exception_returns_terminal_json(client: TestClient) -> None:
    """Unexpected provider execution failures return detailed terminal JSON."""

    def _raise_runtime(*args: object, **kwargs: object) -> Never:
        raise RuntimeError("unexpected crash")

    mock_provider.stream_messages = _raise_runtime
    response = client.post(
        "/v1/messages",
        json={
            "model": "test",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 10,
            "stream": True,
        },
    )
    error = _terminal_json_error(response, status_code=500)
    assert error["type"] == "api_error"
    assert error["message"] == "unexpected crash"
    mock_provider.stream_messages = _mock_stream_messages


def test_generic_stream_exception_with_status_code_returns_terminal_json(
    client: TestClient,
) -> None:
    """Ad-hoc status_code attrs do not become retryable HTTP responses."""

    class ExceptionWithStatus(RuntimeError):
        def __init__(self, msg: str, status_code: int = 500):
            super().__init__(msg)
            self.status_code = status_code

    def _raise_with_status(*args: object, **kwargs: object) -> Never:
        raise ExceptionWithStatus("bad gateway", 502)

    mock_provider.stream_messages = _raise_with_status
    response = client.post(
        "/v1/messages",
        json={
            "model": "test",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 10,
            "stream": True,
        },
    )
    error = _terminal_json_error(response, status_code=500)
    assert error["type"] == "api_error"
    assert error["message"] == "bad gateway"
    mock_provider.stream_messages = _mock_stream_messages


def test_generic_stream_exception_empty_message_returns_non_empty_error(
    client: TestClient,
) -> None:
    """Exceptions with empty __str__ still return a readable HTTP detail."""

    class SilentError(RuntimeError):
        @override
        def __str__(self) -> str:
            return ""

    def _raise_silent(*args: object, **kwargs: object) -> Never:
        raise SilentError()

    mock_provider.stream_messages = _raise_silent
    response = client.post(
        "/v1/messages",
        json={
            "model": "test",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 10,
            "stream": True,
        },
    )
    error = _terminal_json_error(response, status_code=500)
    assert error["type"] == "api_error"
    assert error["message"] != ""
    mock_provider.stream_messages = _mock_stream_messages


def test_count_tokens_endpoint(client: TestClient) -> None:
    """count_tokens endpoint returns token count."""
    response = client.post(
        "/v1/messages/count_tokens",
        json={"model": "test", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 200
    assert "input_tokens" in response.json()
    assert response.headers["request-id"].startswith("req_")


def test_stop_endpoint_no_workflow_no_cli_503(app: FastAPI, client: TestClient) -> None:
    """POST /stop without messaging workflow or cli_manager returns 503."""
    # Ensure no messaging workflow or cli_manager on app state
    if hasattr(app.state, "messaging_workflow"):
        delattr(app.state, "messaging_workflow")
    if hasattr(app.state, "cli_manager"):
        delattr(app.state, "cli_manager")
    response = client.post("/stop")
    assert response.status_code == 503
