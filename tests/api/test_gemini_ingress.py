"""Documented Gemini generation routes own authentication and response lifetime."""

import json
import logging
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

from free_claude_code.api.generation_paths import generation_api
from free_claude_code.application.ports import ProviderCall
from free_claude_code.cli.uvicorn_server import (
    QueryCredentialFilter,
    uvicorn_log_config,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.gemini.models import GeminiRequest
from free_claude_code.core.gemini.native_request import native_gemini_body
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import ReasoningEffort
from free_claude_code.core.stream_output import StreamOutput
from tests.api.support import create_test_app, provider_manager_for_app
from tests.wire_payload import object_array, object_payload, response_object

# Google documents /v1beta; Gemini SDKs given a custom base URL call /v1.
PREFIXES = ("/v1beta/models", "/v1/models")


def body():
    return {"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("model", ["model:free", "model%3Afree", "model:region:free"])
@pytest.mark.parametrize("prefix", PREFIXES)
def test_routed_model_preserves_colons(
    prefix: str, streaming: bool, model: str
) -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    action = "streamGenerateContent?alt=sse" if streaming else "generateContent"
    with TestClient(app) as client:
        response = client.post(f"{prefix}/groq/{model}:{action}", json=body())
    assert response.status_code == 200, response.text
    assert calls[0][0].model == model.replace("%3A", ":")
    assert calls[0][1].response_model == "groq/" + model.replace("%3A", ":")


def fixture_provider():
    provider = Mock()
    provider.cleanup = AsyncMock()
    provider.list_model_infos = AsyncMock(return_value=frozenset())
    calls = []

    async def stream(request: GeminiRequest, call: ProviderCall):
        calls.append((request, call))
        for part in ({"text": "Hello "}, {"text": "world"}):
            yield (
                StreamOutput(
                    (
                        "data: "
                        + json.dumps(
                            {
                                "responseId": "fcc_test",
                                "modelVersion": call.response_model,
                                "candidates": [
                                    {
                                        "index": 0,
                                        "content": {"role": "model", "parts": [part]},
                                    }
                                ],
                            }
                        )
                        + "\n\n",
                    )
                )
            )
        yield (
            StreamOutput(
                (
                    "data: "
                    + json.dumps(
                        {
                            "responseId": "fcc_test",
                            "modelVersion": call.response_model,
                            "candidates": [{"index": 0, "finishReason": "STOP"}],
                            "usageMetadata": {
                                "promptTokenCount": 3,
                                "candidatesTokenCount": 2,
                                "totalTokenCount": 5,
                            },
                        }
                    )
                    + "\n\n",
                )
            )
        )

    provider.stream_gemini = stream
    return provider, calls


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("prefix", PREFIXES)
def test_generation_routes_use_the_selected_backend_and_release_lease(
    prefix: str, streaming: bool
) -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    suffix = "streamGenerateContent?alt=sse" if streaming else "generateContent"
    with TestClient(app) as client:
        response = client.post(f"{prefix}/public-model:{suffix}", json=body())
    assert response.status_code == 200, response.text
    if streaming:
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "[DONE]" not in response.text and "event:" not in response.text
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1]["candidates"][0]["finishReason"] == "STOP"
    else:
        value = response_object(response)
        assert object_payload(object_array(value["candidates"])[0]["content"])[
            "parts"
        ] == [{"text": "Hello world"}]
        assert object_payload(value["usageMetadata"])["totalTokenCount"] == 5
    assert len(calls) == 1
    assert calls[0][0].model == "backend"
    assert calls[0][1].response_model == "public-model"
    assert provider_manager_for_app(app)._current.active_leases == 0


@pytest.mark.parametrize("credential", ["header", "query", "bearer"])
@pytest.mark.parametrize("prefix", PREFIXES)
def test_gemini_credentials_authenticate_the_proxy_not_the_upstream(
    prefix: str, credential: str
) -> None:
    provider, calls = fixture_provider()
    app = create_test_app(
        Settings(
            MODEL="groq/backend",
            PROXY_AUTH_ENABLED=True,
            proxy_auth_token="fcc-test-token",
        ),
        providers={"groq": provider},
    )
    headers = (
        {"x-goog-api-key": "fcc-test-token"}
        if credential == "header"
        else {"authorization": "Bearer fcc-test-token"}
        if credential == "bearer"
        else {}
    )
    query = "?key=fcc-test-token" if credential == "query" else ""
    with TestClient(app) as client:
        response = client.post(
            f"{prefix}/model:generateContent" + query, headers=headers, json=body()
        )
    assert response.status_code == 200, response.text
    forwarded = calls[0][1].request_headers
    assert "x-goog-api-key" not in forwarded
    assert "authorization" not in forwarded


@pytest.mark.parametrize(
    "headers,query",
    [
        ({}, ""),
        ({"x-goog-api-key": "wrong"}, "?key=fcc-test-token"),
        ({"authorization": "Bearer wrong", "x-goog-api-key": "fcc-test-token"}, ""),
        ({}, "?key=fcc-test-token&key=other"),
    ],
)
@pytest.mark.parametrize("prefix", PREFIXES)
def test_invalid_auth_is_a_google_error_before_inference(
    prefix: str, headers: dict[str, str], query: str
) -> None:
    provider, calls = fixture_provider()
    app = create_test_app(
        Settings(
            MODEL="groq/backend",
            PROXY_AUTH_ENABLED=True,
            proxy_auth_token="fcc-test-token",
        ),
        providers={"groq": provider},
    )
    with TestClient(app) as client:
        response = client.post(
            f"{prefix}/model:generateContent" + query, headers=headers, json=body()
        )
    assert response.status_code in {400, 401}, response.text
    assert (
        object_payload(response_object(response)["error"])["code"]
        == response.status_code
    )
    assert object_payload(response_object(response)["error"])["status"] in {
        "UNAUTHENTICATED",
        "INVALID_ARGUMENT",
    }
    assert not calls


@pytest.mark.parametrize(
    "request_body",
    [
        {},
        {"contents": []},
        {**body(), "cachedContent": "caches/foreign"},
        {**body(), "generationConfig": {"candidateCount": 2}},
    ],
)
@pytest.mark.parametrize("prefix", PREFIXES)
def test_invalid_or_unsupported_requests_are_rejected_before_inference(
    prefix: str, request_body: JsonObject
) -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    with TestClient(app) as client:
        response = client.post(f"{prefix}/model:generateContent", json=request_body)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["status"] == "INVALID_ARGUMENT"
    assert not calls


def test_validation_trace_reports_gemini_shape_and_error_message() -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    with (
        patch("free_claude_code.api.app.trace_event") as trace,
        TestClient(app) as client,
    ):
        response = client.post(
            "/v1beta/models/model:generateContent",
            json={
                **body(),
                "generationConfig": {"thinkingConfig": {"thinkingLevel": "XHIGH"}},
            },
        )
    assert response.status_code == 400, response.text
    assert not calls
    validation_calls = [
        call.kwargs
        for call in trace.call_args_list
        if call.kwargs.get("event") == "server.request.validation_failed"
    ]
    assert len(validation_calls) == 1
    fields = validation_calls[0]
    messages = fields.get("error_messages")
    assert isinstance(messages, list) and len(messages) == 1
    assert messages[0] == (
        "Input should be 'THINKING_LEVEL_UNSPECIFIED', 'MINIMAL', 'LOW', 'MEDIUM' or 'HIGH'"
    )
    assert fields["message_summary"] == [
        {
            "role": "user",
            "content_kind": "list",
            "block_types": ["dict"],
            "block_keys": [["text"]],
        }
    ]


@pytest.mark.parametrize(
    "method,path,status",
    [
        ("GET", "/v1beta/models/model:generateContent", 405),
        ("POST", "/v1beta/models/model:unknown", 404),
        ("POST", "/v1beta/models/:generateContent", 400),
        ("POST", "/v1beta/models/model:streamGenerateContent", 400),
        ("POST", "/v1beta/models/model:generateContent?alt=sse", 400),
        ("GET", "/v1/models/model:generateContent", 405),
        ("POST", "/v1/models/:generateContent", 400),
        ("POST", "/v1/models/model:streamGenerateContent", 400),
        ("POST", "/v1/models/model:generateContent?alt=sse", 400),
    ],
)
def test_gemini_route_family_errors_use_google_envelopes(
    method: str, path: str, status: int
) -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    with TestClient(app) as client:
        response = client.request(method, path, json=body())
    assert response.status_code == status
    assert response.json()["error"]["code"] == status
    assert response.headers["request-id"] == response.headers["x-request-id"]
    assert not calls


@pytest.mark.parametrize("prefix", PREFIXES)
def test_repeated_material_json_key_is_rejected_before_inference(prefix: str) -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    with TestClient(app) as client:
        response = client.post(
            f"{prefix}/model:generateContent",
            content='{"contents":[],"contents":[{"parts":[{"text":"ok"}]}]}',
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 400
    assert not calls


@pytest.mark.parametrize("console", [False, True])
@pytest.mark.parametrize("prefix", PREFIXES)
def test_query_api_key_is_masked_before_uvicorn_console_and_file_handlers(
    prefix: str, console: bool
) -> None:
    config = uvicorn_log_config(console=console)
    loggers = config["loggers"]
    assert isinstance(loggers, dict)
    assert loggers["uvicorn.access"]["filters"] == ["query_credentials"]
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        (
            "127.0.0.1",
            "POST",
            f"{prefix}/m:generateContent?ke%79=SECRET&alt=json&key=SECOND",
            "1.1",
            400,
        ),
        None,
    )
    assert QueryCredentialFilter().filter(record)
    assert "SECRET" not in record.getMessage() and "SECOND" not in record.getMessage()
    assert "alt=json" in record.getMessage()


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/v1beta/models/model:generateContent", "gemini"),
        ("/v1beta/models/model:unknown", "gemini"),
        ("/v1/models/groq/model:free:generateContent", "gemini"),
        ("/v1/models/model:streamGenerateContent", "gemini"),
        ("/v1/models", None),
        ("/v1/models/gpt-4o", None),
        ("/v1/models/ft:gpt-4o:org::id", None),
        ("/v1/models/model:unknown", None),
    ],
)
def test_only_gemini_generation_methods_are_gemini_under_v1_models(
    path: str, expected: str | None
) -> None:
    assert generation_api(path) == expected


def test_openai_model_list_is_unchanged_beside_the_gemini_route() -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    with TestClient(app) as client:
        response = client.get("/v1/models")
    assert response.status_code == 200, response.text
    assert response.json()["object"] == "list"
    assert "x-request-id" in response.headers
    assert not calls


def test_antigravity_session_id_and_xhigh_thinking_level_are_accepted() -> None:
    provider, calls = fixture_provider()
    app = create_test_app(Settings(MODEL="groq/backend"), providers={"groq": provider})
    payload = {
        **body(),
        "sessionId": "acp-session",
        "generationConfig": {"thinkingConfig": {"thinkingLevel": "XHIGH"}},
    }
    with TestClient(app) as client:
        response = client.post(
            "/v1beta/models/model:streamGenerateContent?alt=sse", json=payload
        )
    assert response.status_code == 200, response.text
    request = calls[0][0]
    assert request.reasoning_policy().effort is ReasoningEffort.XHIGH
    native = native_gemini_body(request)
    assert "sessionId" not in native
    assert object_payload(
        object_payload(native["generationConfig"])["thinkingConfig"]
    ) == {"thinkingLevel": "XHIGH"}
