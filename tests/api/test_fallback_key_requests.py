"""Numbered fallback credentials reach actual HTTP requests across transports."""

import json
import time
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.config.loader import settings_from_env
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.admission_capacity import ProviderCapacityLimiter
from tests.api.support import create_test_app, local_admin_client
from tests.api.test_delivered_stream_recovery import text_events
from tests.fixture_parameters import fixture_parameter
from tests.providers.http_support import mock_provider_http
from tests.providers.messages_support import messages_sse
from tests.wire_payload import (
    decode_object,
    object_payload,
    response_object,
    string_payload,
)

KEYS = ["synthetic-first", "synthetic-second", "synthetic-third"]
CUSTOM_ID = "custom_" + "d" * 32


@pytest.fixture(params=[403, 429], ids=["permission-rejection", "rate-limit"])
def upstream(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> tuple[list[tuple[str, JsonObject]], list[str], int]:
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing-ca.pem"))
    calls = []
    lookups: list[str] = []
    failure_status: int = fixture_parameter(request, int)
    build = ProviderAdmissionController.__init__

    def fast_backoff(
        self: ProviderAdmissionController,
        *,
        provider_name: str,
        rate_limit: int = 40,
        rate_window: float = 60.0,
        max_concurrency: int = 5,
        max_attempts: int = PROVIDER_MAX_ATTEMPTS_DEFAULT,
        capacity: ProviderCapacityLimiter | None = None,
    ) -> None:
        build(
            self,
            provider_name=provider_name,
            rate_limit=rate_limit,
            rate_window=rate_window,
            max_concurrency=max_concurrency,
            max_attempts=max_attempts,
            base_delay=0.1,
            max_delay=0.1,
            jitter=0.0,
            capacity=capacity,
        )

    monkeypatch.setattr(ProviderAdmissionController, "__init__", fast_backoff)

    def payload(
        request: httpx.Request | httpx2.Request,
    ) -> tuple[int, JsonObject | bytes]:
        token = (
            request.headers["x-api-key"]
            if "x-api-key" in request.headers
            else request.headers["authorization"].removeprefix("Bearer ")
        )
        if request.method == "GET":
            lookups.append(token)
            return 200, {"id": "same-model", "data": []}
        body = decode_object(request.content)
        calls.append((token, body))
        if token != "synthetic-third":
            return failure_status, {
                "error": {
                    "type": "rate_limit_error"
                    if failure_status == 429
                    else "permission_error",
                    "message": "No quota",
                }
            }
        protocol = (
            "messages"
            if request.url.path.endswith("/messages")
            else "responses"
            if request.url.path.endswith("/responses")
            else "chat"
        )
        events = text_events(protocol, "selected key worked")
        raw = (
            "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
            if protocol == "chat"
            else messages_sse(*events)
        )
        return 200, raw

    mock_provider_http(monkeypatch, payload)
    return calls, lookups, failure_status


@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    ("provider", "api_format"),
    [
        ("groq", "openai_chat"),
        ("openai_api", "openai_responses"),
        ("anthropic", "anthropic_messages"),
        (CUSTOM_ID, "openai_chat"),
        (CUSTOM_ID, "openai_responses"),
        (CUSTOM_ID, "anthropic_messages"),
    ],
)
def test_fallback_sequence_uses_each_rows_selected_key(
    upstream: tuple[list[tuple[str, JsonObject]], list[str], int],
    traces: list[TraceFields],
    provider: str,
    api_format: str,
    wire: str,
) -> None:
    calls, lookups, failure_status = upstream
    model = f"{provider}/same-model"
    custom = (
        [
            {
                "provider_id": CUSTOM_ID,
                "display_name": "Gateway",
                "base_url": "https://gateway.example/v1",
                "api_format": api_format,
                "api_keys": KEYS,
            }
        ]
        if provider == CUSTOM_ID
        else []
    )
    settings = settings_from_env(
        {
            "MODEL": model,
            "GROQ_API_KEY": KEYS,
            "OPENAI_API_KEY": KEYS,
            "ANTHROPIC_API_KEY": KEYS,
            "PROVIDER_RATE_LIMIT": 1000,
            "PROVIDER_RATE_WINDOW": 1,
            "FCC_CUSTOM_PROVIDERS": custom,
            "MODEL_FALLBACKS": [
                {"model": model, "reasoning": "off", "api_key_number": 2},
                {"model": model, "reasoning": "off", "api_key_number": 3},
            ],
        }
    )
    body = (
        {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64}
        if wire == "messages"
        else {"input": "hello"}
    )
    app = create_test_app(settings)
    with TestClient(app) as client:
        result = client.post(
            f"/v1/{wire}", json={"model": model, "stream": True, **body}
        )
    assert result.status_code == 200, result.text
    assert "selected key worked" in result.text
    tokens = [token for token, _ in calls]
    assert [
        token
        for index, token in enumerate(tokens)
        if index == 0 or token != tokens[index - 1]
    ] == KEYS
    if failure_status == 429:
        assert tokens == (
            [KEYS[0]] * PROVIDER_MAX_ATTEMPTS_DEFAULT
            + [KEYS[1]] * PROVIDER_MAX_ATTEMPTS_DEFAULT
            + [KEYS[2]]
        )
    assert all(body["model"] == "same-model" for _, body in calls)
    assert all(key not in result.text for key in KEYS)

    if provider == "anthropic":
        assert lookups[-2:] == KEYS[1:]
    for event in ("provider.attempt.started", "provider.attempt.resolved"):
        rows = [row for row in traces if row["event"] == event]
        for kind, sent in (("generation", tokens), ("model_discovery", lookups)):
            slots = [
                row["api_key_number"] for row in rows if row["operation_kind"] == kind
            ]
            assert slots == [KEYS.index(token) + 1 for token in sent]
        logged = json.dumps(rows)
        for key in KEYS:
            assert key not in logged
            assert sha256(key.encode()).hexdigest() not in logged


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/messages",
            {
                "model": "groq/same-model",
                "messages": [{"role": "user", "content": "private prompt"}],
                "max_tokens": 64,
                "stream": True,
            },
        ),
        (
            "/v1/responses",
            {"model": "groq/same-model", "input": "private prompt", "stream": True},
        ),
        (
            "/v1/chat/completions",
            {
                "model": "groq/same-model",
                "messages": [{"role": "user", "content": "private prompt"}],
                "stream": True,
            },
        ),
        (
            "/v1beta/models/groq/same-model:streamGenerateContent?alt=sse",
            {"contents": [{"role": "user", "parts": [{"text": "private prompt"}]}]},
        ),
    ],
    ids=["messages", "responses", "chat", "gemini"],
)
def test_admin_status_names_last_fallback_without_private_values(
    upstream: tuple[list[tuple[str, JsonObject]], list[str], int],
    path: str,
    body: JsonObject,
) -> None:
    model = "groq/same-model"
    app = create_test_app(
        settings_from_env(
            {
                "MODEL": model,
                "GROQ_API_KEY": KEYS,
                "PROVIDER_RATE_LIMIT": 1000,
                "PROVIDER_RATE_WINDOW": 1,
                "MODEL_FALLBACKS": [
                    {"model": model, "api_key_number": 2},
                    {"model": model, "api_key_number": 3},
                ],
            }
        )
    )
    before = time.time()
    with TestClient(app) as client:
        result = client.post(path, json=body)
    assert result.status_code == 200, result.text
    assert "selected key worked" in result.text

    status = response_object(local_admin_client(app).get("/admin/api/status"))
    last = object_payload(status["last_fallback"])
    assert last == {
        "time": last["time"],
        "from": {"model": model, "api_key_number": 2},
        "to": {"model": model, "api_key_number": 3},
        "request_id": result.headers["request-id"],
    }
    recorded = datetime.fromisoformat(string_payload(last["time"]))
    assert recorded.utcoffset() == timedelta(0)
    assert int(before) <= recorded.timestamp() <= time.time()
    for private in (*KEYS, "private prompt", "No quota"):
        assert private not in json.dumps(status)
