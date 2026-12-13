from collections.abc import Callable
from dataclasses import replace
from typing import Protocol
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from free_claude_code.api import admin_routes
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from tests.api.support import create_test_app, runtime_for_app
from tests.wire_payload import response_object


class LocalProbe(Protocol):
    def __call__(
        self,
        handler: Callable[[httpx.Request], httpx.Response],
        provider_id: str = "lmstudio",
    ) -> tuple[httpx.Response, list[httpx.Request]]: ...


@pytest.fixture
def local_probe(monkeypatch: pytest.MonkeyPatch):
    requests: list[httpx.Request] = []
    async_client = httpx.AsyncClient
    clock = iter((10.0, 10.0125))
    monkeypatch.setattr(admin_routes, "perf_counter", lambda: next(clock))

    def probe(
        handler: Callable[[httpx.Request], httpx.Response],
        provider_id: str = "lmstudio",
    ):
        def reply(request: httpx.Request):
            requests.append(request)
            return handler(request)

        def client(*, timeout: float):
            return async_client(timeout=timeout, transport=httpx.MockTransport(reply))

        monkeypatch.setattr(admin_routes.httpx, "AsyncClient", client)
        app = create_test_app()
        response = TestClient(
            app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
        ).get(f"/admin/api/providers/{provider_id}/local-status")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        return response, requests

    return probe


@pytest.mark.parametrize(
    ("provider_id", "env_key", "provider_url", "api_base"),
    (
        (
            "lmstudio",
            "LM_STUDIO_BASE_URL",
            "http://127.0.0.1:1234/v1/",
            "http://127.0.0.1:1234/v1",
        ),
        (
            "llamacpp",
            "LLAMACPP_BASE_URL",
            "http://127.0.0.1:8080",
            "http://127.0.0.1:8080/v1",
        ),
        (
            "ollama",
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434",
            "http://127.0.0.1:11434/v1",
        ),
        (
            "ollama",
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/v1",
        ),
    ),
)
def test_local_probe_requests_the_endpoint_model_discovery_uses(
    monkeypatch: pytest.MonkeyPatch,
    local_probe: LocalProbe,
    provider_id: str,
    env_key: str,
    provider_url: str,
    api_base: str,
) -> None:
    monkeypatch.setenv(env_key, provider_url)

    def callback(_: object):
        return httpx.Response(200)

    response, requests = local_probe(callback, provider_id)

    assert [(request.method, str(request.url)) for request in requests] == [
        ("GET", f"{api_base}/models")
    ]
    assert response.json() == {
        "provider_id": provider_id,
        "status": "reachable",
        "label": "Reachable",
        "base_url": api_base,
        "status_code": 200,
        "probe_path": "/models",
        "latency_ms": pytest.approx(12.5),
        "error_type": None,
    }


@pytest.mark.parametrize(
    ("append_v1", "path"), [(False, "/custom/models"), (True, "/custom/v1/models")]
)
def test_local_probe_uses_the_catalog_url_rule(
    monkeypatch: pytest.MonkeyPatch, local_probe: LocalProbe, append_v1: bool, path: str
) -> None:
    provider = replace(
        PROVIDER_CATALOG["lmstudio"],
        provider_id="another_local",
        append_v1=append_v1,
    )
    monkeypatch.setitem(PROVIDER_CATALOG, provider.provider_id, provider)
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:9123/custom")

    _, requests = local_probe(lambda _: httpx.Response(200), provider.provider_id)

    assert [str(request.url) for request in requests] == [
        f"http://127.0.0.1:9123{path}"
    ]


@pytest.mark.parametrize("status_code", (200, 204, 302, 401, 404, 429, 503))
def test_local_probe_preserves_http_status_without_returning_response_content(
    local_probe: LocalProbe, status_code: int
) -> None:
    private = "private-response-credential-marker"

    def callback(_: object):
        return httpx.Response(
            status_code, text=private, headers={"x-private-token": private}
        )

    response, requests = local_probe(callback)

    assert len(requests) == 1
    payload = response_object(response)
    reachable = 200 <= status_code < 300
    assert payload["status"] == ("reachable" if reachable else "offline")
    assert payload["label"] == ("Reachable" if reachable else "Offline")
    assert payload["status_code"] == status_code
    assert payload["error_type"] == (None if reachable else "http_error")
    assert payload["probe_path"] == "/models"
    assert payload["latency_ms"] == pytest.approx(12.5)
    assert private not in response.text


@pytest.mark.parametrize(
    ("failure", "error_type"),
    (
        (httpx.ReadTimeout, "timeout"),
        (httpx.ConnectError, "connection_error"),
        (httpx.ProxyError, "connection_error"),
        (httpx.InvalidURL, "invalid_url"),
        (httpx.UnsupportedProtocol, "invalid_url"),
        (httpx.ReadError, "transport_error"),
        (RuntimeError, "unexpected_error"),
    ),
)
def test_local_probe_returns_safe_failure_categories(
    local_probe: LocalProbe, failure: type[Exception], error_type: str
) -> None:
    private = "CREDENTIAL[unrecognized-format-987654321]"

    def fail(_request):
        raise failure(f"Request failed with {private}")

    response, requests = local_probe(fail)

    assert len(requests) == 1
    payload = response_object(response)
    assert payload["status"] == "offline"
    assert payload["label"] == "Offline"
    assert payload["error_type"] == error_type
    assert payload["probe_path"] == "/models"
    assert payload["latency_ms"] == pytest.approx(12.5)
    assert payload["message"]
    assert private not in response.text
    assert failure.__name__ not in response.text


@pytest.mark.parametrize("provider_url", (None, "", " \t "))
def test_missing_local_url_has_no_network_probe_or_elapsed_time(
    provider_url: str | None,
) -> None:
    app = create_test_app()
    runtime = runtime_for_app(app)
    with (
        patch.object(runtime, "local_api_base", return_value=provider_url),
        patch.object(admin_routes.httpx, "AsyncClient") as client,
        patch.object(admin_routes, "perf_counter") as clock,
    ):
        response = TestClient(
            app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
        ).get("/admin/api/providers/lmstudio/local-status")

    assert response.status_code == 200
    assert response.json() == {
        "provider_id": "lmstudio",
        "status": "missing_url",
        "label": "Missing URL",
        "base_url": provider_url or "",
        "probe_path": "/models",
        "latency_ms": None,
        "error_type": None,
    }
    client.assert_not_called()
    clock.assert_not_called()


def test_local_probe_uses_configured_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
    monkeypatch.setenv("LOCAL_PROBE_TIMEOUT", "3.25")
    captured: list[float] = []
    real_client = httpx.AsyncClient

    def client(*, timeout: float):
        captured.append(timeout)
        return real_client(
            timeout=timeout,
            transport=httpx.MockTransport(lambda _request: httpx.Response(200)),
        )

    monkeypatch.setattr(admin_routes.httpx, "AsyncClient", client)
    app = create_test_app()
    response = TestClient(
        app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
    ).get("/admin/api/providers/lmstudio/local-status")

    assert response.status_code == 200
    assert captured == [3.25]


def test_remote_admin_cannot_trigger_a_local_provider_probe() -> None:
    with patch.object(admin_routes.httpx, "AsyncClient") as client:
        response = TestClient(
            create_test_app(),
            base_url="http://127.0.0.1",
            client=("203.0.113.10", 50000),
        ).get("/admin/api/providers/lmstudio/local-status")

    assert response.status_code == 403
    client.assert_not_called()
