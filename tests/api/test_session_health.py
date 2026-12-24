from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from free_claude_code.api.session_health import SessionHealthRegistry
from tests.api.support import create_test_app
from tests.wire_payload import array_payload, object_payload, response_object


def _client(app: FastAPI) -> TestClient:
    return TestClient(
        app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    )


def test_registry_tracks_routes_errors_and_expired_launches() -> None:
    clock_value = [1_000.0]

    def clock() -> float:
        return clock_value[0]

    registry = SessionHealthRegistry(clock=clock, heartbeat_ttl=45)

    registry.heartbeat("tmux:%7", "Claude Code")
    registry.begin_request("tmux:%7", "req_1")
    registry.update_route("tmux:%7", "req_1", "groq", "llama-4")
    active = object_payload(array_payload(registry.snapshot()["sessions"])[0])
    assert active["status"] == "waiting_upstream"
    assert active["models"] == ["groq/llama-4"]

    registry.finish_request(
        "tmux:%7",
        "req_1",
        result="failure",
        failure_reason="rate_limit",
    )
    failed = object_payload(array_payload(registry.snapshot()["sessions"])[0])
    assert failed["requests"] == 1
    assert failed["errors"] == 1
    assert failed["health"] == "degraded"
    assert failed["model"] == "groq/llama-4"

    clock_value[0] += 46
    assert registry.snapshot()["sessions"] == []


def test_session_health_api_tracks_generation_failures_and_heartbeats() -> None:
    app = create_test_app()
    client = _client(app)
    headers = {"x-fcc-launch-id": "tmux:%12"}

    page = client.get("/admin/session-health")
    assert page.status_code == 200
    assert 'id="view-session-health"' in page.text

    heartbeat = client.post(
        "/admin/api/session-health/heartbeat",
        headers=headers,
        json={"client": "Claude Code"},
    )
    assert heartbeat.status_code == 200
    assert heartbeat.headers["cache-control"] == "no-store"

    response = client.post("/v1/messages", headers=headers, json={})
    assert response.status_code == 422

    health = client.get("/admin/api/session-health")
    assert health.status_code == 200
    assert health.headers["cache-control"] == "no-store"
    body = response_object(health)
    assert body["totals"] == {"sessions": 1, "requests": 1, "errors": 1}
    session = object_payload(array_payload(body["sessions"])[0])
    assert session["client"] == "Claude Code"
    assert session["health"] == "degraded"
    assert session["errors"] == 1

    closed = client.delete("/admin/api/session-health/heartbeat", headers=headers)
    assert closed.status_code == 200
    assert response_object(client.get("/admin/api/session-health"))["sessions"] == []


def test_session_health_requires_valid_launch_id_and_loopback() -> None:
    app = create_test_app()
    client = _client(app)

    invalid = client.post(
        "/admin/api/session-health/heartbeat",
        headers={"x-fcc-launch-id": "contains spaces"},
        json={"client": "Claude Code"},
    )
    assert invalid.status_code == 400

    remote = TestClient(app, client=("203.0.113.10", 50000))
    assert remote.get("/admin/api/session-health").status_code == 403
