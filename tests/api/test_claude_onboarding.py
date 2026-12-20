import json
from collections.abc import Iterator
from pathlib import Path
from typing import Never
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from free_claude_code.harnesses import claude_integration, claude_onboarding
from free_claude_code.runtime.application import ApplicationRuntime
from tests.api.support import create_test_app, runtime_for_app
from tests.wire_payload import object_payload

ROOT = "/admin/api/integrations/claude-onboarding"
VSCODE = "/admin/api/integrations/claude-vscode"


@pytest.fixture
def onboarding() -> Iterator[tuple[TestClient, ApplicationRuntime, Path]]:
    app = create_test_app()
    with TestClient(
        app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
    ) as client:
        yield client, runtime_for_app(app), claude_onboarding.state_path()


@pytest.mark.asyncio
async def test_passive_status_and_independent_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_test_app()
    runtime = runtime_for_app(app)
    path = claude_onboarding.state_path()
    async with AsyncClient(
        transport=ASGITransport(app), base_url="http://127.0.0.1"
    ) as client:
        mock_wait_for_model_catalog = AsyncMock(
            side_effect=AssertionError("No model discovery needed")
        )
        monkeypatch.setattr(
            runtime.provider_manager,
            "wait_for_model_catalog",
            mock_wait_for_model_catalog,
        )
        refresh = Mock(side_effect=OSError("VS Code unavailable"))
        monkeypatch.setattr(claude_integration, "refresh_connected", refresh)
        assert (await client.post(f"{VSCODE}/refresh")).status_code == 200
        await runtime.integrations.wait_background_tasks()
        refresh.assert_called_once()
        before_update = object_payload(runtime.integrations.snapshot()["claude-vscode"])
        assert before_update["state"] == "failed"
        assert before_update["message"] is not None
        result = await client.get(ROOT)
        assert result.status_code == 200
        assert result.headers["cache-control"] == "no-store"
        assert result.json() == {
            "completed": False,
            "paths": {"claude_state": str(path.resolve())},
        }
        assert not path.exists()
        response = await client.post(f"{ROOT}/complete")
        assert response.status_code == 200
        assert response.json() == {"completed": True, "changed": True}
        assert response.headers["cache-control"] == "no-store"
        assert json.loads(path.read_text())["hasCompletedOnboarding"] is True
        assert not claude_integration.settings_path().exists()
        assert (await client.get(ROOT)).json()["completed"] is True
        before = path.stat().st_mtime_ns
        assert (await client.post(f"{ROOT}/complete")).json() == {
            "completed": True,
            "changed": False,
        }
        assert path.stat().st_mtime_ns == before
        assert runtime.integrations.snapshot()["claude-vscode"] == before_update
        mock_wait_for_model_catalog.assert_not_awaited()


@pytest.mark.parametrize("action", ["", "/complete"])
def test_invalid_onboarding_is_scoped_and_does_not_change_connection(
    onboarding: tuple[TestClient, ApplicationRuntime, Path], action: str
) -> None:
    client, _, path = onboarding
    assert client.post(f"{VSCODE}/connect").status_code == 200
    source = '{"onboarding-secret": invalid}'
    _ = path.write_text(source)
    response = client.request("POST" if action != "" else "GET", ROOT + action)
    assert response.status_code == 400
    assert response.headers["cache-control"] == "no-store"
    assert "onboarding-secret" not in response.text
    assert ".claude.json" in response.json()["detail"]
    assert path.read_text() == source
    assert client.get(VSCODE).json()["connected"] is True


@pytest.mark.parametrize("action", ["", "/complete"])
@pytest.mark.parametrize(
    "headers", [{"Host": "evil.test"}, {"Origin": "https://evil.test"}]
)
def test_loopback_admin_guard(
    onboarding: tuple[TestClient, ApplicationRuntime, Path],
    action: str,
    headers: dict[str, str],
) -> None:
    client, _, path = onboarding
    assert (
        client.request(
            "POST" if action != "" else "GET", ROOT + action, headers=headers
        ).status_code
        == 403
    )
    assert not path.exists()


def test_remote_client_is_rejected(
    onboarding: tuple[TestClient, ApplicationRuntime, Path],
) -> None:
    client, _, path = onboarding
    with TestClient(
        client.app, base_url="http://127.0.0.1", client=("192.0.2.1", 50000)
    ) as remote:
        assert remote.get(ROOT).status_code == 403
        assert remote.post(f"{ROOT}/complete").status_code == 403
    assert not path.exists()


def test_pending_restart_and_shutdown_do_not_write(
    onboarding: tuple[TestClient, ApplicationRuntime, Path],
) -> None:
    client, runtime, path = onboarding
    runtime._pending_fields = ["PORT"]
    assert client.post(f"{ROOT}/complete").status_code == 503
    runtime._pending_fields = []
    runtime.begin_shutdown()
    assert client.post(f"{ROOT}/complete").status_code == 503
    assert not path.exists()


@pytest.mark.parametrize("action", ["", "/complete"])
def test_io_failure_returns_safe_error(
    onboarding: tuple[TestClient, ApplicationRuntime, Path],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    client, _, path = onboarding

    def fail(*args: object) -> Never:
        raise PermissionError("onboarding-secret")

    monkeypatch.setattr(
        claude_onboarding, "complete" if action != "" else "status", fail
    )
    response = client.request("POST" if action != "" else "GET", ROOT + action)
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    assert "onboarding-secret" not in response.text
    assert not path.exists()
