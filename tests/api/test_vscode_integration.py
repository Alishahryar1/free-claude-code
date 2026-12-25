import json
from collections.abc import Iterator
from pathlib import Path
from typing import Never

import pytest
from fastapi.testclient import TestClient

from free_claude_code.config.settings import Settings
from free_claude_code.harnesses import claude_integration, claude_onboarding
from free_claude_code.runtime.application import ApplicationRuntime
from tests.api.support import create_test_app, runtime_for_app
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_payload,
    response_object,
    response_payload,
)

ROOT = "/admin/api/integrations/claude-vscode"


@pytest.fixture
def integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, Path, ApplicationRuntime]]:
    path = tmp_path / "settings.json"
    monkeypatch.setattr(claude_integration, "settings_path", lambda: path)
    monkeypatch.setattr(
        claude_onboarding, "state_path", lambda: tmp_path / ".claude.json"
    )
    app = create_test_app(
        Settings(host="0.0.0.0", port=4321, proxy_auth_token="integration-secret")
    )
    with TestClient(
        app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
    ) as client:
        yield client, path, runtime_for_app(app)


def test_routes_read_actual_file_connect_and_disconnect(
    integration: tuple[TestClient, Path, ApplicationRuntime],
) -> None:
    client, path, _ = integration
    assert response_object(client.get(ROOT))["connected"] is False
    response = client.post(f"{ROOT}/connect")
    assert response.status_code == 200
    assert response_payload(response) == {"connected": True}
    assert response.headers["cache-control"] == "no-store"
    data = decode_object(path.read_text())
    environment = {
        object_payload(entry)["name"]: object_payload(entry)["value"]
        for entry in array_payload(data["claudeCode.environmentVariables"])
    }
    assert environment["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4321"
    assert environment["ANTHROPIC_AUTH_TOKEN"] == "integration-secret"
    assert "integration-secret" not in response.text
    assert response_object(client.get(ROOT))["connected"] is True
    state_path = path.parent / ".claude.json"
    assert decode_object(state_path.read_text())["hasCompletedOnboarding"] is True
    _ = state_path.write_text('{"hasCompletedOnboarding":false}')
    assert response_object(client.get(ROOT))["connected"] is True
    assert response_payload(client.post(f"{ROOT}/connect")) == {"connected": True}
    _ = path.write_text("{}")
    assert response_object(client.get(ROOT))["connected"] is False
    assert response_payload(client.post(f"{ROOT}/disconnect")) == {"connected": False}
    assert decode_object(state_path.read_text())["hasCompletedOnboarding"] is True


@pytest.mark.parametrize(
    "source", [None, '{"hasCompletedOnboarding":false}', "{invalid", "[]"]
)
def test_connection_status_ignores_global_onboarding(
    integration: tuple[TestClient, Path, ApplicationRuntime], source: str | None
) -> None:
    client, path, _ = integration
    assert client.post(f"{ROOT}/connect").status_code == 200
    state_path = path.parent / ".claude.json"
    if source is None:
        state_path.unlink()
    else:
        _ = state_path.write_text(source)
    response = client.get(ROOT)
    assert response.status_code == 200
    assert response.json()["connected"] is True
    if source is None:
        assert not state_path.exists()
    else:
        assert state_path.read_text() == source


@pytest.mark.parametrize("field", ["vscode_settings", "claude_state"])
def test_status_reports_resolved_file_paths_without_creating_files(
    integration: tuple[TestClient, Path, ApplicationRuntime], field: str
) -> None:
    client, path, _ = integration
    state_path = path.parent / ".claude.json"
    result = client.get(ROOT)
    assert result.json()["paths"] == {
        "vscode_settings": str(path.resolve()),
        "claude_state": str(state_path.resolve()),
    }
    assert result.headers["cache-control"] == "no-store"
    assert not path.exists()
    assert not state_path.exists()
    link = path if field == "vscode_settings" else state_path
    target = path.parent / "actual-settings.json"
    _ = target.write_text("{}")
    try:
        link.symlink_to(target.name)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation requires Developer Mode or privilege")
        raise
    expected = target.resolve() if field == "vscode_settings" else state_path.absolute()
    assert client.get(ROOT).json()["paths"][field] == str(expected)


@pytest.mark.parametrize("action", ["", "/connect", "/disconnect"])
@pytest.mark.parametrize("target", ["settings", "state"])
def test_invalid_file_returns_safe_uncached_error(
    integration: tuple[TestClient, Path, ApplicationRuntime], action: str, target: str
) -> None:
    client, path, _ = integration
    source = '{"integration-secret": malformed}'
    if target == "state":
        path = path.parent / ".claude.json"
    _ = path.write_text(source)
    response = client.request("GET" if action == "" else "POST", ROOT + action)
    expected_error = target == "settings" or action == "/connect"
    assert response.status_code == (400 if expected_error else 200)
    assert response.headers["cache-control"] == "no-store"
    assert "integration-secret" not in response.text
    if expected_error:
        assert response.json()["detail"]
    assert path.read_text() == source


@pytest.mark.parametrize("action", ["", "/connect", "/disconnect", "/refresh"])
@pytest.mark.parametrize(
    "headers", [{"Host": "evil.test"}, {"Origin": "https://evil.test"}]
)
def test_local_admin_security_applies(
    integration: tuple[TestClient, Path, ApplicationRuntime],
    action: str,
    headers: dict[str, str],
) -> None:
    client, path, _ = integration
    response = client.request(
        "GET" if action == "" else "POST", ROOT + action, headers=headers
    )
    assert response.status_code == 403
    assert not path.exists()


def test_remote_client_is_rejected(
    integration: tuple[TestClient, Path, ApplicationRuntime],
) -> None:
    client, path, _ = integration
    with TestClient(
        client.app, base_url="http://127.0.0.1", client=("192.0.2.1", 50000)
    ) as remote:
        assert remote.post(f"{ROOT}/connect").status_code == 403
    assert not path.exists()


def test_io_failure_returns_safe_error(
    integration: tuple[TestClient, Path, ApplicationRuntime],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _ = integration

    def fail(*args: object) -> Never:
        raise PermissionError("integration-secret")

    monkeypatch.setattr(claude_integration, "configure", fail)
    response = client.post(f"{ROOT}/connect")
    assert response.status_code == 503
    assert "integration-secret" not in response.text


@pytest.mark.parametrize("failed_file", ["state", "settings"])
def test_connect_partial_write_is_retryable(
    integration: tuple[TestClient, Path, ApplicationRuntime],
    monkeypatch: pytest.MonkeyPatch,
    failed_file: str,
) -> None:
    client, path, _ = integration
    state = claude_onboarding.state_path()
    _ = path.write_text('{"keep":true}')
    original_replace = Path.replace

    def fail(self: Path, target: Path) -> Path:
        if target == (state if failed_file == "state" else path):
            raise PermissionError("denied")
        return original_replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        assert client.post(f"{ROOT}/connect").status_code == 503
    assert path.read_text() == '{"keep":true}'
    assert client.get(ROOT).json()["connected"] is False
    if failed_file == "state":
        assert not state.exists()
    else:
        assert json.loads(state.read_text())["hasCompletedOnboarding"] is True
    assert client.post(f"{ROOT}/connect").json() == {"connected": True}


def test_invalid_vscode_preflight_does_not_complete_onboarding(
    integration: tuple[TestClient, Path, ApplicationRuntime],
) -> None:
    client, path, _ = integration
    _ = path.write_text('{"claudeCode.environmentVariables":{}}')
    state = claude_onboarding.state_path()
    _ = state.write_text('{"hasCompletedOnboarding":false}')
    assert client.post(f"{ROOT}/connect").status_code == 400
    assert state.read_text() == '{"hasCompletedOnboarding":false}'


def test_invalid_vscode_environment_shape_reports_the_setting(
    integration: tuple[TestClient, Path, ApplicationRuntime],
) -> None:
    client, path, _ = integration
    source = '{"claudeCode.environmentVariables": {}}'
    _ = path.write_text(source)
    response = client.post(f"{ROOT}/connect")
    assert response.status_code == 400
    assert "claudeCode.environmentVariables" in response.json()["detail"]
    assert "array" in response.json()["detail"]
    assert path.read_text() == source


def test_invalid_vscode_environment_entry_reports_string_fields(
    integration: tuple[TestClient, Path, ApplicationRuntime],
) -> None:
    client, path, _ = integration
    source = '{"claudeCode.environmentVariables": [{"name":"A","value":true}]}'
    _ = path.write_text(source)
    response = client.post(f"{ROOT}/connect")
    assert response.status_code == 400
    assert "string" in response.json()["detail"]
    assert path.read_text() == source


def test_invalid_vscode_settings_with_surrogate_returns_400(
    integration: tuple[TestClient, Path, ApplicationRuntime],
) -> None:
    client, path, _ = integration
    source = '{\n  // duplicate\n  "a\\ud800": 1,\n  "a\\ud800": 2\n}'
    _ = path.write_text(source)
    response = client.post(f"{ROOT}/connect")
    assert response.status_code == 400
    assert "Duplicate key" in response.json()["detail"]
    assert "\ud800" not in response.text
    assert path.read_text() == source


def test_connection_status_does_not_resolve_global_state(
    integration: tuple[TestClient, Path, ApplicationRuntime],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _ = integration
    assert client.post(f"{ROOT}/connect").status_code == 200
    state = claude_onboarding.state_path()
    resolve = Path.resolve

    def fail_global(self: Path, *, strict: bool = False) -> Path:
        if self == state:
            raise OSError("global state is inaccessible")
        return resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fail_global)
    response = client.get(ROOT)
    assert response.status_code == 200
    assert response.json()["connected"] is True
    assert response.json()["paths"]["claude_state"] == str(state.absolute())


def test_pending_restart_and_shutdown_do_not_write(
    integration: tuple[TestClient, Path, ApplicationRuntime],
) -> None:
    client, path, runtime = integration
    runtime._pending_fields = ["PORT"]
    assert client.post(f"{ROOT}/connect").status_code == 503
    assert client.post(f"{ROOT}/refresh").status_code == 503
    runtime._pending_fields = []
    runtime.begin_shutdown()
    assert client.post(f"{ROOT}/connect").status_code == 503
    assert client.post(f"{ROOT}/refresh").status_code == 503
    assert not path.exists()
