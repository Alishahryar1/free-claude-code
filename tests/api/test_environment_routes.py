import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from free_claude_code.application import editor_environment
from tests.api.support import create_test_app
from tests.wire_payload import array_payload, object_payload, response_object


def _client(app: FastAPI) -> TestClient:
    return TestClient(
        app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    )


def test_environment_api_exposes_read_only_inventory_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(editor_environment, "_home", lambda: home)
    monkeypatch.setattr(editor_environment, "_xdg_config", lambda: config)
    monkeypatch.setattr(editor_environment, "_xdg_data", lambda: data)
    monkeypatch.setattr(
        editor_environment, "_vscode_user_roots", lambda: (config / "Code/User",)
    )

    def no_binaries(*_names: str) -> bool:
        return False

    monkeypatch.setattr(editor_environment, "_detect_bin", no_binaries)

    skill = home / ".agents/skills/lint/SKILL.md"
    skill.parent.mkdir(parents=True)
    _ = skill.write_text(
        "---\nname: Lint\ndescription: Check local changes\n---\nprivate body",
        encoding="utf-8",
    )
    config_path = project / ".mcp.json"
    _ = config_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "safe-name": {
                        "command": "/usr/bin/node",
                        "args": ["--secret", "private-argument"],
                        "env": {"TOKEN": "private-token"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    plan = project / "plans/plan.md"
    plan.parent.mkdir()
    _ = plan.write_text("# Plan\nPrivate content", encoding="utf-8")
    session = home / ".claude/projects/project/thread.jsonl"
    session.parent.mkdir(parents=True)
    _ = session.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session_meta",
                        "payload": {"cwd": str(project)},
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "message": {"content": [{"text": "Inspect session"}]},
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    client = _client(create_test_app())
    response = client.get(
        "/admin/api/environment", params={"project_path": str(project)}
    )
    assert response.status_code == 200
    snapshot = response_object(response)
    assert any(
        object_payload(item)["name"] == "Lint"
        for item in array_payload(snapshot["skills"])
    )
    mcp = object_payload(
        next(
            item
            for item in array_payload(snapshot["mcp_servers"])
            if object_payload(item)["name"] == "safe-name"
        )
    )
    assert mcp["command"] == "node"
    assert "private-argument" not in response.text
    assert "private-token" not in response.text
    assert "private body" not in response.text

    histories = client.get(
        "/admin/api/environment/sessions", params={"project_path": str(project)}
    )
    assert histories.status_code == 200
    imported = next(
        item
        for item in array_payload(response_object(histories)["sessions"])
        if object_payload(item)["editor_id"] == "claude_code"
    )
    imported = object_payload(imported)
    detail = client.get(f"/admin/api/environment/sessions/{imported['id']}")
    assert detail.status_code == 200
    detail_body = response_object(detail)
    assert detail_body["content"] is not None
    assert object_payload(array_payload(detail_body["plans"])[0])["name"] == "plan"
    artifact = client.get(
        f"/admin/api/environment/plans/{object_payload(array_payload(snapshot['plans'])[0])['id']}",
        params={"project_path": str(project)},
    )
    assert artifact.status_code == 200
    assert response_object(artifact)["content"] == "# Plan\nPrivate content"


def test_environment_api_rejects_missing_project_directories() -> None:
    client = _client(create_test_app())
    response = client.get(
        "/admin/api/environment", params={"project_path": "/path/that/does/not/exist"}
    )
    assert response.status_code == 400
