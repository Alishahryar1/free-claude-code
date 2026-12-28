import json
from pathlib import Path

import pytest

from free_claude_code.application import editor_environment as inventory


def _no_binary(*names: str) -> bool:
    return False


def _configure_roots(
    monkeypatch: pytest.MonkeyPatch, home: Path, config: Path, data: Path
) -> None:
    monkeypatch.setattr(inventory, "_home", lambda: home)
    monkeypatch.setattr(inventory, "_xdg_config", lambda: config)
    monkeypatch.setattr(inventory, "_xdg_data", lambda: data)
    monkeypatch.setattr(
        inventory, "_vscode_user_roots", lambda: (config / "Code/User",)
    )
    monkeypatch.setattr(inventory, "_detect_bin", _no_binary)


def test_discovers_local_editor_sessions_and_reads_them_on_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    claude_path = home / ".claude/projects/repo/session.jsonl"
    claude_path.parent.mkdir(parents=True)
    _ = claude_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session_meta",
                        "payload": {"id": "claude-thread", "cwd": str(project)},
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "message": {"content": [{"text": "Review this project"}]},
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    codex_path = home / ".codex/sessions/2026/12/rollout.jsonl"
    codex_path.parent.mkdir(parents=True)
    _ = codex_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session_meta",
                        "payload": {"id": "codex-thread", "cwd": str(project)},
                    }
                ),
                json.dumps(
                    {
                        "type": "event_msg",
                        "payload": {
                            "type": "user_message",
                            "message": "Fix the failing tests",
                        },
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    aider_path = project / ".aider.chat.history.md"
    _ = aider_path.write_text("#### aider history\n", encoding="utf-8")

    sessions = inventory.discover_editor_sessions(str(project))
    by_editor = {session["editor_id"]: session for session in sessions}
    assert by_editor["claude_code"]["title"] == "Review this project"
    assert by_editor["codex"]["title"] == "Fix the failing tests"
    assert by_editor["aider"]["read_only"] is True
    assert by_editor["aider"]["can_resume"] is False
    aider_id = by_editor["aider"]["id"]
    assert isinstance(aider_id, str)
    aider_session = inventory.editor_session_by_id(aider_id, str(project))
    assert aider_session is not None
    assert aider_session["content"] == "#### aider history\n"
    codex_id = by_editor["codex"]["id"]
    assert isinstance(codex_id, str)
    codex_session = inventory.editor_session_by_id(codex_id)
    assert codex_session is not None
    assert isinstance(codex_session["content"], str)
    assert codex_session["content"] != ""


def test_inventory_exposes_metadata_without_skill_bodies_or_mcp_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    skill = home / ".claude/skills/review/SKILL.md"
    skill.parent.mkdir(parents=True)
    _ = skill.write_text(
        "---\nname: Review\ndescription: Check changes safely\n---\n"
        "DO NOT DISPLAY THIS PRIVATE BODY",
        encoding="utf-8",
    )
    claude_config = home / ".claude.json"
    claude_config.parent.mkdir(parents=True, exist_ok=True)
    _ = claude_config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "private-tool": {
                        "command": "/usr/bin/node",
                        "args": ["--token", "do-not-return-this"],
                        "env": {"TOKEN": "secret-value"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    _ = (project / ".mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"project-tool": {"url": "https://example.test/mcp"}}}
        ),
        encoding="utf-8",
    )
    vscode_mcp = project / ".vscode/mcp.json"
    vscode_mcp.parent.mkdir()
    _ = vscode_mcp.write_text(
        json.dumps({"servers": {"vscode-tool": {"url": "https://example.test/mcp"}}}),
        encoding="utf-8",
    )
    plan = project / "plans/implementation.md"
    plan.parent.mkdir()
    _ = plan.write_text("# Implementation\nPrivate plan detail", encoding="utf-8")

    snapshot = inventory.environment_snapshot(str(project))
    serialized = json.dumps(snapshot)
    skills = snapshot.get("skills")
    assert isinstance(skills, list)
    assert any(
        isinstance(item, dict) and item.get("name") == "Review" for item in skills
    )
    mcp_servers = snapshot.get("mcp_servers")
    assert isinstance(mcp_servers, list)
    assert any(
        isinstance(item, dict) and item.get("name") == "private-tool"
        for item in mcp_servers
    )
    assert any(
        isinstance(item, dict) and item.get("name") == "project-tool"
        for item in mcp_servers
    )
    assert any(
        isinstance(item, dict) and item.get("name") == "vscode-tool"
        for item in mcp_servers
    )
    assert "node" in serialized
    assert "do-not-return-this" not in serialized
    assert "secret-value" not in serialized
    assert "DO NOT DISPLAY THIS PRIVATE BODY" not in serialized
    assert "Private plan detail" not in serialized

    plans = snapshot.get("plans")
    assert isinstance(plans, list)
    plan_metadata = next(
        item
        for item in plans
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    )
    artifact_id = plan_metadata["id"]
    assert isinstance(artifact_id, str)
    artifact = inventory.read_project_artifact(str(project), artifact_id)
    assert artifact is not None
    assert artifact["content"] == "# Implementation\nPrivate plan detail"


def test_external_session_and_plan_reads_skip_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    external = tmp_path / "private.jsonl"
    _ = external.write_text(
        json.dumps({"type": "user", "message": "linked secret"}),
        encoding="utf-8",
    )
    claude_root = home / ".claude/projects/repo"
    claude_root.mkdir(parents=True)
    linked_session = claude_root / "session.jsonl"
    linked_session.symlink_to(external)
    plan = project / "plans"
    plan.mkdir()
    linked_plan = plan / "external.md"
    linked_plan.symlink_to(external)

    assert inventory.discover_editor_sessions(str(project)) == []
    assert inventory.environment_snapshot(str(project))["plans"] == []


def test_claude_session_uses_cwd_from_transcript_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    transcript = home / ".claude/projects/session.jsonl"
    transcript.parent.mkdir(parents=True)
    _ = transcript.write_text(
        json.dumps(
            {
                "type": "user",
                "cwd": str(project),
                "message": {"content": [{"text": "Continue work"}]},
            }
        ),
        encoding="utf-8",
    )

    sessions = inventory.discover_editor_sessions()
    assert len(sessions) == 1
    assert sessions[0]["cwd"] == str(project)


def test_vscode_workspace_file_uri_decodes_spaces_and_windows_drives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    workspace_storage = config / "Code/User/workspaceStorage/workspace-hash"
    chat_path = workspace_storage / "chatSessions/chat.json"
    chat_path.parent.mkdir(parents=True)
    workspace_file = workspace_storage / "workspace.json"

    _ = workspace_file.write_text(
        json.dumps({"folder": "file:///home/example/my%20project"}),
        encoding="utf-8",
    )
    _ = chat_path.write_text(json.dumps({"title": "Spaces"}), encoding="utf-8")
    sessions = inventory.discover_editor_sessions()
    assert sessions[0]["cwd"] == "/home/example/my project"

    _ = workspace_file.write_text(
        json.dumps({"folder": "file:///C%3A/Users/A%20Name/repo"}),
        encoding="utf-8",
    )
    sessions = inventory.discover_editor_sessions()
    assert sessions[0]["cwd"] == "C:/Users/A Name/repo"


def test_vscode_chat_scan_ignores_unrelated_workspace_storage_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    storage = config / "Code/User/workspaceStorage"
    storage.mkdir(parents=True)
    for index in range(400):
        _ = (storage / f"unrelated-{index}.json").write_text("{}", encoding="utf-8")
    workspace = storage / "workspace-hash"
    chat_path = workspace / "chatSessions/chat.json"
    chat_path.parent.mkdir(parents=True)
    _ = (workspace / "workspace.json").write_text(
        json.dumps({"folder": project.as_uri()}), encoding="utf-8"
    )
    _ = chat_path.write_text(json.dumps({"title": "Keep this chat"}), encoding="utf-8")

    sessions = inventory.discover_editor_sessions()
    assert len(sessions) == 1
    assert sessions[0]["title"] == "Keep this chat"


def test_large_claude_and_codex_sessions_are_discovered_but_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    for editor_root, session_name in (
        (home / ".claude/projects", "claude.jsonl"),
        (home / ".codex/sessions", "codex.jsonl"),
    ):
        transcript = editor_root / session_name
        transcript.parent.mkdir(parents=True)
        lines = [
            json.dumps(
                {
                    "type": "session_meta",
                    "payload": {"id": session_name, "cwd": str(project)},
                }
            ),
            json.dumps({"type": "user", "message": "Large session"}),
        ]
        lines.extend(json.dumps({"padding": "x" * 65_000}) for _ in range(34))
        _ = transcript.write_text("\n".join(lines), encoding="utf-8")
        assert transcript.stat().st_size > 2 * 1024 * 1024

    sessions = inventory.discover_editor_sessions()
    by_editor = {session["editor_id"]: session for session in sessions}
    assert set(by_editor) == {"claude_code", "codex"}
    for editor_id in ("claude_code", "codex"):
        session_id = by_editor[editor_id].get("id")
        assert isinstance(session_id, str)
        detail = inventory.editor_session_by_id(session_id)
        assert detail is not None
        assert detail["content"] is None
        message = detail.get("message")
        assert isinstance(message, str)
        assert "too large" in message
