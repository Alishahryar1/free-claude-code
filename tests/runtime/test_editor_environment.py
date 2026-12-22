import json
from pathlib import Path

from free_claude_code.runtime import editor_environment as inventory


def _configure_roots(monkeypatch, home: Path, config: Path, data: Path) -> None:
    monkeypatch.setattr(inventory, "_home", lambda: home)
    monkeypatch.setattr(inventory, "_xdg_config", lambda: config)
    monkeypatch.setattr(inventory, "_xdg_data", lambda: data)
    monkeypatch.setattr(
        inventory, "_vscode_user_roots", lambda: (config / "Code/User",)
    )
    monkeypatch.setattr(inventory, "_detect_bin", lambda *_: False)


def test_discovers_local_editor_sessions_and_reads_them_on_demand(
    tmp_path: Path, monkeypatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    claude_path = home / ".claude/projects/repo/session.jsonl"
    claude_path.parent.mkdir(parents=True)
    claude_path.write_text(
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
    codex_path.write_text(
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
    aider_path.write_text("#### aider history\n", encoding="utf-8")

    sessions = inventory.discover_editor_sessions(str(project))
    by_editor = {session["editor_id"]: session for session in sessions}
    assert by_editor["claude_code"]["title"] == "Review this project"
    assert by_editor["codex"]["title"] == "Fix the failing tests"
    assert by_editor["aider"]["read_only"] is True
    assert by_editor["aider"]["can_resume"] is False
    assert (
        inventory.editor_session_by_id(by_editor["aider"]["id"], str(project))[
            "content"
        ]
        == "#### aider history\n"
    )
    assert inventory.editor_session_by_id(by_editor["codex"]["id"])["content"]


def test_inventory_exposes_metadata_without_skill_bodies_or_mcp_secrets(
    tmp_path: Path, monkeypatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    skill = home / ".claude/skills/review/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        "---\nname: Review\ndescription: Check changes safely\n---\n"
        "DO NOT DISPLAY THIS PRIVATE BODY",
        encoding="utf-8",
    )
    claude_config = home / ".claude.json"
    claude_config.parent.mkdir(parents=True, exist_ok=True)
    claude_config.write_text(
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
    (project / ".mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"project-tool": {"url": "https://example.test/mcp"}}}
        ),
        encoding="utf-8",
    )
    plan = project / "plans/implementation.md"
    plan.parent.mkdir()
    plan.write_text("# Implementation\nPrivate plan detail", encoding="utf-8")

    snapshot = inventory.environment_snapshot(str(project))
    serialized = json.dumps(snapshot)
    assert any(item["name"] == "Review" for item in snapshot["skills"])
    assert any(item["name"] == "private-tool" for item in snapshot["mcp_servers"])
    assert any(item["name"] == "project-tool" for item in snapshot["mcp_servers"])
    assert "node" in serialized
    assert "do-not-return-this" not in serialized
    assert "secret-value" not in serialized
    assert "DO NOT DISPLAY THIS PRIVATE BODY" not in serialized
    assert "Private plan detail" not in serialized

    artifact_id = next(item["id"] for item in snapshot["plans"])
    artifact = inventory.read_project_artifact(str(project), artifact_id)
    assert artifact is not None
    assert artifact["content"] == "# Implementation\nPrivate plan detail"


def test_external_session_and_plan_reads_skip_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    home = tmp_path / "home"
    config = tmp_path / "config"
    data = tmp_path / "data"
    project = tmp_path / "repo"
    project.mkdir()
    _configure_roots(monkeypatch, home, config, data)

    external = tmp_path / "private.jsonl"
    external.write_text(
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
