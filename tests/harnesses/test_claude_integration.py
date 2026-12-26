import json
from pathlib import Path
from typing import Never

import pytest

from free_claude_code.core.json_types import JsonObject, load_json_value
from free_claude_code.harnesses import claude_integration
from free_claude_code.harnesses.claude_integration import settings_path
from tests.wire_payload import decode_object, object_array, object_payload

URL = "http://127.0.0.1:8000"
TOKEN = "test-integration-token"
ENV = "claudeCode.environmentVariables"
LOGIN = "claudeCode.disableLoginPrompt"


def operate(path: Path, connected: bool | None = None) -> JsonObject:
    result = claude_integration.configure(path, URL, TOKEN, connected)
    return {"connected": result["connected"]}


def test_vscode_operations_preserve_global_state(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    state_path = tmp_path / ".claude.json"
    _ = state_path.write_text('{"theme":"dark","hasCompletedOnboarding":false}')
    assert operate(path, True) == {"connected": True}
    saved = state_path.read_bytes()
    modified = state_path.stat().st_mtime_ns
    assert operate(path) == {"connected": True}
    assert operate(path, True) == {"connected": True}
    assert state_path.stat().st_mtime_ns == modified
    assert operate(path, False) == {"connected": False}
    assert state_path.read_bytes() == saved


@pytest.mark.parametrize("flag", [None, False, 1, "true"])
def test_connection_is_independent_of_onboarding(
    tmp_path: Path, flag: bool | int | str | None
) -> None:
    path = tmp_path / "settings.json"
    state_path = tmp_path / ".claude.json"
    assert operate(path, True) == {"connected": True}
    _ = state_path.write_text(json.dumps({"hasCompletedOnboarding": flag}))
    assert operate(path) == {"connected": True}
    assert operate(path, True) == {"connected": True}
    assert json.loads(state_path.read_text())["hasCompletedOnboarding"] == flag
    assert operate(path) == {"connected": True}


def test_vscode_operations_do_not_create_global_state(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    state_path = tmp_path / ".claude.json"
    assert operate(path, True) == {"connected": True}
    assert operate(path) == {"connected": True}
    assert not state_path.exists()
    assert operate(path, False) == {"connected": False}
    assert not state_path.exists()
    assert operate(path, True) == {"connected": True}
    assert not state_path.exists()


@pytest.mark.parametrize("source", ["{invalid", "[]", '{"a":1,"a":2}', '{"a":NaN}'])
def test_invalid_global_state_does_not_affect_vscode(
    tmp_path: Path, source: str
) -> None:
    path = tmp_path / "settings.json"
    state_path = tmp_path / ".claude.json"
    assert operate(path, True) == {"connected": True}
    settings_before = path.read_bytes()
    _ = state_path.write_text(source)
    for action in (None, True):
        assert operate(path, action) == {"connected": True}
        assert path.read_bytes() == settings_before
        assert state_path.read_text() == source
    assert operate(path, False) == {"connected": False}
    assert json.loads(path.read_text()) == {}
    assert state_path.read_text() == source


def test_invalid_vscode_settings_do_not_update_onboarding(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    state_path = tmp_path / ".claude.json"
    _ = path.write_text('{"claudeCode.environmentVariables":{}}')
    _ = state_path.write_text('{"hasCompletedOnboarding":false}')
    with pytest.raises(ValueError):
        _ = operate(path, True)
    assert state_path.read_text() == '{"hasCompletedOnboarding":false}'


def test_invalid_environment_shape_names_the_setting(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    _ = path.write_text('{"claudeCode.environmentVariables": {}}')
    with pytest.raises(
        ValueError, match=r"claudeCode\.environmentVariables must be an array"
    ):
        _ = operate(path, True)


@pytest.mark.parametrize("entry", ['{"name":"A","value":true}', "42", '"A"'])
def test_invalid_environment_entry_shape_names_the_problem(
    tmp_path: Path, entry: str
) -> None:
    path = tmp_path / "settings.json"
    _ = path.write_text('{"claudeCode.environmentVariables": [' + entry + "]}")
    with pytest.raises(ValueError, match=r"string name and string value fields"):
        _ = operate(path, True)


def test_connect_merges_jsonc_and_disconnect_preserves_unrelated_values(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    _ = path.write_text(
        """{
      // User accepts losing this comment.
      "editor.fontSize": 16,
      "claudeCode.environmentVariables": [
        {"name": "KEEP", "value": "yes"},
        {"name": "ANTHROPIC_AUTH_TOKEN", "value": "old", "extra": "keep"},
        {"name": "CLAUDE_CODE_DISABLE_ADVISOR_TOOL", "value": "0"},
        {"name": "CLAUDE_CODE_AUTO_MODE_SERVER", "value": "0"},
        {"name": "CLAUDE_CODE_MAX_RETRIES", "value": "10"},
        {"name": "CLAUDE_CODE_RETRY_WATCHDOG", "value": "1"},
        {"name": "CLAUDE_CODE_NONSTREAMING_TIMEOUT_RETRIES", "value": "2"},
        {"name": "API_TIMEOUT_MS", "value": "1000"},
        {"name": "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST", "value": "1"},
      ],
    }""",
        encoding="utf-8",
    )
    assert operate(path, True) == {"connected": True}
    saved = decode_object(path.read_text(encoding="utf-8"))
    assert saved["editor.fontSize"] == 16
    entries = {
        object_payload(entry)["name"]: entry for entry in object_array(saved[ENV])
    }
    assert set(entries) == {
        "KEEP",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY",
        "CLAUDE_CODE_DISABLE_ADVISOR_TOOL",
        "CLAUDE_CODE_AUTO_MODE_SERVER",
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
        "CLAUDE_ENABLE_STREAM_WATCHDOG",
        "CLAUDE_ENABLE_BYTE_WATCHDOG",
        "API_FORCE_IDLE_TIMEOUT",
        "CLAUDE_CODE_MAX_RETRIES",
        "CLAUDE_CODE_RETRY_WATCHDOG",
        "CLAUDE_CODE_NONSTREAMING_TIMEOUT_RETRIES",
        "API_TIMEOUT_MS",
        "DISABLE_FEEDBACK_COMMAND",
        "DISABLE_ERROR_REPORTING",
    }
    assert entries["ANTHROPIC_AUTH_TOKEN"] == {
        "name": "ANTHROPIC_AUTH_TOKEN",
        "value": TOKEN,
        "extra": "keep",
    }
    assert (
        object_payload(entries["CLAUDE_CODE_AUTO_COMPACT_WINDOW"])["value"] == "190000"
    )
    assert object_payload(entries["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"])["value"] == "1"
    assert object_payload(entries["CLAUDE_CODE_AUTO_MODE_SERVER"])["value"] == "1"
    for name in (
        "CLAUDE_ENABLE_STREAM_WATCHDOG",
        "CLAUDE_ENABLE_BYTE_WATCHDOG",
        "API_FORCE_IDLE_TIMEOUT",
    ):
        assert object_payload(entries[name])["value"] == "0"
    assert object_payload(entries["CLAUDE_CODE_MAX_RETRIES"])["value"] == "10"
    assert object_payload(entries["CLAUDE_CODE_RETRY_WATCHDOG"])["value"] == "1"
    assert (
        object_payload(entries["CLAUDE_CODE_NONSTREAMING_TIMEOUT_RETRIES"])["value"]
        == "2"
    )
    assert object_payload(entries["API_TIMEOUT_MS"])["value"] == "2147483647"
    assert "//" not in path.read_text().replace("http://", "")
    assert operate(path, False) == {"connected": False}
    assert load_json_value(path.read_text()) == {
        "editor.fontSize": 16,
        ENV: [
            {"name": "KEEP", "value": "yes"},
            {"name": "CLAUDE_CODE_MAX_RETRIES", "value": "10"},
            {"name": "CLAUDE_CODE_RETRY_WATCHDOG", "value": "1"},
            {"name": "CLAUDE_CODE_NONSTREAMING_TIMEOUT_RETRIES", "value": "2"},
        ],
    }


def test_missing_file_and_idempotent_operations(tmp_path: Path) -> None:
    path = tmp_path / "Code" / "User" / "settings.json"
    assert operate(path) == {"connected": False}
    assert operate(path, False) == {"connected": False}
    assert not path.parent.exists()
    assert operate(path, True) == {"connected": True}
    before = path.stat().st_mtime_ns
    assert operate(path, True) == {"connected": True}
    assert path.stat().st_mtime_ns == before
    assert operate(path, False) == {"connected": False}
    assert json.loads(path.read_text()) == {}
    before = path.stat().st_mtime_ns
    assert operate(path, False) == {"connected": False}
    assert path.stat().st_mtime_ns == before


@pytest.mark.parametrize("connected", [True, False])
def test_escaped_unicode_survives_connect_and_disconnect(
    tmp_path: Path, connected: bool
) -> None:
    path = tmp_path / "settings.json"
    data: JsonObject = {"keep": "\U0001f600"}
    if not connected:
        assert operate(path, True) == {"connected": True}
        data.update(decode_object(path.read_text(encoding="utf-8")))
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    assert operate(path, connected) == {"connected": connected}
    assert decode_object(path.read_text(encoding="utf-8"))["keep"] == "\U0001f600"


@pytest.mark.parametrize("connected", [True, False])
@pytest.mark.parametrize("target_exists", [True, False])
def test_settings_symlink_is_preserved(
    tmp_path: Path, connected: bool, target_exists: bool
) -> None:
    target = tmp_path / "dotfiles" / "settings.json"
    link = tmp_path / "settings.json"
    if target_exists:
        target.parent.mkdir()
        _ = target.write_text('{"keep": true}')
        if not connected:
            assert operate(target, True) == {"connected": True}
    try:
        link.symlink_to(Path("dotfiles/settings.json"))
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation requires Developer Mode or privilege")
        raise
    assert operate(link, connected) == {"connected": connected}
    assert link.is_symlink()
    if connected or target_exists:
        assert target.is_file()
        saved = decode_object(target.read_text())
        assert saved.get(LOGIN, False) is connected
        if target_exists:
            assert saved["keep"] is True
    else:
        assert not target.exists()


@pytest.mark.parametrize("url", ["http://localhost:8000/", URL, "http://[::1]:8000"])
def test_manual_setup_only_requires_connection_fields(tmp_path: Path, url: str) -> None:
    path = tmp_path / "settings.json"
    _ = path.write_text(
        json.dumps(
            {
                LOGIN: True,
                ENV: [
                    {"name": "ANTHROPIC_BASE_URL", "value": url},
                    {"name": "ANTHROPIC_AUTH_TOKEN", "value": TOKEN},
                    {
                        "name": "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY",
                        "value": "1",
                    },
                ],
            }
        )
    )
    assert operate(path) == {"connected": True}
    assert operate(path, True) == {"connected": True}
    entries = {
        entry["name"]: entry["value"]
        for entry in object_array(decode_object(path.read_text())[ENV])
    }
    assert entries["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] == "1"


def test_refresh_connected_extends_waiting_without_changing_retries(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    _ = path.write_text(
        json.dumps(
            {
                LOGIN: True,
                ENV: [
                    {"name": "ANTHROPIC_BASE_URL", "value": URL},
                    {"name": "ANTHROPIC_AUTH_TOKEN", "value": TOKEN},
                    {
                        "name": "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY",
                        "value": "1",
                    },
                    {"name": "CLAUDE_CODE_MAX_RETRIES", "value": "10"},
                    {"name": "API_TIMEOUT_MS", "value": "1000"},
                    {"name": "KEEP", "value": "yes"},
                ],
            }
        )
    )

    assert claude_integration.refresh_connected(path, URL, TOKEN)
    entries = {
        entry["name"]: entry["value"]
        for entry in object_array(decode_object(path.read_text())[ENV])
    }
    assert entries["CLAUDE_CODE_MAX_RETRIES"] == "10"
    assert entries["API_TIMEOUT_MS"] == "2147483647"
    assert entries["CLAUDE_ENABLE_STREAM_WATCHDOG"] == "0"
    assert entries["CLAUDE_ENABLE_BYTE_WATCHDOG"] == "0"
    assert entries["API_FORCE_IDLE_TIMEOUT"] == "0"
    assert entries["KEEP"] == "yes"
    assert not claude_integration.refresh_connected(path, URL, TOKEN)


@pytest.mark.parametrize(
    "field,value",
    [
        ("ANTHROPIC_BASE_URL", "http://localhost:9000"),
        ("ANTHROPIC_BASE_URL", "http://localhost:bad"),
        ("ANTHROPIC_BASE_URL", "http://localhost:8000/?other=1"),
        ("ANTHROPIC_BASE_URL", "http://user@localhost:8000"),
        ("ANTHROPIC_AUTH_TOKEN", "other"),
        ("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY", "0"),
    ],
)
def test_partial_or_different_setup_is_disconnected(
    tmp_path: Path, field: str, value: str
) -> None:
    path = tmp_path / "settings.json"
    assert operate(path, True) == {"connected": True}
    data = load_json_value(path.read_text())
    next(
        entry
        for entry in object_array(object_payload(data)[ENV])
        if entry["name"] == field
    )["value"] = value
    _ = path.write_text(json.dumps(data))
    assert operate(path) == {"connected": False}
    assert operate(path, False) == {"connected": False}
    assert load_json_value(path.read_text()) == {}


@pytest.mark.parametrize(
    "source",
    [
        "{invalid",
        "[]",
        '{"a": 1, "a": 2}',
        '{"x": NaN}',
        '{"claudeCode.environmentVariables": {}}',
        '{"claudeCode.environmentVariables": [null]}',
        '{"claudeCode.environmentVariables": [{"name": "X", "value": 3}]}',
        '{"claudeCode.environmentVariables": ['
        '{"name": "ANTHROPIC_AUTH_TOKEN", "value": "a"},'
        '{"name": "ANTHROPIC_AUTH_TOKEN", "value": "b"}]}',
    ],
)
def test_invalid_settings_are_never_overwritten(tmp_path: Path, source: str) -> None:
    path = tmp_path / "settings.json"
    _ = path.write_text(source)
    for action in (None, True, False):
        with pytest.raises(ValueError):
            _ = operate(path, action)
        assert path.read_text() == source


@pytest.mark.parametrize("readonly", [False, True])
def test_failed_replace_preserves_original_and_removes_tempfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, readonly: bool
) -> None:
    path = tmp_path / "settings.json"
    state_path = tmp_path / ".claude.json"
    _ = state_path.write_text('{"hasCompletedOnboarding":true}')
    _ = path.write_text('{"keep": true}')
    if readonly:
        path.chmod(0o444)

    def fail_replace(self: object, target: object) -> Never:
        raise PermissionError("test write failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    try:
        with pytest.raises(OSError):
            _ = operate(path, True)
        assert path.read_text() == '{"keep": true}'
        assert set(tmp_path.iterdir()) == {path, state_path}
    finally:
        for item in tmp_path.iterdir():
            item.chmod(0o600)


@pytest.mark.parametrize(
    "platform,suffix",
    [
        ("win32", "AppData/Roaming/Code/User/settings.json"),
        ("darwin", "Library/Application Support/Code/User/settings.json"),
        ("linux", ".config/Code/User/settings.json"),
    ],
)
def test_standard_global_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, suffix: str
) -> None:
    monkeypatch.setattr(claude_integration.sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert settings_path() == tmp_path / suffix


@pytest.mark.parametrize(
    "platform,variable", [("win32", "APPDATA"), ("linux", "XDG_CONFIG_HOME")]
)
def test_config_root_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, variable: str
) -> None:
    monkeypatch.setattr(claude_integration.sys, "platform", platform)
    monkeypatch.setenv(variable, str(tmp_path))
    assert settings_path() == tmp_path / "Code/User/settings.json"
