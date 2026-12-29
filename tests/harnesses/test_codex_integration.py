import tomllib
from pathlib import Path
from typing import Never

import pytest

from free_claude_code.core.json_types import JsonObject
from free_claude_code.harnesses import codex_integration
from free_claude_code.harnesses.codex_integration import config_path
from tests.wire_payload import object_payload

URL = "http://127.0.0.1:8082"


def operate(path: Path, connected: bool | None = None) -> JsonObject:
    return codex_integration.configure(
        path, path.parent / "catalog.json", URL, connected
    )


def test_connect_disconnect_preserve_model_comments_and_other_providers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.toml"
    original = '# My preferences\nmodel = "my-choice" # Keep this\n\n[model_providers.other]\nname = "Other"\n'
    _ = path.write_text(original)
    assert operate(path, True)["connected"] is True
    saved = path.read_text()
    assert '# My preferences\nmodel = "my-choice" # Keep this' in saved
    data = tomllib.loads(saved)
    assert data["model"] == "my-choice"
    assert data["model_provider"] == "fcc"
    catalog_path: str = data["model_catalog_json"]
    assert Path(catalog_path) == tmp_path / "catalog.json"
    assert data["model_providers"]["fcc"] == {
        "name": "Free Claude Code",
        "base_url": URL + "/v1",
        "wire_api": "responses",
        "stream_idle_timeout_ms": 2147483647,
        "auth": {"command": "fcc-codex", "args": ["--print-proxy-auth-token"]},
    }
    assert not (tmp_path / "catalog.json").exists()
    assert operate(path, False)["connected"] is False
    assert tomllib.loads(path.read_text()) == {
        "model": "my-choice",
        "model_providers": {"other": {"name": "Other"}},
    }
    assert '# My preferences\nmodel = "my-choice" # Keep this' in path.read_text()


def test_missing_file_noops_and_unset_model(tmp_path: Path) -> None:
    path = tmp_path / "codex" / "config.toml"
    assert operate(path)["connected"] is False
    assert operate(path, False)["connected"] is False
    assert not path.parent.exists()
    result = operate(path, True)
    assert result == {"connected": True, "paths": {"codex_config": str(path.resolve())}}
    assert "model" not in tomllib.loads(path.read_text())
    before = path.stat().st_mtime_ns
    assert operate(path, True)["connected"] is True
    assert path.stat().st_mtime_ns == before
    assert operate(path, False)["connected"] is False
    before = path.stat().st_mtime_ns
    assert operate(path, False)["connected"] is False
    assert path.stat().st_mtime_ns == before


def test_inline_tables_merge_without_losing_extra_values(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    _ = path.write_text(
        'model_providers = {fcc = {name = "Old", extra = 7, auth = {command = "old", keep = true}}, other = {name = "Other"}} # Keep comment\n'
    )
    assert operate(path, True)["connected"] is True
    data = tomllib.loads(path.read_text())
    assert data["model_providers"]["fcc"]["extra"] == 7
    assert data["model_providers"]["fcc"]["auth"]["keep"] is True
    assert "# Keep comment" in path.read_text()
    assert operate(path)["connected"] is True
    assert operate(path, False)["connected"] is False
    assert tomllib.loads(path.read_text())["model_providers"] == {
        "other": {"name": "Other"}
    }


@pytest.mark.parametrize("previous_timeout", [None, 300000])
def test_refresh_extends_fcc_waiting_and_preserves_retry_and_other_provider_settings(
    tmp_path: Path, previous_timeout: int | None
) -> None:
    path = tmp_path / "config.toml"
    timeout = (
        f"stream_idle_timeout_ms = {previous_timeout}\n"
        if previous_timeout is not None
        else ""
    )
    _ = path.write_text(
        'model = "my-choice"\nmodel_provider = "fcc"\n'
        f'[model_providers.fcc]\nbase_url = "{URL}/v1"\n'
        f"{timeout}request_max_retries = 3\nstream_max_retries = 2\n"
        '[model_providers.other]\nname = "Other"\nstream_idle_timeout_ms = 1000\n'
        "request_max_retries = 7\nstream_max_retries = 4\n"
    )
    original = tomllib.loads(path.read_text())
    catalog_path = tmp_path / "catalog.json"

    assert codex_integration.refresh_connected(path, catalog_path, URL)

    saved = tomllib.loads(path.read_text())
    providers: JsonObject = saved["model_providers"]
    provider = object_payload(providers["fcc"])
    assert provider["stream_idle_timeout_ms"] == 2147483647
    assert provider["request_max_retries"] == 3
    assert provider["stream_max_retries"] == 2
    assert saved["model"] == "my-choice"
    assert saved["model_providers"]["other"] == original["model_providers"]["other"]
    assert not codex_integration.refresh_connected(path, catalog_path, URL)


def test_manual_connection_ignores_model_and_display_name(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    _ = path.write_text(
        'model = "another-model"\nmodel_provider = "fcc"\n'
        f'model_catalog_json = "{(tmp_path / "catalog.json").as_posix()}"\n'
        '[model_providers.fcc]\nname = "My FCC"\nbase_url = "http://localhost:8082/v1/"\nwire_api = "responses"\n'
        '[model_providers.fcc.auth]\ncommand = "fcc-codex"\nargs = ["--print-proxy-auth-token"]\n'
    )
    before = path.read_bytes()
    assert operate(path)["connected"] is True
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "content",
    [
        "model_providers = {}\n",
        'model_providers = {fcc = {name = "Old"}}\n',
        '[model_providers.fcc]\nname = "Old"\n[other]\nkeep = true\n[model_providers.other]\nname = "Other"\n[model_providers.fcc.auth]\ncommand = "old"\n',
    ],
)
def test_valid_table_layouts_can_be_updated(tmp_path: Path, content: str) -> None:
    path = tmp_path / "config.toml"
    _ = path.write_text(content)
    original = tomllib.loads(content)
    assert operate(path, True)["connected"] is True
    assert tomllib.loads(path.read_text())["model_providers"]["fcc"]["auth"][
        "args"
    ] == ["--print-proxy-auth-token"]
    assert operate(path, False)["connected"] is False
    if "other" in original:
        result = tomllib.loads(path.read_text())
        assert result["other"] == original["other"]
        assert (
            result["model_providers"]["other"] == original["model_providers"]["other"]
        )


@pytest.mark.parametrize(
    "old,new",
    [
        ('model_provider = "fcc"', 'model_provider = "other"'),
        ('wire_api = "responses"', 'wire_api = "chat"'),
        (
            'base_url = "http://127.0.0.1:8082/v1"',
            'base_url = "http://127.0.0.1:8083/v1"',
        ),
        ('command = "fcc-codex"', 'command = "other"'),
        ("--print-proxy-auth-token", "--other"),
        ("catalog.json", "another-catalog.json"),
    ],
)
def test_changed_connection_fields_are_detected(
    tmp_path: Path, old: str, new: str
) -> None:
    path = tmp_path / "config.toml"
    assert operate(path, True)["connected"] is True
    content = path.read_text()
    assert old in content
    _ = path.write_text(content.replace(old, new))
    assert operate(path)["connected"] is False


def test_disconnect_keeps_global_selections_for_another_provider(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.toml"
    assert operate(path, True)["connected"] is True
    _ = path.write_text(
        path.read_text()
        .replace('model_provider = "fcc"', 'model_provider = "other"')
        .replace("catalog.json", "other.json")
    )
    assert operate(path, False)["connected"] is False
    data = tomllib.loads(path.read_text())
    assert data["model_provider"] == "other"
    catalog_path: str = data["model_catalog_json"]
    assert Path(catalog_path) == tmp_path / "other.json"
    assert "fcc" not in data.get("model_providers", {})


@pytest.mark.parametrize(
    "content",
    [
        "[invalid",
        'model_provider="fcc"\nmodel_provider="other"',
        'model_providers = "bad"',
        "[model_providers]\nfcc = []",
        '[model_providers.fcc]\nauth = "bad"',
    ],
)
def test_invalid_documents_are_not_rewritten(tmp_path: Path, content: str) -> None:
    path = tmp_path / "config.toml"
    _ = path.write_text(content)
    for action in (None, True, False):
        with pytest.raises(ValueError):
            _ = operate(path, action)
        assert path.read_text() == content


def test_atomic_failure_preserves_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    _ = path.write_text('model = "keep"')

    def fail(self: object, target: object) -> Never:
        raise PermissionError("failure")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        _ = operate(path, True)
    assert path.read_text() == 'model = "keep"'
    assert list(tmp_path.iterdir()) == [path]


def test_symlink_unicode_and_path_display(tmp_path: Path) -> None:
    target = tmp_path / "actual.toml"
    _ = target.write_text('model = "模型" # Keep 😀\n', encoding="utf-8")
    path = tmp_path / "config.toml"
    try:
        path.symlink_to(target.name)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation requires Developer Mode or privilege")
        raise
    assert object_payload(operate(path, True)["paths"])["codex_config"] == str(
        target.resolve()
    )
    assert path.is_symlink()
    assert tomllib.loads(target.read_text(encoding="utf-8"))["model"] == "模型"
    assert operate(path, False)["connected"] is False
    assert path.is_symlink()
    assert "# Keep 😀" in target.read_text(encoding="utf-8")


def test_native_config_path_honors_codex_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    assert config_path() == tmp_path / ".codex/config.toml"
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "custom"))
    assert config_path() == tmp_path / "custom/config.toml"
