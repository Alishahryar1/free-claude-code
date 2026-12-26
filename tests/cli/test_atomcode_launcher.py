"""AtomCode reads one private config that replaces model routing only."""

import tomllib
from collections.abc import Mapping
from pathlib import Path

import pytest

from free_claude_code.application.model_catalog import CatalogModel
from free_claude_code.cli.launchers.atomcode_config import build_atomcode_config
from free_claude_code.core.json_types import JsonObject
from tests.cli.conftest import LaunchCapture
from tests.cli.launchers import launch
from tests.wire_payload import object_payload

NATIVE_CONFIG = """\
default_provider = "mine"
evaluator_provider = "mine"
vision_preprocessor_provider = "mine"
init_prompt_file = "prompts/init.md"

[providers.mine]
type = "openai"
model = "native-model"
api_key = "native-secret"

[provider_accounts.gateway]
provider = "openai"
api_key = "gateway-secret"

[models.big]
account = "gateway"
model = "big"

[modes.plan]
model = "big"

[cue]
enabled = true
model = "big"
timeout_secs = 20

[telemetry]
enabled = false

[permissions]
deny = ["Bash(rm *)"]
"""


def _launched_config(launch_capture: LaunchCapture) -> tuple[JsonObject, str]:
    contents: list[str] = []

    def inspect(command: list[str], env: Mapping[str, str]) -> None:
        contents.append(
            Path(command[command.index("--config") + 1]).read_text(encoding="utf-8")
        )

    launch_capture.on_start = inspect
    launch("atomcode", ["-p", "hello"])
    config: JsonObject = tomllib.loads(contents[0])
    return config, contents[0]


@pytest.mark.parametrize("home_from_env", [True, False])
def test_atomcode_keeps_user_settings_and_replaces_model_routing(
    launch_capture: LaunchCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    home_from_env: bool,
) -> None:
    home = tmp_path / ".atomcode"
    if not home_from_env:
        monkeypatch.delenv("ATOMCODE_HOME")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("FCC_ATOMCODE_STALE", "stale-secret")
    home.mkdir()
    native = home / "config.toml"
    _ = native.write_text(NATIVE_CONFIG, encoding="utf-8")

    config, text = _launched_config(launch_capture)

    selection = "free-claude-code/nvidia_nim/catalog-model:variant"
    assert config == {
        "init_prompt_file": str(home / "prompts/init.md"),
        "cue": {"enabled": True, "timeout_secs": 20},
        "telemetry": {"enabled": False},
        "permissions": {"deny": ["Bash(rm *)"]},
        "default_model": selection,
        "provider_accounts": {
            "free-claude-code": {
                "provider": "openai-compatible",
                "display_name": "Free Claude Code",
                "base_url": "http://127.0.0.1:8182/v1",
                "api_key": "${FCC_ATOMCODE_API_KEY}",
                "disable_api_key_fallback": True,
            }
        },
        "models": {
            selection: {
                "account": "free-claude-code",
                "model": "nvidia_nim/catalog-model:variant",
                "display_name": "nvidia_nim/catalog-model:variant",
                "context_window": 32000,
                "max_tokens": 4096,
                "supports_vision": True,
            }
        },
    }
    assert "secret" not in text
    assert "launcher-test-token" not in text
    env = launch_capture.environments[0]
    assert env["FCC_ATOMCODE_API_KEY"] == "launcher-test-token"
    assert "FCC_ATOMCODE_STALE" not in env
    assert native.read_text(encoding="utf-8") == NATIVE_CONFIG


def test_atomcode_home_is_used_as_is_and_may_be_relative(
    launch_capture: LaunchCapture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ATOMCODE_HOME", " state")
    home = Path.cwd() / " state"
    home.mkdir()
    _ = (home / "config.toml").write_text(NATIVE_CONFIG, encoding="utf-8")

    config, _ = _launched_config(launch_capture)

    assert config["init_prompt_file"] == str(home / "prompts/init.md")
    assert config["permissions"] == {"deny": ["Bash(rm *)"]}


def test_atomcode_offers_effort_and_thinking_replay_unless_reasoning_is_off() -> None:
    models = tuple(
        CatalogModel(name, name, name, supports_reasoning=supported)
        for name, supported in (("a/on", True), ("a/unknown", None), ("a/off", False))
    )
    config: JsonObject = tomllib.loads(
        build_atomcode_config(
            Path("missing/config.toml"),
            models,
            default_model_id="a/on",
            proxy_root_url="http://127.0.0.1:8082",
        )
    )
    entries = object_payload(config["models"])
    for name in ("a/on", "a/unknown"):
        entry = object_payload(entries[f"free-claude-code/{name}"])
        assert entry["reasoning_effort_levels"] == [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]
        assert entry["reasoning_history"] == "preserve"
    off = object_payload(entries["free-claude-code/a/off"])
    assert "reasoning_effort_levels" not in off
    assert "reasoning_history" not in off
    assert "supports_vision" not in off


def test_atomcode_rejects_invalid_native_config_before_launch(
    launch_capture: LaunchCapture, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    home = tmp_path / ".atomcode"
    home.mkdir()
    _ = (home / "config.toml").write_text('api_key = "secret', encoding="utf-8")
    launch("atomcode", [], exit_code=1)
    assert launch_capture.commands == []
    error = capsys.readouterr().err
    assert "Invalid TOML in" in error
    assert "secret" not in error


def test_atomcode_requires_a_supported_version(
    launch_capture: LaunchCapture, capsys: pytest.CaptureFixture[str]
) -> None:
    launch_capture.versions["atomcode"] = "atomcode 5.3.0 (unknown)"
    launch("atomcode", [], exit_code=126)
    assert launch_capture.commands == []
    assert "FCC requires AtomCode 5.3.1 or newer." in capsys.readouterr().err
