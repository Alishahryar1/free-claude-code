"""Hermes's native managed overlay and activation check."""

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import pytest

from free_claude_code.config.paths import launcher_temp_dir_path
from tests.cli.conftest import LaunchCapture
from tests.cli.launchers import launch
from tests.wire_payload import decode_object, object_payload, string_payload


def test_hermes_uses_native_defaults_and_keeps_user_commands(
    launch_capture: LaunchCapture,
) -> None:
    launch_ids = []

    def inspect(command: object, env: Mapping[str, str]) -> None:
        config = decode_object(
            (Path(env["HERMES_MANAGED_DIR"]) / "config.yaml").read_text()
        )
        provider = env["HERMES_INFERENCE_PROVIDER"]
        assert provider == object_payload(config["model"])["provider"]
        assert (
            env["HERMES_INFERENCE_MODEL"] == object_payload(config["model"])["default"]
        )
        (entry,) = object_payload(config["providers"]).values()
        assert object_payload(entry)["transport"] == "codex_responses"
        assert object_payload(entry)["api"] == "http://127.0.0.1:8182/v1"
        assert (
            env[string_payload(object_payload(entry)["key_env"])]
            == "launcher-test-token"
        )
        launch_ids.append(
            object_payload(object_payload(config["model"])["default_headers"])[
                "x-fcc-launch-id"
            ]
        )
        assert string_payload(launch_ids[-1]) != ""
        assert all(
            object_payload(aux)["provider"] == provider
            for aux in object_payload(config["auxiliary"]).values()
        )
        assert object_payload(config["gateway"])["unmanaged_idle_exit_seconds"] == 1
        assert "launcher-test-token" not in json.dumps(config)

    launch_capture.on_start = inspect
    args = [
        "--profile",
        "native-profile",
        "--model",
        "native-model",
        "--oneshot",
        "hello",
    ]
    launch("hermes", args)
    assert launch_capture.commands == [["hermes", *args]]
    assert launch_capture.probes[-1] == [
        "hermes",
        "config",
        "get",
        "model.provider",
        "--json",
    ]
    launch("hermes", [])
    assert launch_ids[0] != launch_ids[1]


@pytest.mark.parametrize("output", ['"other-provider"', "{}", "", "not json"])
def test_hermes_failed_activation_cleans_configuration(
    output: str, launch_capture: LaunchCapture
) -> None:
    original = launch_capture.probe

    def probe(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "config" in command:
            return subprocess.CompletedProcess(command, 0, output, "")
        return original(command, **kwargs)

    with patch.object(subprocess, "run", side_effect=probe):
        launch("hermes", [], exit_code=1)
    assert launch_capture.commands == []
    assert list(launcher_temp_dir_path().iterdir()) == []


def test_existing_hermes_managed_policy_is_not_replaced(
    launch_capture: LaunchCapture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_MANAGED_DIR", "organization-policy")
    launch("hermes", [], exit_code=1)
    assert launch_capture.commands == []


def test_hermes_activation_timeout_stops_and_cleans(
    launch_capture: LaunchCapture,
) -> None:
    original = launch_capture.probe

    def probe(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "config" in command:
            assert kwargs["timeout"] == 15.0
            raise subprocess.TimeoutExpired(command, 15)
        return original(command, **kwargs)

    with patch.object(subprocess, "run", side_effect=probe):
        launch("hermes", [], exit_code=1)
    assert launch_capture.commands == []
    assert list(launcher_temp_dir_path().iterdir()) == []
