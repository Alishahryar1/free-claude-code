"""Muse receives connection options in native parser scope."""

import pytest

from free_claude_code.cli.launchers.muse import SPEC
from free_claude_code.core.json_types import load_json_value
from tests.cli.conftest import LaunchCapture
from tests.cli.launchers import launch
from tests.wire_payload import object_payload, string_payload


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["exec", "--model", "native-model", "hello"],
        ["resume", "session-id", "--model=native-model"],
        ["--", "exec", "--model"],
        ["literal exec text"],
    ],
)
def test_muse_connection_placement_keeps_native_model_options(
    args: list[str], launch_capture: LaunchCapture
) -> None:
    launch("muse", args)
    connection = ["--provider", "meta", "--base-url", "http://127.0.0.1:8182/v1"]
    expected = (
        ["muse", args[0], *connection, *args[1:]]
        if len(args) > 0 and args[0] in {"exec", "resume"}
        else ["muse", *connection, *args]
    )
    assert launch_capture.commands == [expected]
    env = launch_capture.environments[0]
    assert env["META_API_KEY"] == "launcher-test-token"
    assert env["MUSE_MODEL"] == "nvidia_nim/catalog-model:variant"
    launch_id = string_payload(
        object_payload(load_json_value(env["MUSE_CUSTOM_HEADERS"]))["x-fcc-launch-id"]
    )
    assert launch_id.isalnum() and len(launch_id) == 32


def test_muse_install_hint_covers_windows_and_posix() -> None:
    assert "install-muse.ps1" in SPEC.install_hint
    assert "https://dev.meta.ai/install.sh" in SPEC.install_hint
