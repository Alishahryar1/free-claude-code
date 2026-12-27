import json
from collections.abc import Callable
from pathlib import Path
from typing import Never

import pytest

from free_claude_code.core.json_types import JsonObject
from free_claude_code.harnesses import (
    claude_desktop_integration as desktop,
)
from free_claude_code.harnesses import (
    claude_integration as claude,
)
from free_claude_code.harnesses import (
    jetbrains_acp_integration as jetbrains,
)
from free_claude_code.harnesses import (
    vscode_chat_integration as vscode,
)
from free_claude_code.harnesses.config_file import read_json
from tests.fixture_parameters import fixture_parameter

type NativeConfig = tuple[Path, Callable[[], JsonObject], bool]


@pytest.fixture(params=["claude", "vscode", "desktop", "jetbrains"])
def native_config(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> NativeConfig:
    harness = fixture_parameter(request, str)
    url = "http://127.0.0.1:8000"
    if harness == "desktop":
        monkeypatch.setattr(desktop, "check_unmanaged", lambda: None)
        return (
            tmp_path / "claude_desktop_config.json",
            lambda: desktop.configure(
                tmp_path, url, "token", disconnect_path=tmp_path / "disconnect"
            ),
            False,
        )
    path = tmp_path / "native.json"
    if harness == "vscode":
        return path, lambda: vscode.status(path), True
    configure = claude.configure if harness == "claude" else jetbrains.configure
    return path, lambda: configure(path, url, "token"), False


def source_for(source: str, array: bool) -> str:
    return f"[{source}]" if array else source


def test_standard_json_does_not_use_json5(
    native_config: NativeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, status, array = native_config
    document = {"nested": {"value": 1}, "models": [{"id": str(i)} for i in range(999)]}
    expected = [document] if array else document
    _ = path.write_text("\ufeff" + json.dumps(expected), encoding="utf-8")

    def slow_decoder(*args: object, **kwargs: object) -> Never:
        raise AssertionError("Standard JSON must not enter the JSON5 parser")

    monkeypatch.setattr("json5.loads", slow_decoder)
    assert status()["connected"] is False
    assert read_json(path) == expected


def test_json5_native_syntax_still_works(native_config: NativeConfig) -> None:
    path, status, array = native_config
    _ = path.write_text(source_for("{/* comment */ nested: {'value': 1,},}", array))
    expected = {"nested": {"value": 1}}
    assert status()["connected"] is False
    assert read_json(path) == ([expected] if array else expected)


@pytest.mark.parametrize(
    "source",
    [
        '{"x": 1, "x": 2}',
        '{"x": 1, "\\u0078": 2}',
        '{"nested": {"x": 1, "x": 2}}',
        "{nested: {x: 1, x: 2,},}",
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        "{x: +Infinity,}",
    ],
)
def test_invalid_native_values_remain_errors(
    native_config: NativeConfig,
    source: str,
) -> None:
    path, status, array = native_config
    _ = path.write_text(source_for(source, array))
    with pytest.raises(ValueError):
        _ = status()
