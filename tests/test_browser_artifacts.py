"""The real Playwright recorder retains requested evidence on every close path."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pytest_playwright.pytest_playwright import ArtifactsRecorder

from e2e.artifacts import discard_passed_artifacts


@pytest.mark.parametrize(
    "outcome,tracing,screenshot,zip_count,png_count",
    [
        ("passed", "retain-on-failure", "only-on-failure", 0, 0),
        ("failed", "retain-on-failure", "only-on-failure", 1, 1),
        ("setup-failed", "retain-on-failure", "only-on-failure", 1, 1),
        ("closed-before-failure", "retain-on-failure", "only-on-failure", 1, 1),
        ("passed", "on", "on", 1, 1),
        ("passed", "on", "only-on-failure", 1, 0),
        ("passed", "retain-on-failure", "on", 0, 1),
        ("failed", "off", "off", 0, 0),
    ],
)
def test_artifact_retention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    tracing: str,
    screenshot: str,
    zip_count: int,
    png_count: int,
) -> None:
    options = {
        "--tracing": tracing,
        "--screenshot": screenshot,
        "--full-page-screenshot": True,
        "--video": "off",
    }
    config = Mock(getoption=Mock(side_effect=options.__getitem__))
    node = SimpleNamespace(nodeid="example")
    if outcome in {"passed", "failed"}:
        node.rep_call = SimpleNamespace(passed=outcome == "passed")
    request = Mock(config=config, node=node)
    output = tmp_path / "output"

    def save_trace(*, path: Path | None = None) -> None:
        if path is not None:
            _ = Path(path).write_bytes(b"trace")

    def save_screenshot(*, path: Path, **_kwargs: object) -> None:
        _ = Path(path).write_bytes(b"screenshot")

    stop_trace = Mock(side_effect=save_trace)
    screenshot_page = Mock(side_effect=save_screenshot)
    page = Mock(screenshot=screenshot_page)
    context = Mock(tracing=Mock(stop=stop_trace), pages=[page])
    staging = TemporaryDirectory(dir=tmp_path)
    with staging:
        recorder = ArtifactsRecorder(config, request, str(output), Mock(), staging)
        recorder = discard_passed_artifacts(recorder, request, monkeypatch)
        recorder.on_did_create_browser_context(context)
        recorder.on_will_close_browser_context(context)
        recorder.did_finish_test(failed=outcome != "passed")

        assert len(list(output.glob("*.zip"))) == zip_count
        assert len(list(output.glob("*.png"))) == png_count
        assert list(Path(staging.name).iterdir()) == []
        if outcome == "passed" and tracing != "on" and screenshot != "on":
            stop_trace.assert_called_once_with()
            screenshot_page.assert_not_called()
