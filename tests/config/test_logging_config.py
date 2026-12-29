"""Tests for config/logging_config.py."""

import logging
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from loguru import logger

from free_claude_code.config import logging_config
from free_claude_code.config.logging_config import configure_logging
from free_claude_code.core.json_types import load_json_value
from tests.wire_payload import decode_object, object_payload, string_payload


def test_log_capture_does_not_feed_back_into_interception(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging.root, "handlers", [logging_config.InterceptHandler()])
    with caplog.at_level(logging.WARNING):
        logger.info("below capture level")
        logger.warning("capture this once")

    assert [record.getMessage() for record in caplog.records] == ["capture this once"]
    assert "Logging error" not in capsys.readouterr().err


def test_configure_logging_creates_parent_directories(tmp_path: Path) -> None:
    """Nested log path: parent directories are created before opening."""
    log_file = tmp_path / "nested" / "dir" / "app.log"
    configure_logging(str(log_file), force=True)
    assert log_file.is_file()


def test_native_json_preserves_bound_and_request_context(tmp_path: Path) -> None:
    log_file = tmp_path / "context.log"
    configure_logging(log_file, force=True)
    with logger.contextualize(request_id="req-test", session_id="session-test"):
        logger.bind(provider_id="provider-test", run_id="run-test").info("completed")
    _ = logger.complete()
    row = decode_object(log_file.read_text(encoding="utf-8"))
    assert object_payload(row["record"])["extra"] == {
        "request_id": "req-test",
        "session_id": "session-test",
        "provider_id": "provider-test",
        "run_id": "run-test",
    }
    assert object_payload(object_payload(row["record"])["level"])["name"] == "INFO"
    assert object_payload(row["record"])["message"] == "completed"


@pytest.mark.parametrize("stdlib", [False, True])
def test_native_json_preserves_exception_chain_and_stack(
    tmp_path: Path, stdlib: bool
) -> None:
    log_file = tmp_path / "exception.log"
    configure_logging(log_file, force=True)
    try:
        try:
            raise ValueError("upstream HTTP 429: rate limited")
        except ValueError as exc:
            raise RuntimeError("provider request failed") from exc
    except RuntimeError:
        if stdlib:
            logging.getLogger("test.exception").exception("request failed")
        else:
            logger.exception("request failed")
    _ = logger.complete()
    rows = log_file.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    row = decode_object(rows[0])
    assert object_payload(row["record"])["exception"] == {
        "type": "RuntimeError",
        "value": "provider request failed",
        "traceback": True,
    }
    assert "ValueError: upstream HTTP 429: rate limited" in string_payload(row["text"])
    assert "RuntimeError: provider request failed" in string_payload(row["text"])
    assert "test_native_json_preserves_exception_chain_and_stack" in string_payload(
        row["text"]
    )


@pytest.mark.parametrize("stdlib", [False, True])
def test_exception_logs_omit_local_values_but_keep_explicit_context(
    tmp_path: Path, stdlib: bool
) -> None:
    log_file = tmp_path / "exception.log"
    configure_logging(log_file, force=True)
    secret = "DUMMY_EXCEPTION_CREDENTIAL"
    headers = {"Authorization": f"Bearer {secret}"}
    try:
        _ = headers["Request-ID"]
    except KeyError:
        with logger.contextualize(attempt=2):
            if stdlib:
                logging.getLogger("test.exception").exception("request failed")
            else:
                logger.exception("request failed")
    _ = logger.complete()

    text = log_file.read_text(encoding="utf-8")
    assert secret not in text
    row = decode_object(text)
    assert object_payload(object_payload(row["record"])["extra"])["attempt"] == 2
    assert object_payload(row["record"])["message"] == "request failed"
    assert (
        object_payload(object_payload(row["record"])["exception"])["traceback"] is True
    )
    assert "KeyError: 'Request-ID'" in string_payload(row["text"])


def test_logging_preserves_records_across_process_restarts(tmp_path: Path) -> None:
    log_file = tmp_path / "server.log"
    script = """
import sys
from loguru import logger
from free_claude_code.config.logging_config import configure_logging
configure_logging(sys.argv[1])
logger.info(sys.argv[2])
logger.complete()
logger.remove()
"""
    for message in ("first run", "second run"):
        _ = subprocess.run(
            [sys.executable, "-c", script, str(log_file), message],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    records = [
        load_json_value(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
    ]
    assert [
        object_payload(object_payload(record)["record"])["message"]
        for record in records
    ] == [
        "first run",
        "second run",
    ]


def test_forced_logging_reconfiguration_preserves_records(tmp_path: Path) -> None:
    log_file = tmp_path / "server.log"
    configure_logging(log_file, force=True)
    logger.info("before reconfiguration")
    configure_logging(log_file, force=True)
    logger.info("after reconfiguration")
    _ = logger.complete()
    records = [
        load_json_value(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
    ]
    assert [
        object_payload(object_payload(record)["record"])["message"]
        for record in records
    ] == [
        "before reconfiguration",
        "after reconfiguration",
    ]


def test_configure_logging_writes_json_to_file(tmp_path: Path) -> None:
    """configure_logging writes JSON lines to the specified file."""
    log_file = str(tmp_path / "test.log")
    configure_logging(log_file, force=True)

    # Emit a log via stdlib (intercepted to loguru)
    logger = logging.getLogger("test.module")
    logger.info("Test message for JSON")

    # Force flush - loguru may buffer
    from loguru import logger as loguru_logger

    _ = loguru_logger.complete()

    content = Path(log_file).read_text(encoding="utf-8")
    lines = [line for line in content.strip().split("\n") if line != ""]
    assert len(lines) >= 1

    # Each line should be valid JSON
    for line in lines:
        record = load_json_value(line)
        assert (
            "text" in object_payload(record)
            or "message" in object_payload(record)
            or "record" in object_payload(record)
        )


def test_configure_logging_idempotent(tmp_path: Path) -> None:
    """configure_logging is idempotent - safe to call twice with force."""
    log_file = str(tmp_path / "test.log")
    configure_logging(log_file, force=True)
    configure_logging(log_file, force=True)  # Should not raise

    logger = logging.getLogger("test.idempotent")
    logger.info("After second configure")


def test_configure_logging_replaces_sink_when_path_changes(tmp_path: Path) -> None:
    """A path-only restart switches destinations without truncating either file."""
    first_log = tmp_path / "first.log"
    second_log = tmp_path / "nested" / "second.log"
    configure_logging(first_log, force=True)

    logger.info("first destination")
    from loguru import logger as loguru_logger

    _ = loguru_logger.complete()
    configure_logging(second_log)
    logger.info("second destination")
    _ = loguru_logger.complete()

    first_text = first_log.read_text(encoding="utf-8")
    second_text = second_log.read_text(encoding="utf-8")
    assert "first destination" in first_text
    assert "second destination" not in first_text
    assert "second destination" in second_text


@pytest.mark.parametrize(
    "message",
    [
        "Calling https://api.telegram.org/bot123456:synthetic-token/getMe",
        "Request headers: Authorization: Bearer synthetic-token",
        "first line\nsecond line \u2603",
    ],
)
def test_native_json_preserves_message_text(tmp_path: Path, message: str) -> None:
    log_file = tmp_path / "message.log"
    configure_logging(log_file, force=True)
    logger.info(message)
    _ = logger.complete()
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = decode_object(lines[0])
    assert object_payload(row["record"])["message"] == message
    assert string_payload(message) in string_payload(row["text"])


def test_noisy_third_party_loggers_quieted_when_not_verbose(tmp_path: Path) -> None:
    log_file = str(tmp_path / "quiet.log")
    configure_logging(log_file, force=True, verbose_third_party=False)
    assert logging.getLogger("openai").level >= logging.WARNING
    assert (
        logging.getLogger("openai._base_client").getEffectiveLevel() >= logging.WARNING
    )
    assert logging.getLogger("httpx").level >= logging.WARNING
    assert logging.getLogger("httpcore").level >= logging.WARNING


def test_noisy_third_party_loggers_reset_when_verbose(tmp_path: Path) -> None:
    log_file = str(tmp_path / "verbose.log")
    configure_logging(log_file, force=True, verbose_third_party=True)
    assert logging.getLogger("openai").level == logging.NOTSET
    assert logging.getLogger("httpx").level == logging.NOTSET


def test_openai_request_payload_debug_requires_verbose_third_party(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "openai.log"
    marker = "Request options: sensitive-prompt"
    openai_logger = logging.getLogger("openai._base_client")

    configure_logging(
        log_file,
        force=True,
        level="DEBUG",
        verbose_third_party=False,
    )
    openai_logger.debug(marker)
    _ = logger.complete()
    assert marker not in log_file.read_text(encoding="utf-8")

    configure_logging(
        log_file,
        force=True,
        level="DEBUG",
        verbose_third_party=True,
    )
    openai_logger.debug(marker)
    _ = logger.complete()
    assert marker in log_file.read_text(encoding="utf-8")


def test_configure_logging_respects_level(tmp_path: Path) -> None:
    """INFO level suppresses DEBUG messages from the file sink."""
    log_file = str(tmp_path / "level.log")
    configure_logging(log_file, force=True, level="INFO")

    logger.debug("should not appear")
    logger.info("should appear")
    _ = logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    assert "should appear" in text
    assert "should not appear" not in text


def test_configure_logging_defaults_to_info(tmp_path: Path) -> None:
    """Customer default keeps lifecycle logs while suppressing debug diagnostics."""
    log_file = str(tmp_path / "default.log")
    configure_logging(log_file, force=True)

    logger.debug("debug message")
    logger.info("info message")
    _ = logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    assert "debug message" not in text
    assert "info message" in text


def test_file_sink_bounds_rotated_log_retention(tmp_path: Path) -> None:
    """Five archives plus the active 50 MB file bound normal disk usage."""
    log_file = tmp_path / "bounded.log"

    with patch.object(logger, "add", wraps=logger.add) as add:
        configure_logging(log_file, force=True)

    add.assert_called_once()
    assert add.call_args.args[0] == log_file.resolve()
    assert add.call_args.kwargs["rotation"] == "50 MB"
    assert add.call_args.kwargs["retention"] == 5


def test_configure_logging_handles_level_change_on_restart(tmp_path: Path) -> None:
    """Restart with a different level replaces the sink without truncating."""
    log_file = str(tmp_path / "restart.log")

    # First call: DEBUG level
    configure_logging(log_file, force=True, level="DEBUG")
    logger.debug("first debug")
    _ = logger.complete()

    # Second call: change to INFO (simulates supervised restart)
    configure_logging(log_file, level="INFO")
    logger.debug("second debug")
    logger.info("second info")
    _ = logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    # First DEBUG message was written before the level change
    assert "first debug" in text
    # Second DEBUG is suppressed by the new INFO level
    assert "second debug" not in text
    # INFO messages appear regardless
    assert "second info" in text


def test_configure_logging_skips_when_level_unchanged(tmp_path: Path) -> None:
    """When level hasn't changed, the existing sink is reused."""
    log_file = str(tmp_path / "same.log")
    configure_logging(log_file, force=True, level="WARNING")
    logger.warning("first warning")
    _ = logger.complete()

    # Second call with same level — should be a no-op for the sink
    configure_logging(log_file, level="WARNING")
    logger.warning("second warning")
    _ = logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    assert "first warning" in text
    assert "second warning" in text


def test_configure_logging_updates_verbosity_on_same_level(tmp_path: Path) -> None:
    """When verbose_third_party changes but level stays the same, third-party
    logger levels are updated without touching the file sink."""
    log_file = str(tmp_path / "verbosity.log")

    # Start with verbosity off (third-party loggers at WARNING)
    configure_logging(log_file, force=True, level="DEBUG", verbose_third_party=False)
    assert logging.getLogger("openai").level >= logging.WARNING
    assert logging.getLogger("httpx").level >= logging.WARNING
    assert logging.getLogger("httpcore").level >= logging.WARNING
    assert logging.getLogger("telegram").level >= logging.WARNING

    # Restart with same level but verbosity on
    configure_logging(log_file, level="DEBUG", verbose_third_party=True)
    assert logging.getLogger("openai").level == logging.NOTSET
    assert logging.getLogger("httpx").level == logging.NOTSET
    assert logging.getLogger("httpcore").level == logging.NOTSET
    assert logging.getLogger("telegram").level == logging.NOTSET

    # Log file sink still works
    logger.info("still logging")
    _ = logger.complete()
    assert "still logging" in Path(log_file).read_text(encoding="utf-8")
