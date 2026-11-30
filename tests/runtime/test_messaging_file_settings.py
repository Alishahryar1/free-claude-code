"""Messaging file upload configuration: settings parsing and root resolution."""

import asyncio
import os
from pathlib import Path
from typing import Any, cast

from free_claude_code.config.settings import Settings
from free_claude_code.runtime.messaging_service import MessagingService


def _settings(**env: str) -> Settings:
    return Settings.model_validate({"proxy_auth_token": "t", **env})


class TestMessagingFileSettings:
    def test_defaults(self) -> None:
        settings = _settings()
        assert settings.messaging_file_max_mb == 10.0
        assert settings.messaging_file_roots == "~"

    def test_overrides_from_env(self) -> None:
        settings = _settings(
            MESSAGING_FILE_MAX_MB="25", MESSAGING_FILE_ROOTS="/srv/docs"
        )
        assert settings.messaging_file_max_mb == 25.0
        assert settings.messaging_file_roots == "/srv/docs"

    def test_rejects_non_positive_limit(self) -> None:
        import pytest
        from pydantic import ValidationError

        for bad in ("0", "-5"):
            with pytest.raises(ValidationError):
                _settings(MESSAGING_FILE_MAX_MB=bad)

    def test_rejects_non_finite_limit(self) -> None:
        # nan/inf used to pass the "> 0" check and then break int() at runtime.
        import pytest
        from pydantic import ValidationError

        for bad in ("nan", "inf", "-inf", "Infinity"):
            with pytest.raises(ValidationError):
                _settings(MESSAGING_FILE_MAX_MB=bad)

    def test_runtime_can_convert_valid_limit_to_bytes(self) -> None:
        service = _service(_settings(MESSAGING_FILE_MAX_MB="25.5"))
        assert service._messaging_options().file_max_bytes == int(25.5 * 1024 * 1024)


def _service(settings: Settings) -> MessagingService:
    return MessagingService(
        settings=lambda: settings,
        database=None,
        http_ready=asyncio.Event(),
        is_draining=lambda: False,
        transcriber=None,
        transcriber_factory=None,
    )


class TestMessagingFileRoots:
    def test_defaults_to_home(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        service = _service(_settings())
        assert service._file_allowed_roots() == [str(tmp_path)]

    def test_configured_roots_replace_home(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        service = _service(
            _settings(
                MESSAGING_FILE_ROOTS=os.pathsep.join([str(tmp_path / "a"), "~/docs"])
            )
        )
        assert service._file_allowed_roots() == [
            str(tmp_path / "a"),
            str(tmp_path / "home" / "docs"),
        ]

    def test_allowed_dir_is_only_a_fallback(self, tmp_path: Path) -> None:
        service = _service(
            _settings(ALLOWED_DIR=str(tmp_path), MESSAGING_FILE_ROOTS="")
        )
        # An empty override still means "$HOME", never the workspace.
        assert service._file_allowed_roots() == [str(Path.home())]

    def test_upload_limit_is_bytes(self) -> None:
        service = _service(_settings(MESSAGING_FILE_MAX_MB="3"))
        options = service._messaging_options()
        assert options.file_max_bytes == 3 * 1024 * 1024
        assert cast(Any, options.file_allowed_roots) is not None
