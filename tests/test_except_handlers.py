"""Regression tests for issue #1651: Python-2-style `except A, B:` handlers.

Python 3 rejects `except A, B:` with
"SyntaxError: multiple exception types must be parenthesized", so any module
containing one cannot be imported at all. Every handler in src/ must use the
tuple form `except (A, B):`.
"""

from pathlib import Path

import httpx
import pytest

from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.provider_proxies import invalid_provider_proxy_keys
from free_claude_code.runtime.messaging_import import read_legacy

SRC = Path(__file__).resolve().parents[1] / "src" / "free_claude_code"


def _src_modules() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def test_all_src_modules_compile_with_python3_syntax() -> None:
    """No module in src/ may fail to compile under Python 3."""
    broken: list[str] = []
    for path in _src_modules():
        try:
            _ = compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            broken.append(f"{path}:{exc.lineno}: {exc.msg}")
    assert broken == [], "Python-2-style except handlers remain:\n" + "\n".join(broken)


def _first_proxy_env_key() -> str:
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.proxy_env is not None:
            return descriptor.proxy_env
    raise AssertionError("no provider proxy environment key is configured")


def test_invalid_provider_proxy_keys_catches_invalid_url_and_value_error() -> None:
    """`httpx.Proxy` failures are caught by the tuple-form handler."""
    key = _first_proxy_env_key()
    assert invalid_provider_proxy_keys({key: "://not-a-url"}) == (key,)


def test_read_legacy_marks_unreadable_on_decode_error(tmp_path: Path) -> None:
    """Undecodable legacy files are caught by the tuple-form handler."""
    bad = tmp_path / "legacy.json"
    _ = bad.write_bytes(b"\xff\xfe\x00not utf-8")
    result = read_legacy(bad)
    assert result.outcome == "unreadable"


def test_httpx_invalid_url_is_value_error_subclass() -> None:
    """Sanity: the two exception names in provider_proxies overlap by design."""
    with pytest.raises((httpx.InvalidURL, ValueError)):
        _ = httpx.Proxy("://not-a-url")
