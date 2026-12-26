"""Read and update the standard global Claude Code settings for VS Code."""

import json
import os
import sys
from pathlib import Path
from typing import cast

from free_claude_code.config.server_urls import same_proxy_url
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.text import text_or
from free_claude_code.harnesses.claude import HOST_MANAGED, claude_ide_values
from free_claude_code.harnesses.config_file import (
    atomic_write_text,
    read_json,
    xdg_config_home,
)

_ENV = "claudeCode.environmentVariables"
_LOGIN = "claudeCode.disableLoginPrompt"


def settings_path() -> Path:
    """Locate the current user's standard native VS Code settings."""
    home = Path.home()
    if sys.platform == "win32":
        root = Path(text_or(os.environ.get("APPDATA"), home / "AppData/Roaming"))
    elif sys.platform == "darwin":
        root = home / "Library/Application Support"
    else:
        root = xdg_config_home(home)
    return root / "Code/User/settings.json"


def _read_object(path: Path) -> JsonObject:
    try:
        document = read_json(path)
    except FileNotFoundError:
        return {}
    if not isinstance(document, dict):
        raise ValueError("Settings must be an object")
    return document


def _read(path: Path, names: set[str]) -> tuple[JsonObject, list[JsonObject]]:
    document = _read_object(path)
    entries = document.get(_ENV, [])
    if not isinstance(entries, list):
        raise ValueError(
            f"{_ENV} must be an array of objects with string name and value entries"
        )
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(
                f"{_ENV} entries must be objects with string name and string value fields"
            )
        if not isinstance(entry.get("name"), str) or not isinstance(
            entry.get("value"), str
        ):
            raise ValueError(
                f"{_ENV} entries must use string name and string value fields"
            )
        name = entry["name"]
        if name in names and name in seen:
            raise ValueError(f"Duplicate integration environment entry in {_ENV}")
        seen.add(name)
    return document, cast(list[JsonObject], entries)


def _connected(
    document: JsonObject, entries: list[JsonObject], values: dict[str, str]
) -> bool:
    environment = {entry["name"]: entry["value"] for entry in entries}
    return (
        document.get(_LOGIN) is True
        and same_proxy_url(
            environment.get("ANTHROPIC_BASE_URL"), values["ANTHROPIC_BASE_URL"]
        )
        and environment.get("ANTHROPIC_AUTH_TOKEN") == values["ANTHROPIC_AUTH_TOKEN"]
        and environment.get("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY") == "1"
    )


def _connect(
    path: Path,
    document: JsonObject,
    entries: list[JsonObject],
    values: dict[str, str],
) -> bool:
    before = json.dumps(document, allow_nan=False)
    document[_LOGIN] = True
    entries[:] = [entry for entry in entries if entry["name"] != HOST_MANAGED]
    remaining = dict(values)
    for entry in entries:
        name = cast(str, entry["name"])
        if name in remaining:
            entry["value"] = remaining.pop(name)
    entries.extend({"name": name, "value": value} for name, value in remaining.items())
    document[_ENV] = entries
    settings_changed = json.dumps(document, allow_nan=False) != before
    if settings_changed:
        atomic_write_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")
    return settings_changed


def refresh_connected(path: Path, proxy_root_url: str, auth_token: str) -> bool:
    """Apply current settings only to an existing connection, even from release one."""
    path = path.resolve()
    values = claude_ide_values(proxy_root_url, auth_token)
    document, entries = _read(path, set(values))
    if not _connected(document, entries, values):
        return False
    return _connect(path, document, entries, values)


def _disconnect(
    path: Path, document: JsonObject, entries: list[JsonObject], values: dict[str, str]
) -> None:
    before = json.dumps(document, allow_nan=False)
    _ = document.pop(_LOGIN, None)
    retained = [
        entry
        for entry in entries
        if entry["name"] not in values and entry["name"] != HOST_MANAGED
    ]
    if len(retained) != len(entries):
        if len(retained) > 0:
            document[_ENV] = retained
        else:
            _ = document.pop(_ENV, None)
    if json.dumps(document, allow_nan=False) != before:
        atomic_write_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")


def disconnect_existing(
    path: Path, proxy_root_url: str | None, auth_token: str | None
) -> bool:
    """Remove a recognized connection; stop cleanup when ownership is uncertain."""
    path = path.resolve()
    values = claude_ide_values(text_or(proxy_root_url, ""), text_or(auth_token, ""))
    document, entries = _read(path, set(values))
    environment = {entry["name"]: entry["value"] for entry in entries}
    matching_url = proxy_root_url is not None and same_proxy_url(
        environment.get("ANTHROPIC_BASE_URL"), proxy_root_url
    )
    matching_token = (
        auth_token is not None and environment.get("ANTHROPIC_AUTH_TOKEN") == auth_token
    )
    # Login and discovery preferences can change without changing the gateway.
    if matching_url and matching_token:
        _disconnect(path, document, entries, values)
        return True
    if (
        matching_url
        or matching_token
        or (
            document.get(_LOGIN) is True
            and environment.get("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY") == "1"
        )
    ):
        raise ValueError("Existing gateway connection identity cannot be confirmed")
    return False


def configure(
    path: Path,
    proxy_root_url: str,
    auth_token: str,
    connected: bool | None = None,
) -> JsonObject:
    """Inspect, connect, or disconnect; preserve unrelated values, not formatting."""
    path = path.resolve()
    values = claude_ide_values(proxy_root_url, auth_token)
    document, entries = _read(path, set(values))
    if connected is True:
        _ = _connect(path, document, entries, values)
    elif connected is False:
        _disconnect(path, document, entries, values)
    if connected is not None:
        document, entries = _read(path, set(values))
    result: JsonObject = {"connected": _connected(document, entries, values)}
    if connected is None:
        result["paths"] = {
            "vscode_settings": str(path),
        }
    return result
