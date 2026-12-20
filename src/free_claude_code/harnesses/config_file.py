"""Atomic text-file replacement for local client configuration."""

import json
import os
import stat
import tempfile
from pathlib import Path

import json5

from free_claude_code.core.json_types import JsonObject, JsonValue


def xdg_config_home(home: Path) -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", ""))
    return root if root.is_absolute() else home / ".config"


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    document: JsonObject = {}
    for key, value in pairs:
        if key in document:
            raise ValueError("Duplicate configuration key")
        document[key] = value
    return document


def _reject_constant(value: str) -> JsonValue:
    raise ValueError("Nonfinite configuration value")


def read_json(path: Path) -> JsonValue:
    """Decode native JSON/JSON5 without duplicate or nonfinite values."""
    source = path.read_text(encoding="utf-8-sig")
    try:
        document: JsonValue = json.loads(
            source, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except json.JSONDecodeError:
        document = json5.loads(source, allow_duplicate_keys=False)
    _ = json.dumps(document, allow_nan=False)
    return document


def ensure_private_permissions(path: Path) -> None:
    """Restrict POSIX access; Windows files inherit their profile directory ACL."""
    if os.name != "nt" and stat.S_IMODE(path.stat().st_mode) != 0o600:
        path.chmod(0o600)


def atomic_write_text(path: Path, content: str, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    target_mode: int | None = None
    try:
        if path.exists():
            target_mode = stat.S_IMODE(path.stat().st_mode)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            _ = output.write(content)
            output.flush()
            os.fsync(output.fileno())
        if private and os.name != "nt":
            ensure_private_permissions(temporary)
            target_mode = 0o600
        elif target_mode is not None:
            temporary.chmod(target_mode)
        try:
            temporary.replace(path)
        except PermissionError:
            if os.name != "nt":
                raise
            if path.exists():
                path.chmod(stat.S_IWRITE | stat.S_IREAD)
            try:
                temporary.replace(path)
            except PermissionError:
                if path.exists() and target_mode is not None:
                    path.chmod(target_mode)
                raise
        if target_mode is not None and path.exists():
            path.chmod(target_mode)
    finally:
        if temporary is not None and temporary.exists():
            # Windows cannot delete a temporary file after copying a read-only mode.
            temporary.chmod(stat.S_IRUSR | stat.S_IWUSR)
            temporary.unlink()
