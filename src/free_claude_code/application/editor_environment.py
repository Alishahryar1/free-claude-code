"""Read-only discovery of local editor histories, skills, and MCP metadata."""

import hashlib
import os
import re
import shlex
import shutil
import tomllib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import unquote, urlsplit

import yaml

from free_claude_code.core.json_types import JsonObject, load_json_value

_MAX_CONFIG_BYTES = 1_048_576
_MAX_HISTORY_FILES = 400
_MAX_JSONL_LINES = 80
_MAX_JSONL_LINE_CHARS = 131_072
_MAX_SKILL_HEADER_BYTES = 8192
_MAX_ARTIFACT_BYTES = 524_288
_SECRET_TEXT = re.compile(
    r"(?i)\b(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|token|password|secret)"
    r"(\s*[:=]\s*)([^\s,;\"']+)"
)


@dataclass(frozen=True, slots=True)
class EditorAdapter:
    id: str
    name: str
    detect: Callable[[], bool]
    discover: Callable[[Path | None], list[JsonObject]]
    native_resume: bool = False


def _home() -> Path:
    return Path.home()


def _xdg_config() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", _home() / ".config"))


def _xdg_data() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", _home() / ".local/share"))


def _vscode_user_roots() -> tuple[Path, ...]:
    if os.name == "nt":
        appdata = Path(os.environ.get("APPDATA", _home() / "AppData/Roaming"))
        base = appdata
    elif os.uname().sysname == "Darwin":
        base = _home() / "Library/Application Support"
    else:
        base = _xdg_config()
    return tuple(
        base / product / "User" for product in ("Code", "Code - Insiders", "VSCodium")
    )


def _safe_json(path: Path) -> object | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > _MAX_CONFIG_BYTES:
            return None
        return load_json_value(path.read_text(encoding="utf-8"))
    except OSError, UnicodeError, ValueError, TypeError:
        return None


def _safe_toml(path: Path) -> object | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > _MAX_CONFIG_BYTES:
            return None
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except OSError, tomllib.TOMLDecodeError:
        return None


def _safe_yaml(path: Path) -> object | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > _MAX_CONFIG_BYTES:
            return None
        return cast(object, yaml.safe_load(path.read_text(encoding="utf-8")))
    except OSError, UnicodeError, yaml.YAMLError, ValueError, TypeError:
        return None


def _json_mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    return cast(Mapping[str, object], value)


def _walk_files(
    root: Path, pattern: str, *, limit: int = _MAX_HISTORY_FILES
) -> Iterator[Path]:
    if root.is_symlink() or not root.is_dir():
        return
    yielded = 0
    visited = 0
    root_depth = len(root.parts)
    try:
        for directory, children, files in os.walk(root, followlinks=False):
            current = Path(directory)
            visited += 1
            if visited > 10_000:
                return
            if len(current.parts) - root_depth >= 8:
                children.clear()
            else:
                children[:] = [
                    child for child in children if not (current / child).is_symlink()
                ]
            for name in files:
                path = current / name
                if path.is_symlink() or not path.match(pattern):
                    continue
                yield path
                yielded += 1
                if yielded >= limit:
                    return
    except OSError:
        return


def _text_from(value: object, *, depth: int = 0) -> str:
    if depth > 5:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        items = cast(list[object], value)
        return "\n".join(
            text for item in items if len(text := _text_from(item, depth=depth + 1)) > 0
        )
    mapping = _json_mapping(value)
    if mapping is not None:
        for key in ("text", "content", "message", "parts", "input"):
            if key in mapping:
                text = _text_from(mapping[key], depth=depth + 1)
                if len(text) > 0:
                    return text
    return ""


def _short_title(value: str, fallback: str) -> str:
    cleaned = " ".join(
        char for char in value.replace("\x00", " ").split() if len(char) > 0
    )
    return cleaned[:120] if len(cleaned) > 0 else fallback


def _path_id(editor_id: str, path: Path) -> str:
    digest = hashlib.sha256(f"{editor_id}\0{path}".encode()).hexdigest()[:32]
    return f"{editor_id}:{digest}"


def _jsonl_records(path: Path) -> list[JsonObject]:
    try:
        if path.is_symlink():
            return []
        records: list[JsonObject] = []
        with path.open(encoding="utf-8") as stream:
            for _ in range(_MAX_JSONL_LINES):
                line = stream.readline(_MAX_JSONL_LINE_CHARS + 1)
                if len(line) == 0:
                    break
                if len(line) > _MAX_JSONL_LINE_CHARS:
                    while len(line) > 0 and not line.endswith("\n"):
                        line = stream.readline(_MAX_JSONL_LINE_CHARS + 1)
                    continue
                try:
                    value = load_json_value(line)
                except ValueError, TypeError:
                    continue
                if isinstance(value, dict):
                    records.append(value)
        return records
    except OSError, UnicodeError:
        return []


def _first_user_text(records: list[JsonObject]) -> str:
    for record in records:
        kind = record.get("type")
        if kind == "user":
            text = _text_from(record.get("message", record.get("content")))
            if len(text) > 0:
                return text
        payload = record.get("payload")
        if isinstance(payload, dict):
            if payload.get("role") == "user":
                text = _text_from(payload.get("content", payload.get("message")))
                if len(text) > 0:
                    return text
            if payload.get("type") == "user_message":
                text = _text_from(payload.get("message"))
                if len(text) > 0:
                    return text
    return ""


def _jsonl_session(
    editor_id: str,
    editor_name: str,
    path: Path,
    records: list[JsonObject],
) -> JsonObject:
    metadata: Mapping[str, object] = {}
    for record in records:
        if record.get("type") in {"session_meta", "session"}:
            candidate = record.get("payload", record)
            if isinstance(candidate, dict):
                metadata = candidate
                break
    cwd_value = metadata.get("cwd")
    cwd = cwd_value if isinstance(cwd_value, str) else ""
    if len(cwd) == 0:
        for record in records:
            for source in (record, record.get("payload")):
                if isinstance(source, dict):
                    candidate = source.get("cwd")
                    if isinstance(candidate, str) and len(candidate) > 0:
                        cwd = candidate
                        break
            if len(cwd) > 0:
                break
    title = _short_title(_first_user_text(records), f"{editor_name} session")
    try:
        updated_at = int(path.stat().st_mtime * 1000)
    except OSError:
        updated_at = 0
    return {
        "id": _path_id(editor_id, path),
        "editor_id": editor_id,
        "editor_name": editor_name,
        "title": title,
        "cwd": cwd,
        "updated_at": updated_at,
        "source_path": str(path),
        "read_only": True,
        "can_resume": False,
        "prompt_editor": editor_name,
    }


def _discover_jsonl(
    editor_id: str,
    editor_name: str,
    root: Path,
    project_path: Path | None = None,
) -> list[JsonObject]:
    sessions = [
        _jsonl_session(editor_id, editor_name, path, records)
        for path in _walk_files(root, "*.jsonl")
        if len(records := _jsonl_records(path)) > 0
    ]
    return sessions


def _discover_claude(project_path: Path | None) -> list[JsonObject]:
    return _discover_jsonl("claude_code", "Claude Code", _home() / ".claude/projects")


def _discover_codex(project_path: Path | None) -> list[JsonObject]:
    return _discover_jsonl("codex", "Codex", _home() / ".codex/sessions")


def _discover_opencode(project_path: Path | None) -> list[JsonObject]:
    root = _xdg_data() / "opencode/storage/session"
    sessions: list[JsonObject] = []
    for path in _walk_files(root, "*.json"):
        value = _json_mapping(_safe_json(path))
        if value is None:
            continue
        identifier = value.get("id")
        if not isinstance(identifier, str):
            continue
        directory = value.get("directory")
        time_value = _json_mapping(value.get("time"))
        updated = time_value.get("updated") if time_value is not None else None
        try:
            file_updated = int(path.stat().st_mtime * 1000)
        except OSError:
            file_updated = 0
        sessions.append(
            {
                "id": _path_id("opencode", path),
                "editor_id": "opencode",
                "editor_name": "OpenCode",
                "title": _short_title(str(value.get("title", "")), "OpenCode session"),
                "cwd": directory if isinstance(directory, str) else "",
                "updated_at": updated if isinstance(updated, int) else file_updated,
                "source_path": str(path),
                "read_only": True,
                "can_resume": False,
                "prompt_editor": "OpenCode",
            }
        )
    return sessions


def _workspace_path(session_path: Path) -> str:
    workspace_file = session_path.parent.parent / "workspace.json"
    value = _json_mapping(_safe_json(workspace_file))
    if value is None:
        return ""
    folder = value.get("folder")
    if not isinstance(folder, str):
        return ""
    parsed = urlsplit(folder)
    if parsed.scheme != "file":
        return folder
    decoded_path = unquote(parsed.path)
    if len(parsed.netloc) > 0 and parsed.netloc != "localhost":
        return f"//{parsed.netloc}{decoded_path}"
    if re.match(r"^/[A-Za-z]:/", decoded_path) is not None:
        return decoded_path[1:]
    return decoded_path


def _discover_vscode(project_path: Path | None) -> list[JsonObject]:
    sessions: list[JsonObject] = []
    scanned_files = 0
    for user_root in _vscode_user_roots():
        storage = user_root / "workspaceStorage"
        if storage.is_symlink() or not storage.is_dir():
            continue
        try:
            workspace_dirs = os.scandir(storage)
        except OSError:
            continue
        with workspace_dirs:
            scanned_workspaces = 0
            for workspace in workspace_dirs:
                if scanned_files >= _MAX_HISTORY_FILES or scanned_workspaces >= 10_000:
                    break
                scanned_workspaces += 1
                try:
                    if not workspace.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                chat_sessions = Path(workspace.path) / "chatSessions"
                remaining = _MAX_HISTORY_FILES - scanned_files
                for path in _walk_files(chat_sessions, "*.json", limit=remaining):
                    scanned_files += 1
                    if path.parent.name != "chatSessions":
                        continue
                    value = _json_mapping(_safe_json(path))
                    if value is None:
                        continue
                    title = value.get("title")
                    if not isinstance(title, str) or len(title) == 0:
                        title = value.get("name")
                    try:
                        updated_at = int(path.stat().st_mtime * 1000)
                    except OSError:
                        updated_at = 0
                    sessions.append(
                        {
                            "id": _path_id("vscode_copilot", path),
                            "editor_id": "vscode_copilot",
                            "editor_name": "VS Code / Copilot",
                            "title": _short_title(
                                title if isinstance(title, str) else "", "VS Code chat"
                            ),
                            "cwd": _workspace_path(path),
                            "updated_at": updated_at,
                            "source_path": str(path),
                            "read_only": True,
                            "can_resume": False,
                            "prompt_editor": "VS Code / Copilot",
                        }
                    )
    return sessions


def _cline_roots() -> tuple[Path, ...]:
    return tuple(
        root / "globalStorage/saoudrizwan.claude-dev/tasks/tasks_metadata.json"
        for root in _vscode_user_roots()
    )


def _discover_cline(project_path: Path | None) -> list[JsonObject]:
    sessions: list[JsonObject] = []
    for metadata_path in _cline_roots():
        value = _safe_json(metadata_path)
        if isinstance(value, list):
            entries: list[object] | None = cast(list[object], value)
        else:
            mapping = _json_mapping(value)
            raw_entries = mapping.get("tasks") if mapping is not None else None
            entries = (
                cast(list[object], raw_entries)
                if isinstance(raw_entries, list)
                else None
            )
        if not isinstance(entries, list):
            continue
        for entry in entries[:_MAX_HISTORY_FILES]:
            entry = _json_mapping(entry)
            if entry is None:
                continue
            identifier = entry.get("taskId")
            if not bool(identifier):
                identifier = entry.get("id")
            if (
                not isinstance(identifier, str)
                or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identifier) is None
            ):
                continue
            task_path = metadata_path.parent / identifier / "ui_messages.json"
            if task_path.is_symlink() or not task_path.is_file():
                continue
            title = entry.get("title")
            if not bool(title):
                title = entry.get("task")
            timestamp = entry.get("ts")
            cwd = entry.get("cwd")
            sessions.append(
                {
                    "id": _path_id("cline", task_path),
                    "editor_id": "cline",
                    "editor_name": "Cline",
                    "title": _short_title(
                        title if isinstance(title, str) else "", "Cline task"
                    ),
                    "cwd": cwd if isinstance(cwd, str) else "",
                    "updated_at": timestamp if isinstance(timestamp, int) else 0,
                    "source_path": str(task_path),
                    "read_only": True,
                    "can_resume": False,
                    "prompt_editor": "Cline",
                }
            )
    return sessions


def _discover_continue(project_path: Path | None) -> list[JsonObject]:
    root = _home() / ".continue/sessions"
    sessions: list[JsonObject] = []
    for path in _walk_files(root, "*.json"):
        value = _json_mapping(_safe_json(path))
        if value is None:
            continue
        identifier = value.get("sessionId")
        if not bool(identifier):
            identifier = value.get("id")
        if not isinstance(identifier, str):
            continue
        title = value.get("title")
        if not bool(title):
            title = value.get("name")
        cwd = value.get("workspaceDirectory")
        try:
            updated_at = int(path.stat().st_mtime * 1000)
        except OSError:
            updated_at = 0
        sessions.append(
            {
                "id": _path_id("continue", path),
                "editor_id": "continue",
                "editor_name": "Continue",
                "title": _short_title(
                    title if isinstance(title, str) else "", "Continue session"
                ),
                "cwd": cwd if isinstance(cwd, str) else "",
                "updated_at": updated_at,
                "source_path": str(path),
                "read_only": True,
                "can_resume": False,
                "prompt_editor": "Continue",
            }
        )
    return sessions


def _discover_aider(project_path: Path | None) -> list[JsonObject]:
    if project_path is None:
        return []
    history = project_path / ".aider.chat.history.md"
    if history.is_symlink() or not history.is_file():
        return []
    try:
        updated_at = int(history.stat().st_mtime * 1000)
    except OSError:
        updated_at = 0
    return [
        {
            "id": _path_id("aider", history),
            "editor_id": "aider",
            "editor_name": "Aider",
            "title": "Aider chat history",
            "cwd": str(project_path),
            "updated_at": updated_at,
            "source_path": str(history),
            "read_only": True,
            "can_resume": False,
            "prompt_editor": "Aider",
        }
    ]


def _detect_bin(*names: str) -> bool:
    return any(shutil.which(name) for name in names)


def _adapter_installed(editor_id: str) -> bool:
    home = _home()
    return {
        "claude_code": _detect_bin("claude") or (home / ".claude").is_dir(),
        "codex": _detect_bin("codex") or (home / ".codex").is_dir(),
        "opencode": _detect_bin("opencode") or (_xdg_config() / "opencode").is_dir(),
        "vscode_copilot": _detect_bin("code", "code-insiders", "codium")
        or any(root.is_dir() for root in _vscode_user_roots()),
        "cline": any(path.is_file() for path in _cline_roots()),
        "continue": (home / ".continue").is_dir(),
        "aider": _detect_bin("aider"),
    }[editor_id]


_EDITOR_ADAPTERS = (
    EditorAdapter(
        "claude_code",
        "Claude Code",
        lambda: _adapter_installed("claude_code"),
        _discover_claude,
    ),
    EditorAdapter(
        "codex", "Codex", lambda: _adapter_installed("codex"), _discover_codex
    ),
    EditorAdapter(
        "opencode",
        "OpenCode",
        lambda: _adapter_installed("opencode"),
        _discover_opencode,
    ),
    EditorAdapter(
        "vscode_copilot",
        "VS Code / Copilot",
        lambda: _adapter_installed("vscode_copilot"),
        _discover_vscode,
    ),
    EditorAdapter(
        "cline", "Cline", lambda: _adapter_installed("cline"), _discover_cline
    ),
    EditorAdapter(
        "continue",
        "Continue",
        lambda: _adapter_installed("continue"),
        _discover_continue,
    ),
    EditorAdapter(
        "aider", "Aider", lambda: _adapter_installed("aider"), _discover_aider
    ),
)


def discover_editor_sessions(project_path: str | None = None) -> list[JsonObject]:
    """Return bounded read-only session metadata from known local editor stores."""

    project = _validated_project(project_path)
    sessions = [
        session for adapter in _EDITOR_ADAPTERS for session in adapter.discover(project)
    ]
    sessions.sort(
        key=lambda session: (
            -(
                session.get("updated_at")
                if isinstance(session.get("updated_at"), int)
                else 0
            ),
            str(session.get("editor_id", "")),
            str(session.get("id", "")),
        )
    )
    return sessions[:_MAX_HISTORY_FILES]


def read_editor_session(
    session_id: str, project_path: str | None = None
) -> JsonObject | None:
    """Read an imported history only after an explicit detail request."""

    session = next(
        (
            item
            for item in discover_editor_sessions(project_path)
            if item.get("id") == session_id
        ),
        None,
    )
    if session is None:
        return None
    directory = session.get("cwd")
    plans = _project_plans(
        _validated_project(directory if isinstance(directory, str) else None)
    )
    session = {**session, "plans": plans}
    path_value = session.get("source_path")
    if not isinstance(path_value, str):
        return None
    path = Path(path_value)
    try:
        if path.is_symlink() or not path.is_file():
            return None
        size = path.stat().st_size
        if size > _MAX_ARTIFACT_BYTES:
            return {
                **session,
                "content": None,
                "message": "This history file is too large to display here.",
            }
        return {
            **session,
            "content": path.read_text(encoding="utf-8", errors="replace"),
            "message": None,
        }
    except OSError:
        return None


def _validated_project(value: str | None) -> Path | None:
    if value is None or value == "":
        return None
    try:
        path = Path(value).expanduser().resolve(strict=True)
        return path if path.is_dir() else None
    except OSError:
        return None


def resolve_project_path(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    path = _validated_project(value)
    if path is None:
        raise ValueError("Project folder does not exist or is not accessible.")
    return str(path)


def _skill_roots(project: Path | None) -> tuple[tuple[Path, str, str], ...]:
    global_roots = (
        (_home() / ".claude/skills", "claude_code", "global"),
        (_home() / ".codex/skills", "codex", "global"),
        (_home() / ".agents/skills", "shared", "global"),
        (_xdg_config() / "opencode/skills", "opencode", "global"),
        (_home() / ".continue/skills", "continue", "global"),
        (_home() / ".cline/skills", "cline", "global"),
    )
    project_roots = (
        (
            (
                project / ".claude/skills",
                "claude_code",
                "project",
            ),
            (project / ".agents/skills", "shared", "project"),
            (project / ".github/skills", "vscode_copilot", "project"),
            (project / ".continue/skills", "continue", "project"),
            (project / ".cline/skills", "cline", "project"),
        )
        if project is not None
        else ()
    )
    return (*global_roots, *project_roots)


def _skill_metadata(path: Path) -> tuple[str | None, str | None]:
    try:
        if path.is_symlink() or not path.is_file():
            return None, None
        with path.open("rb") as stream:
            content = stream.read(_MAX_SKILL_HEADER_BYTES).decode(
                "utf-8", errors="replace"
            )
    except OSError:
        return None, None
    lines = content.splitlines()
    if len(lines) == 0 or lines[0].strip() != "---":
        return None, None
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, separator, raw = line.partition(":")
        if len(separator) > 0 and key.strip() in {"name", "description"}:
            value = raw.strip().strip("\"'").replace("\x00", " ")
            value = " ".join(value.split())
            fields[key.strip()] = _SECRET_TEXT.sub(r"\1\2[redacted]", value)[:256]
    return fields.get("name"), fields.get("description")


def _scan_skills(project: Path | None, warnings: list[str]) -> list[JsonObject]:
    skills: list[JsonObject] = []
    seen: set[Path] = set()
    for root, editor_id, scope in _skill_roots(project):
        if root.is_symlink() or not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir(), key=lambda path: path.name.casefold())
        except OSError:
            warnings.append(f"Could not list skills in {root}.")
            continue
        for child in children[:200]:
            if child.is_symlink() or not child.is_dir():
                continue
            skill_file = child / "SKILL.md"
            if skill_file in seen:
                continue
            if skill_file.exists() and skill_file.is_symlink():
                warnings.append(f"Skipped linked skill metadata at {skill_file}.")
                continue
            name, description = _skill_metadata(skill_file)
            if name is None and not skill_file.is_file():
                continue
            seen.add(skill_file)
            skills.append(
                {
                    "name": name if name is not None and name != "" else child.name,
                    "description": description,
                    "editor_id": editor_id,
                    "scope": scope,
                    "location": str(skill_file),
                }
            )
    return skills


def _server_entries(value: object) -> Mapping[str, object]:
    mapping = _json_mapping(value)
    if mapping is None:
        return {}
    for key in ("mcpServers", "mcp_servers", "mcp", "servers"):
        candidate = _json_mapping(mapping.get(key))
        if candidate is not None:
            return candidate
    return {}


def _endpoint_host(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
        return parsed.hostname
    except ValueError:
        return None


def _mcp_entries_from_config(
    path: Path,
    *,
    editor_id: str,
    scope: str,
    format: str = "json",
    warnings: list[str] | None = None,
) -> list[JsonObject]:
    value = (
        _safe_toml(path)
        if format == "toml"
        else _safe_yaml(path)
        if format == "yaml"
        else _safe_json(path)
    )
    value = _json_mapping(value)
    if value is None:
        try:
            exists = path.exists() and not path.is_symlink()
        except OSError:
            exists = False
        if exists and warnings is not None:
            warnings.append(f"Could not read supported MCP metadata in {path}.")
        return []
    servers = _server_entries(value)
    entries: list[JsonObject] = []
    for name, config in servers.items():
        if (
            not isinstance(name, str)
            or len(name.strip()) == 0
            or len(name) > 128
            or any(ord(char) < 32 for char in name)
        ):
            continue
        config_mapping = _json_mapping(config)
        config = config_mapping if config_mapping is not None else {}
        command = config.get("command")
        declared_transport = config.get("type")
        transport = (
            declared_transport
            if isinstance(declared_transport, str)
            and declared_transport in {"stdio", "remote", "http", "sse"}
            else "stdio"
            if bool(command)
            else "remote"
        )
        host = _endpoint_host(config.get("url"))
        try:
            command_name = (
                Path(shlex.split(command)[0]).name
                if isinstance(command, str) and len(command.strip()) > 0
                else None
            )
        except ValueError:
            command_name = None
        entries.append(
            {
                "name": name,
                "editor_id": editor_id,
                "scope": scope,
                "location": str(path),
                "transport": transport[:32],
                "command": command_name,
                "host": host,
            }
        )
    return entries


def _mcp_config_paths(
    project: Path | None,
) -> tuple[tuple[Path, str, str, str], ...]:
    global_configs = [
        (_home() / ".claude.json", "claude_code", "global", "json"),
        (_home() / ".claude/settings.json", "claude_code", "global", "json"),
        (_home() / ".claude/settings.local.json", "claude_code", "global", "json"),
        (_home() / ".codex/config.toml", "codex", "global", "toml"),
        (_xdg_config() / "opencode/opencode.json", "opencode", "global", "json"),
        (_home() / ".opencode/opencode.json", "opencode", "global", "json"),
        (_home() / ".continue/config.yaml", "continue", "global", "yaml"),
        (_home() / ".continue/config.yml", "continue", "global", "yaml"),
    ]
    for user_root in _vscode_user_roots():
        global_configs.append(
            (user_root / "settings.json", "vscode_copilot", "global", "json")
        )
        global_configs.append(
            (
                user_root
                / "globalStorage/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
                "cline",
                "global",
                "json",
            )
        )
    project_configs: list[tuple[Path, str, str, str]] = []
    if project is not None:
        project_configs.extend(
            [
                (project / ".mcp.json", "claude_code", "project", "json"),
                (project / ".claude/settings.json", "claude_code", "project", "json"),
                (project / ".codex/config.toml", "codex", "project", "toml"),
                (project / ".vscode/mcp.json", "vscode_copilot", "project", "json"),
                (project / "opencode.json", "opencode", "project", "json"),
                (project / ".continue/config.yaml", "continue", "project", "yaml"),
                (project / ".continue/config.yml", "continue", "project", "yaml"),
                (project / ".cline/mcp.json", "cline", "project", "json"),
            ]
        )
    return (*global_configs, *project_configs)


def _scan_mcp(project: Path | None, warnings: list[str]) -> list[JsonObject]:
    entries: list[JsonObject] = []
    seen: set[tuple[str, str, str]] = set()
    for path, editor_id, scope, config_format in _mcp_config_paths(project):
        for item in _mcp_entries_from_config(
            path,
            editor_id=editor_id,
            scope=scope,
            format=config_format,
            warnings=warnings,
        ):
            key = (editor_id, str(item["scope"]), str(item["name"]))
            if key not in seen:
                seen.add(key)
                entries.append(item)
    return entries


def _project_plans(project: Path | None) -> list[JsonObject]:
    paths: list[tuple[Path, str]] = [(_home() / ".claude/plans", "global")]
    if project is not None:
        paths.extend(
            (project / plan_directory, "project")
            for plan_directory in (".claude/plans", ".agents/plans", "plans")
        )
    plans: list[JsonObject] = []
    for root, scope in paths:
        if root.is_symlink() or not root.is_dir():
            continue
        try:
            for path in sorted(root.glob("*.md"))[:100]:
                if path.is_symlink() or not path.is_file():
                    continue
                plans.append(
                    {
                        "id": _path_id("plan", path),
                        "name": path.stem,
                        "location": str(path),
                        "scope": scope,
                    }
                )
        except OSError:
            continue
    return plans


def read_project_artifact(
    project_path: str | None, artifact_id: str
) -> JsonObject | None:
    project = _validated_project(project_path)
    artifact = next(
        (item for item in _project_plans(project) if item.get("id") == artifact_id),
        None,
    )
    if artifact is None:
        return None
    location = artifact.get("location")
    if not isinstance(location, str):
        return None
    path = Path(location)
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > _MAX_ARTIFACT_BYTES:
            return {**artifact, "content": None, "message": "Plan file is too large."}
        return {
            **artifact,
            "content": path.read_text(encoding="utf-8", errors="replace"),
            "message": None,
        }
    except OSError:
        return None


def environment_snapshot(project_path: str | None = None) -> JsonObject:
    """Return local inventory metadata without exposing config secrets."""

    project = _validated_project(project_path)
    warnings: list[str] = []
    sessions = discover_editor_sessions(str(project) if project is not None else None)
    session_counts: dict[str, int] = {}
    for session in sessions:
        editor_id = session.get("editor_id")
        if isinstance(editor_id, str):
            session_counts[editor_id] = session_counts.get(editor_id, 0) + 1
    editors = [
        {
            "id": adapter.id,
            "name": adapter.name,
            "installed": adapter.detect(),
            "history_count": session_counts.get(adapter.id, 0),
            "history_status": "available"
            if session_counts.get(adapter.id, 0) > 0
            else "no supported local history found",
            "native_resume": adapter.native_resume,
            "session_source": "read-only local history",
        }
        for adapter in _EDITOR_ADAPTERS
    ]
    return {
        "editors": editors,
        "skills": _scan_skills(project, warnings),
        "mcp_servers": _scan_mcp(project, warnings),
        "plans": _project_plans(project),
        "project_path": str(project) if project is not None else None,
        "warnings": warnings,
    }


def editor_session_by_id(
    session_id: str, project_path: str | None = None
) -> JsonObject | None:
    if not isinstance(session_id, str) or len(session_id) > 64:
        return None
    return read_editor_session(session_id, project_path)


def editor_session_source_exists(editor_id: str) -> bool:
    """Expose whether this adapter has any locally discoverable history."""

    return any(
        adapter.id == editor_id and adapter.detect() for adapter in _EDITOR_ADAPTERS
    )
