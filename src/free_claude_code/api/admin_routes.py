"""Local admin UI routes and APIs."""

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from time import perf_counter

import httpx
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
)
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from loguru import logger
from pydantic import BaseModel, Field

from free_claude_code.application.connected_accounts import (
    ConnectedAccountLoginMode,
)
from free_claude_code.application.errors import ApplicationError
from free_claude_code.application.model_catalog import read_model_catalog
from free_claude_code.application.model_metadata import ProviderModelRefreshResult
from free_claude_code.config.admin.custom_providers import CustomProviderMutation
from free_claude_code.config.admin.manifest import FIELD_BY_KEY
from free_claude_code.config.errors import ConfigConflictError
from free_claude_code.config.paths import server_log_path
from free_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    ProviderAuthKind,
)
from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value
from free_claude_code.core.text import text_or
from free_claude_code.core.version import package_version
from free_claude_code.runtime.editor_environment import (
    discover_editor_sessions,
    editor_session_by_id,
    environment_snapshot,
    read_project_artifact,
    resolve_project_path,
)

from .admin_security import require_loopback_admin
from .dependencies import get_services
from .ports import ApiServices
from .request_ids import extract_fcc_launch_id
from .session_health import get_current_session_health_registry

router = APIRouter()

STATIC_DIR = Path(__file__).resolve().parent / "admin_static"
PACKAGE_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
_ADMIN_ASSET_VERSION_PLACEHOLDER = "__FCC_VERSION__"
_ADMIN_ASSET_MEDIA_TYPES = {
    ".js": "text/javascript",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}
_ADMIN_ASSET_FILENAMES = frozenset(
    {
        "admin.css",
        "admin.js",
        "appearance.css",
        "appearance.js",
        "form_controls.js",
        "app-icon.svg",
        "code_sessions.css",
        "code_sessions.js",
        "editor_history.js",
        "environment.js",
        "environment.css",
        "session_layout.css",
        "session_ui.js",
        "model_combobox.js",
        "api_key_editor.js",
        *(
            f"providers/{provider.logo_filename}"
            for provider in PROVIDER_CATALOG.values()
        ),
    }
)
_LOCAL_PROVIDER_CHECK_FAILURE_MESSAGE = (
    "Could not connect. Verify the URL and that the local provider is running."
)
_LOG_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;\"']+"),
    re.compile(
        r"(?i)\b(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|token|password|secret)"
        r"(\s*[:=]\s*)([^\s,;\"']+)"
    ),
    re.compile(r"(?i)([?&](?:api_key|access_token|token)=)[^&\s]+"),
)
_LOG_CONTEXT_FIELDS = frozenset(
    {
        "event",
        "provider_id",
        "model",
        "status_code",
        "outcome",
        "duration_ms",
        "failure_reason",
        "request_id",
        "fcc_launch_id",
        "claude_session_id",
        "wire_api",
        "state",
        "attempt",
        "retry_count",
    }
)


class AdminConfigPayload(BaseModel):
    """Partial config update submitted by the admin UI."""

    values: JsonObject = Field(default_factory=dict, repr=False)
    custom_provider: CustomProviderMutation | None = None


class ConnectedAccountLoginPayload(BaseModel):
    """Interactive connected-account login selection."""

    mode: ConnectedAccountLoginMode | None = None


class SessionHeartbeatPayload(BaseModel):
    """Heartbeat details sent by an FCC-managed terminal client."""

    client: str = Field(default="Terminal client", min_length=1, max_length=80)


def _asset_path(filename: str) -> Path:
    asset_dir = PACKAGE_ASSETS_DIR if filename == "app-icon.svg" else STATIC_DIR
    path = asset_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Admin asset not found")
    return path


def _asset_response(filename: str) -> FileResponse:
    path = _asset_path(filename)
    return FileResponse(path, media_type=_ADMIN_ASSET_MEDIA_TYPES[path.suffix])


def admin_page_response() -> HTMLResponse:
    template = _asset_path("index.html").read_text(encoding="utf-8")
    return HTMLResponse(
        template.replace(_ADMIN_ASSET_VERSION_PLACEHOLDER, package_version())
    )


@router.get("/admin", include_in_schema=False)
@router.get("/admin/model_config", include_in_schema=False)
@router.get("/admin/auto_prompter", include_in_schema=False)
@router.get("/admin/classifier_settings", include_in_schema=False)
@router.get("/admin/messaging", include_in_schema=False)
@router.get("/admin/integrations", include_in_schema=False)
@router.get("/admin/logs", include_in_schema=False)
@router.get("/admin/session-health", include_in_schema=False)
@router.get("/admin/environment", include_in_schema=False)
@router.get("/admin/editor-history", include_in_schema=False)
@router.get("/admin/editor-history/{session_id}", include_in_schema=False)
def admin_page(request: Request) -> HTMLResponse:
    require_loopback_admin(request)
    return admin_page_response()


@router.get("/admin/api/environment")
def get_editor_environment(
    request: Request,
    project_path: str | None = Query(default=None, max_length=4096),
) -> JsonObject:
    require_loopback_admin(request)
    try:
        normalized = resolve_project_path(project_path)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return environment_snapshot(normalized)


@router.get("/admin/api/environment/sessions")
def get_editor_sessions(
    request: Request,
    project_path: str | None = Query(default=None, max_length=4096),
) -> JsonObject:
    require_loopback_admin(request)
    try:
        project_path = resolve_project_path(project_path)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        "sessions": discover_editor_sessions(project_path),
        "project_path": project_path,
    }


@router.get("/admin/api/environment/sessions/{session_id}")
def get_editor_session(
    session_id: str,
    request: Request,
    project_path: str | None = Query(default=None, max_length=4096),
) -> JsonObject:
    require_loopback_admin(request)
    try:
        project_path = resolve_project_path(project_path)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    session = editor_session_by_id(session_id, project_path)
    if session is None:
        raise HTTPException(status_code=404, detail="Editor session not found.")
    return session


@router.get("/admin/api/environment/plans/{artifact_id}")
def get_project_plan(
    artifact_id: str,
    request: Request,
    project_path: str | None = Query(default=None, max_length=4096),
) -> JsonObject:
    require_loopback_admin(request)
    try:
        project_path = resolve_project_path(project_path)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    artifact = read_project_artifact(project_path, artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Project plan not found.")
    return artifact


@router.get("/admin/assets/{version}/{filename:path}", include_in_schema=False)
async def admin_asset(version: str, filename: str, request: Request) -> FileResponse:
    require_loopback_admin(request)
    if version != package_version() or filename not in _ADMIN_ASSET_FILENAMES:
        raise HTTPException(status_code=404, detail="Admin asset not found")
    return _asset_response(filename)


@router.get("/admin/api/config", response_model=None)
async def get_admin_config(
    request: Request, services: ApiServices = Depends(get_services)
) -> JsonObject:
    require_loopback_admin(request)
    return await services.admin.admin_config()


@router.post("/admin/api/config/apply", response_model=None)
async def apply_admin_config(
    payload: AdminConfigPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    require_loopback_admin(request)
    try:
        if payload.custom_provider is not None:
            return await services.admin.apply_admin_config(
                _filtered_values(payload.values), payload.custom_provider
            )
        return await services.admin.apply_admin_config(_filtered_values(payload.values))
    except ConfigConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.get("/admin/api/status", response_model=None)
async def admin_status(
    request: Request,
    response: Response,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    require_loopback_admin(request)
    # A local Admin page may reconnect after Apply changes the listening port.
    # The existing security check admits only loopback callers and origins.
    if (origin := request.headers.get("origin")) not in (None, ""):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
    return await services.admin.admin_status()


@router.get("/admin/api/logs")
def admin_logs(
    request: Request,
    limit: int = Query(default=250, ge=25, le=1000),
):
    require_loopback_admin(request)
    configured_path = os.environ.get("LOG_FILE")
    log_path = (
        Path(configured_path).expanduser()
        if configured_path is not None
        else server_log_path()
    )
    try:
        entries, cursor = _tail_log_snapshot(log_path, limit)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, detail="FCC server log file was not found."
        ) from None
    except OSError as exc:
        logger.error("Could not read FCC server log file ({})", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="FCC server log file could not be read."
        ) from None
    return _no_store({"entries": entries, "cursor": cursor})


@router.get("/admin/api/logs/stream")
def admin_logs_stream(
    request: Request,
    cursor: str = Query(min_length=1, max_length=128),
) -> StreamingResponse:
    require_loopback_admin(request)
    parsed_cursor = _parse_log_cursor(cursor)
    configured_path = os.environ.get("LOG_FILE")
    log_path = (
        Path(configured_path).expanduser()
        if configured_path is not None
        else server_log_path()
    )
    try:
        _ = log_path.stat()
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, detail="FCC server log file was not found."
        ) from None
    except OSError as exc:
        logger.error("Could not read FCC server log file ({})", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="FCC server log file could not be read."
        ) from None
    return StreamingResponse(
        _stream_log_entries(request, log_path, parsed_cursor),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/admin/api/session-health")
def admin_session_health(request: Request) -> JSONResponse:
    require_loopback_admin(request)
    return _no_store(get_current_session_health_registry().snapshot())


@router.post("/admin/api/session-health/heartbeat")
def session_health_heartbeat(
    payload: SessionHeartbeatPayload, request: Request
) -> JSONResponse:
    require_loopback_admin(request)
    launch_id = extract_fcc_launch_id(request.headers)
    if launch_id is None:
        raise HTTPException(status_code=400, detail="A valid launch ID is required.")
    client = payload.client.strip()
    if client == "":
        client = "Terminal client"
    get_current_session_health_registry().heartbeat(launch_id, client)
    return _no_store({"ok": True})


@router.delete("/admin/api/session-health/heartbeat")
def close_session_health_heartbeat(request: Request) -> JSONResponse:
    require_loopback_admin(request)
    launch_id = extract_fcc_launch_id(request.headers)
    if launch_id is None:
        raise HTTPException(status_code=400, detail="A valid launch ID is required.")
    get_current_session_health_registry().close(launch_id)
    return _no_store({"ok": True})


def _tail_log_entries(path: Path, limit: int) -> list[JsonObject]:
    entries, _ = _tail_log_snapshot(path, limit)
    return entries


def _tail_log_snapshot(path: Path, limit: int) -> tuple[list[JsonObject], str]:
    max_bytes = 2 * 1024 * 1024
    chunk_size = 64 * 1024
    chunks: list[bytes] = []
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        position = stream.tell()
        file_stat = os.fstat(stream.fileno())
        scanned = 0
        newline_count = 0
        while position > 0 and scanned < max_bytes and newline_count <= limit:
            size = min(chunk_size, position, max_bytes - scanned)
            position -= size
            stream.seek(position)
            chunk = stream.read(size)
            chunks.append(chunk)
            scanned += len(chunk)
            newline_count += chunk.count(b"\n")
    content = b"".join(reversed(chunks))
    base_offset = position
    if position > 0 and b"\n" in content:
        first_line_end = content.index(b"\n") + 1
        content = content[first_line_end:]
        base_offset += first_line_end
    last_line_end = content.rfind(b"\n") + 1
    complete_content = content[:last_line_end]
    stream_cursor = _format_log_cursor(file_stat, base_offset + len(complete_content))
    raw_lines = complete_content.splitlines(keepends=True)
    if len(raw_lines) > limit:
        skipped = raw_lines[:-limit]
        base_offset += sum(len(line) for line in skipped)
        raw_lines = raw_lines[-limit:]
    entries: list[JsonObject] = []
    line_offset = base_offset
    for raw_line in raw_lines:
        line_offset += len(raw_line)
        entry = _parse_log_entry(
            raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        )
        if entry is not None:
            entry["cursor"] = _format_log_cursor(file_stat, line_offset)
            entries.append(entry)
    return entries, stream_cursor


def _format_log_cursor(file_stat: os.stat_result, offset: int) -> str:
    return f"{file_stat.st_dev}:{file_stat.st_ino}:{offset}"


def _parse_log_cursor(cursor: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(\d+):(\d+):(\d+)", cursor)
    if match is None:
        raise HTTPException(status_code=400, detail="Invalid log cursor.")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _read_log_stream_chunk(
    path: Path, device: int, inode: int, offset: int
) -> tuple[bytes, bool]:
    with path.open("rb") as stream:
        file_stat = os.fstat(stream.fileno())
        if (
            file_stat.st_dev != device
            or file_stat.st_ino != inode
            or offset > file_stat.st_size
        ):
            return b"", True
        _ = stream.seek(offset)
        return stream.read(min(256 * 1024, file_stat.st_size - offset)), False


async def _stream_log_entries(
    request: Request, path: Path, cursor: tuple[int, int, int]
) -> AsyncIterator[str]:
    device, inode, offset = cursor
    pending = bytearray()
    pending_offset = offset
    last_keepalive = perf_counter()
    while not await request.is_disconnected():
        try:
            chunk, rotated = await asyncio.to_thread(
                _read_log_stream_chunk, path, device, inode, offset
            )
        except OSError as exc:
            logger.error("Could not continue FCC log stream ({})", type(exc).__name__)
            yield 'event: error\ndata: {"detail":"FCC log stream stopped."}\n\n'
            return
        if rotated:
            yield 'event: reset\ndata: {"reason":"log_file_changed"}\n\n'
            return
        if chunk != b"":
            offset += len(chunk)
            pending.extend(chunk)
            while True:
                try:
                    line_end = pending.index(b"\n")
                except ValueError:
                    break
                raw_line = bytes(pending[:line_end]).rstrip(b"\r")
                del pending[: line_end + 1]
                pending_offset += line_end + 1
                entry = _parse_log_entry(raw_line.decode("utf-8", errors="replace"))
                if entry is not None:
                    entry_cursor = f"{device}:{inode}:{pending_offset}"
                    entry["cursor"] = entry_cursor
                    payload = json.dumps(
                        {"entry": entry}, separators=(",", ":"), ensure_ascii=True
                    )
                    yield f"id: {entry_cursor}\nevent: log\ndata: {payload}\n\n"
            continue
        if perf_counter() - last_keepalive >= 10:
            yield ": keepalive\n\n"
            last_keepalive = perf_counter()
        await asyncio.sleep(0.25)


def _parse_log_entry(line: str) -> JsonObject | None:
    try:
        payload = load_json_value(line)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    record = payload.get("record")
    if not isinstance(record, dict):
        return None
    level = record.get("level")
    level_name = level.get("name") if isinstance(level, dict) else None
    timestamp = record.get("time")
    timestamp_text = timestamp.get("repr") if isinstance(timestamp, dict) else None
    name = record.get("name")
    function = record.get("function")
    source = ".".join(
        value for value in (name, function) if isinstance(value, str) and value
    )
    message = record.get("message")
    if not isinstance(level_name, str) or not isinstance(timestamp_text, str):
        return None
    if not isinstance(message, str):
        return None
    entry: JsonObject = {
        "timestamp": timestamp_text,
        "level": level_name,
        "source": source,
        "message": _redact_log_secrets(message),
    }
    extra = record.get("extra")
    if isinstance(extra, dict):
        for key in _LOG_CONTEXT_FIELDS:
            value = extra.get(key)
            if isinstance(value, str):
                entry[key] = _redact_log_secrets(value)
            elif isinstance(value, int | float | bool):
                entry[key] = value
    exception = record.get("exception")
    if isinstance(exception, dict):
        error_type = exception.get("type")
        error_value = exception.get("value")
        if isinstance(error_type, str):
            entry["error_type"] = error_type
        if isinstance(error_value, str):
            entry["error"] = _redact_log_secrets(error_value)
        formatted = payload.get("text")
        if isinstance(formatted, str) and "\n" in formatted:
            entry["traceback"] = _redact_log_secrets(formatted.split("\n", 1)[1])[
                :16_000
            ]
    return entry


def _redact_log_secrets(value: str) -> str:
    def replacement(match: re.Match[str]) -> str:
        if match.lastindex and match.lastindex >= 2:
            return f"{match.group(1)}{match.group(2)}[REDACTED]"
        return f"{match.group(1)}[REDACTED]"

    for pattern in _LOG_SECRET_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


@router.get("/admin/api/providers/{provider_id}/local-status", response_model=None)
async def local_provider_status(
    provider_id: str, request: Request, services: ApiServices = Depends(get_services)
) -> JsonObject:
    require_loopback_admin(request)
    descriptor = PROVIDER_CATALOG.get(provider_id)
    if descriptor is None or not descriptor.local:
        raise HTTPException(status_code=404, detail="Local provider not found")
    # Probe the endpoint model discovery calls, not the URL as typed.
    base_url = services.admin.local_api_base(provider_id)
    return await _check_local_provider(provider_id, text_or(base_url, ""))


@router.post("/admin/api/providers/{provider_id}/test", response_model=None)
async def test_provider(
    provider_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    require_loopback_admin(request)
    return await services.admin.test_provider(provider_id)


@router.get("/admin/api/providers/{provider_id}/auth")
async def connected_account_status(
    provider_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    _require_connected_account_provider(provider_id)
    status = await services.admin.connected_account_status(provider_id)
    return _no_store(status.as_dict())


@router.post("/admin/api/providers/{provider_id}/auth/login")
async def start_connected_account_login(
    provider_id: str,
    payload: ConnectedAccountLoginPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    _require_connected_account_provider(provider_id)
    account = await services.admin.connected_account_status(provider_id)
    mode = payload.mode if payload.mode is not None else account.default_login_mode
    if mode not in account.supported_login_modes:
        raise HTTPException(
            status_code=422,
            detail="Login mode is not supported by this provider.",
        )
    try:
        status = await services.admin.start_connected_account_login(provider_id, mode)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=(f"Could not start connected-account login ({type(exc).__name__})."),
        ) from exc
    return _no_store(status.as_dict())


@router.post("/admin/api/providers/{provider_id}/auth/cancel")
async def cancel_connected_account_login(
    provider_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    _require_connected_account_provider(provider_id)
    status = await services.admin.cancel_connected_account_login(provider_id)
    return _no_store(status.as_dict())


@router.delete("/admin/api/providers/{provider_id}/auth")
async def disconnect_connected_account(
    provider_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    _require_connected_account_provider(provider_id)
    status = await services.admin.disconnect_connected_account(provider_id)
    return _no_store(status.as_dict())


@router.get("/admin/api/models", response_model=None)
async def models(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    require_loopback_admin(request)
    return _model_options(services)


@router.get("/admin/api/integrations/claude-onboarding")
async def claude_onboarding_status(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.claude_onboarding_status)


@router.post("/admin/api/integrations/claude-onboarding/complete")
async def complete_claude_onboarding(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.complete_claude_onboarding)


@router.get("/admin/api/integrations/claude-vscode")
async def claude_vscode_status(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.claude_vscode_status)


@router.get("/admin/api/integrations/vscode-chat")
async def vscode_chat_status(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.vscode_chat_status)


@router.post("/admin/api/integrations/vscode-chat/connect")
async def connect_vscode_chat(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.connect_vscode_chat)


@router.post("/admin/api/integrations/vscode-chat/disconnect")
async def disconnect_vscode_chat(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.disconnect_vscode_chat)


@router.post("/admin/api/integrations/vscode-chat/refresh")
async def refresh_vscode_chat(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.refresh_vscode_chat)


@router.post("/admin/api/integrations/claude-vscode/connect")
async def connect_claude_vscode(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.connect_claude_vscode)


@router.post("/admin/api/integrations/claude-vscode/refresh")
async def refresh_claude_vscode(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.refresh_claude_vscode)


@router.post("/admin/api/integrations/claude-vscode/disconnect")
async def disconnect_claude_vscode(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.disconnect_claude_vscode)


@router.get("/admin/api/integrations/dsh-desktop")
async def dsh_desktop_status(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.dsh_desktop_status)


@router.post("/admin/api/integrations/dsh-desktop/connect")
async def connect_dsh_desktop(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.connect_dsh_desktop)


@router.post("/admin/api/integrations/dsh-desktop/disconnect")
async def disconnect_dsh_desktop(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.disconnect_dsh_desktop)


@router.post("/admin/api/integrations/dsh-desktop/refresh")
async def refresh_dsh_desktop(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.refresh_dsh_desktop)


@router.get("/admin/api/integrations/claude-desktop")
async def claude_desktop_status(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.claude_desktop_status)


@router.post("/admin/api/integrations/claude-desktop/connect")
async def connect_claude_desktop(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.connect_claude_desktop)


@router.post("/admin/api/integrations/claude-desktop/disconnect")
async def disconnect_claude_desktop(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.disconnect_claude_desktop)


@router.post("/admin/api/integrations/claude-desktop/refresh")
async def refresh_claude_desktop(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.refresh_claude_desktop)


@router.get("/admin/api/integrations/jetbrains-acp")
async def jetbrains_acp_status(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.jetbrains_acp_status)


@router.post("/admin/api/integrations/jetbrains-acp/connect")
async def connect_jetbrains_acp(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.connect_jetbrains_acp)


@router.post("/admin/api/integrations/jetbrains-acp/disconnect")
async def disconnect_jetbrains_acp(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.disconnect_jetbrains_acp)


@router.post("/admin/api/integrations/jetbrains-acp/refresh")
async def refresh_jetbrains_acp(
    request: Request, services: ApiServices = Depends(get_services)
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.refresh_jetbrains_acp)


@router.get("/admin/api/integrations/codex")
async def codex_integration_status(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.codex_integration_status)


@router.post("/admin/api/integrations/codex/connect")
async def connect_codex(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.connect_codex)


@router.post("/admin/api/integrations/codex/refresh")
async def refresh_codex_integration(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.refresh_codex_integration)


@router.post("/admin/api/integrations/codex/disconnect")
async def disconnect_codex(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JSONResponse:
    require_loopback_admin(request)
    return await _integration_response(services.integrations.disconnect_codex)


async def _integration_response(
    operation: Callable[[], Awaitable[JsonObject]],
) -> JSONResponse:
    try:
        return _no_store(await operation())
    except ApplicationError as exc:
        return JSONResponse(
            {"detail": exc.message},
            status_code=exc.status_code,
            headers={"Cache-Control": "no-store"},
        )


@router.post("/admin/api/models/refresh", response_model=None)
async def refresh_models(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> JsonObject:
    require_loopback_admin(request)
    result = await services.admin.refresh_models()
    return _model_options(services, refresh_result=result)


def _model_options(
    services: ApiServices,
    *,
    refresh_result: ProviderModelRefreshResult | None = None,
) -> JsonObject:
    catalog = read_model_catalog(services.requests)
    failed_provider_ids = (
        refresh_result.failed_provider_ids if refresh_result is not None else ()
    )
    return {
        "models": [model.provider_model_ref for model in catalog.models],
        "model_labels": {
            model.provider_model_ref: model.display_name for model in catalog.models
        },
        "failed_providers": list(failed_provider_ids),
    }


def _filtered_values(values: Mapping[str, JsonValue]) -> JsonObject:
    return {key: value for key, value in values.items() if key in FIELD_BY_KEY}


async def _check_local_provider(provider_id: str, base_url: str) -> JsonObject:
    path = "/models"
    clean_url = base_url.strip().rstrip("/")
    if clean_url == "":
        return {
            "provider_id": provider_id,
            "status": "missing_url",
            "label": "Missing URL",
            "base_url": base_url,
            "probe_path": path,
            "latency_ms": None,
            "error_type": None,
        }

    url = f"{clean_url}{path}"
    started = perf_counter()
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            response = await client.get(url)
        ok = 200 <= response.status_code < 300
        return {
            "provider_id": provider_id,
            "status": "reachable" if ok else "offline",
            "label": "Reachable" if ok else "Offline",
            "base_url": base_url,
            "status_code": response.status_code,
            "probe_path": path,
            "latency_ms": round((perf_counter() - started) * 1000, 2),
            "error_type": None if ok else "http_error",
        }
    except Exception as exc:
        logger.debug(
            "Admin local provider check failed: provider={} exc_type={}",
            provider_id,
            type(exc).__name__,
        )
        error_type, message = _local_provider_failure(exc)
        return {
            "provider_id": provider_id,
            "status": "offline",
            "label": "Offline",
            "base_url": base_url,
            "message": message,
            "probe_path": path,
            "latency_ms": round((perf_counter() - started) * 1000, 2),
            "error_type": error_type,
        }


def _local_provider_failure(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, httpx.TimeoutException):
        return (
            "timeout",
            "The local provider availability check timed out. Check that its server is responsive and retry.",
        )
    if isinstance(exc, (httpx.ConnectError, httpx.ProxyError)):
        return "connection_error", _LOCAL_PROVIDER_CHECK_FAILURE_MESSAGE
    if isinstance(exc, (httpx.InvalidURL, httpx.UnsupportedProtocol)):
        return (
            "invalid_url",
            "Check the local provider's HTTP or HTTPS base URL and port.",
        )
    if isinstance(exc, httpx.RequestError):
        return (
            "transport_error",
            "The connection ended before the availability check completed. Retry and check the local server logs.",
        )
    return "unexpected_error", _LOCAL_PROVIDER_CHECK_FAILURE_MESSAGE


def _require_connected_account_provider(provider_id: str) -> None:
    descriptor = PROVIDER_CATALOG.get(provider_id)
    if (
        descriptor is None
        or descriptor.auth_kind is not ProviderAuthKind.CONNECTED_ACCOUNT
    ):
        raise HTTPException(
            status_code=404,
            detail="Provider does not support connected-account login.",
        )


def _no_store(payload: JsonValue) -> JSONResponse:
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})
