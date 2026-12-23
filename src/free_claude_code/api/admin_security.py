"""Shared local-only security boundary for Admin product surfaces."""

import base64
import binascii
import ipaddress
import os
import secrets
from urllib.parse import urlsplit

from fastapi import HTTPException, Request


def _is_loopback_host(host: str | None) -> bool:
    if host is None:
        return False
    normalized = host.strip().strip("[]").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _origin_is_local(origin: str | None) -> bool:
    if origin in (None, ""):
        return True
    try:
        parsed = urlsplit(origin)
        _ = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme in {"http", "https"}
        and parsed.username is None
        and parsed.password is None
        and parsed.path == ""
        and parsed.query == ""
        and parsed.fragment == ""
        and _is_loopback_host(parsed.hostname)
    )


def _authority_is_local(authority: str | None) -> bool:
    if authority in (None, ""):
        return False
    try:
        parsed = urlsplit(f"//{authority}")
        _ = parsed.port
    except ValueError:
        return False
    return (
        parsed.username is None
        and parsed.password is None
        and parsed.path == ""
        and parsed.query == ""
        and parsed.fragment == ""
        and _is_loopback_host(parsed.hostname)
    )


_TRUE = {"1", "true", "yes", "on"}


def _remote_admin_password() -> str | None:
    """Return the Admin password when opt-in remote access is fully configured.

    Remote Admin access needs BOTH ADMIN_ALLOW_REMOTE=true and a non-empty
    ADMIN_PASSWORD. Without the password the remote mode stays off (fail closed).
    """

    if os.environ.get("ADMIN_ALLOW_REMOTE", "").strip().lower() not in _TRUE:
        return None
    password = os.environ.get("ADMIN_PASSWORD", "")
    return password if password else None


def _basic_auth_ok(header: str | None, password: str) -> bool:
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(header[6:].strip(), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return False
    _user, sep, supplied = decoded.partition(":")
    if not sep:
        return False
    return secrets.compare_digest(supplied.encode(), password.encode())


def _origin_matches_host(origin: str | None, host: str | None) -> bool:
    """Block cross-site requests: a sent Origin must match the Host header."""

    if origin in (None, ""):
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    return bool(host) and parsed.netloc.lower() == (host or "").strip().lower()


def require_loopback_admin(request: Request) -> None:
    """Allow Admin access from the local machine, or remotely when opted in.

    Remote access (ADMIN_ALLOW_REMOTE=true plus ADMIN_PASSWORD) uses HTTP Basic
    authentication; the user name is ignored, the password is ADMIN_PASSWORD.
    """

    client_host = request.client.host if request.client is not None else None
    local = (
        _is_loopback_host(client_host)
        and _authority_is_local(request.headers.get("host"))
        and _origin_is_local(request.headers.get("origin"))
    )
    if local:
        return
    password = _remote_admin_password()
    if password is None:
        raise HTTPException(status_code=403, detail="Admin UI is local-only")
    if not _origin_matches_host(
        request.headers.get("origin"), request.headers.get("host")
    ):
        raise HTTPException(status_code=403, detail="Admin origin mismatch")
    if not _basic_auth_ok(request.headers.get("authorization"), password):
        raise HTTPException(
            status_code=401,
            detail="Admin authentication required",
            headers={"WWW-Authenticate": 'Basic realm="FCC Admin", charset="UTF-8"'},
        )
