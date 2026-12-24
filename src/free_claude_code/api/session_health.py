"""In-memory health for terminal sessions connected through this server."""

from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from threading import RLock
from time import time

from free_claude_code.core.json_types import JsonObject

SESSION_HEARTBEAT_TTL_SECONDS = 45
SESSION_HEALTH_RECOVERY_SECONDS = 300


class _ActiveRequest:
    def __init__(self) -> None:
        self.model: str | None = None
        self.state = "waiting_upstream"


class _Session:
    def __init__(self, launch_id: str, now: float, client: str) -> None:
        self.launch_id = launch_id
        self.client = client
        self.first_seen = now
        self.last_seen = now
        self.last_activity: float | None = None
        self.last_model: str | None = None
        self.last_error: str | None = None
        self.last_error_at: float | None = None
        self.total_requests = 0
        self.total_errors = 0
        self.active_requests: dict[str, _ActiveRequest] = {}
        self.closed = False


class SessionHealthRegistry:
    """Track only launchers whose heartbeats or requests are still recent."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time,
        heartbeat_ttl: float = SESSION_HEARTBEAT_TTL_SECONDS,
    ) -> None:
        self._clock = clock
        self._heartbeat_ttl = heartbeat_ttl
        self._lock = RLock()
        self._sessions: dict[str, _Session] = {}

    def heartbeat(self, launch_id: str, client: str) -> None:
        now = self._clock()
        with self._lock:
            self._expire(now)
            session = self._get_or_create(launch_id, now, client)
            session.client = client
            session.last_seen = now
            session.closed = False

    def close(self, launch_id: str) -> None:
        with self._lock:
            session = self._sessions.get(launch_id)
            if session is None:
                return
            session.closed = True
            self._remove_if_closed(session)

    def begin_request(self, launch_id: str, request_id: str) -> None:
        now = self._clock()
        with self._lock:
            self._expire(now)
            session = self._get_or_create(launch_id, now, "Terminal client")
            session.last_seen = now
            session.last_activity = now
            session.total_requests += 1
            session.active_requests[request_id] = _ActiveRequest()

    def update_route(
        self, launch_id: str, request_id: str, provider_id: str, model: str
    ) -> None:
        with self._lock:
            session = self._sessions.get(launch_id)
            if session is None:
                return
            active = session.active_requests.get(request_id)
            if active is None:
                return
            active.model = f"{provider_id}/{model}"
            session.last_model = active.model
            session.last_seen = self._clock()

    def update_state(self, launch_id: str, request_id: str, state: str) -> None:
        with self._lock:
            session = self._sessions.get(launch_id)
            if session is None:
                return
            active = session.active_requests.get(request_id)
            if active is None:
                return
            active.state = state
            session.last_seen = self._clock()

    def finish_request(
        self,
        launch_id: str,
        request_id: str,
        *,
        result: str,
        failure_reason: str | None,
    ) -> None:
        now = self._clock()
        with self._lock:
            session = self._sessions.get(launch_id)
            if session is None:
                return
            active = session.active_requests.pop(request_id, None)
            if active is not None and active.model is not None:
                session.last_model = active.model
            session.last_seen = now
            session.last_activity = now
            if result == "failure":
                session.total_errors += 1
                session.last_error = (
                    failure_reason
                    if failure_reason is not None and failure_reason != ""
                    else "request_failed"
                )
                session.last_error_at = now
            elif result == "success":
                session.last_error = None
                session.last_error_at = None
            self._remove_if_closed(session)

    def snapshot(self) -> JsonObject:
        now = self._clock()
        with self._lock:
            self._expire(now)
            sessions = sorted(
                self._sessions.values(),
                key=lambda session: (
                    session.last_activity
                    if session.last_activity is not None
                    else session.last_seen,
                    session.launch_id,
                ),
                reverse=True,
            )
            rows = [self._as_json(session, now) for session in sessions]
            errors = sum(session.total_errors for session in sessions)
            requests = sum(session.total_requests for session in sessions)
        return {
            "health": (
                "degraded"
                if any(row["health"] == "degraded" for row in rows)
                else "healthy"
            ),
            "totals": {
                "sessions": len(rows),
                "requests": requests,
                "errors": errors,
            },
            "sessions": rows,
        }

    def _get_or_create(self, launch_id: str, now: float, client: str) -> _Session:
        session = self._sessions.get(launch_id)
        if session is None:
            session = _Session(launch_id, now, client)
            self._sessions[launch_id] = session
        return session

    def _expire(self, now: float) -> None:
        for session in tuple(self._sessions.values()):
            if session.closed:
                self._remove_if_closed(session)
            elif (
                len(session.active_requests) == 0
                and now - session.last_seen > self._heartbeat_ttl
            ):
                _ = self._sessions.pop(session.launch_id, None)

    def _remove_if_closed(self, session: _Session) -> None:
        if session.closed and len(session.active_requests) == 0:
            _ = self._sessions.pop(session.launch_id, None)

    @staticmethod
    def _timestamp(value: float | None) -> str | None:
        if value is None:
            return None
        return datetime.fromtimestamp(value, UTC).isoformat(timespec="seconds")

    def _as_json(self, session: _Session, now: float) -> JsonObject:
        active_models = sorted(
            {
                request.model
                for request in session.active_requests.values()
                if request.model is not None and request.model != ""
            }
        )
        recent_error = (
            session.last_error_at is not None
            and now - session.last_error_at <= SESSION_HEALTH_RECOVERY_SECONDS
        )
        active_states = [request.state for request in session.active_requests.values()]
        status = (
            "working"
            if len(active_states) == 0
            else active_states[0]
            if len(set(active_states)) == 1
            else "working"
        )
        if len(active_states) == 0 and recent_error:
            status = "error"
        model = (
            ", ".join(active_models) if len(active_models) > 0 else session.last_model
        )
        row: JsonObject = {
            "id": session.launch_id,
            "client": session.client,
            "status": status,
            "health": "degraded" if recent_error else "healthy",
            "model": model,
            "models": active_models,
            "in_flight": len(session.active_requests),
            "requests": session.total_requests,
            "errors": session.total_errors,
            "last_error": session.last_error if recent_error else None,
            "first_seen_at": self._timestamp(session.first_seen),
            "last_seen_at": self._timestamp(session.last_seen),
            "last_activity_at": self._timestamp(session.last_activity),
        }
        return row


current_session_health_registry: ContextVar[SessionHealthRegistry | None] = ContextVar(
    "session_health_registry", default=None
)


def get_current_session_health_registry() -> SessionHealthRegistry:
    registry = current_session_health_registry.get()
    if registry is None:
        raise RuntimeError("Session health registry is not available.")
    return registry
