"""In-memory log capture for the ``fcc-server`` terminal dashboard.

A loguru sink that retains the last N structured log records in a deque so the
logs pane can show recent server activity. Records are sanitized through
:func:`free_claude_code.core.trace.sanitize_trace_fields` so credentials never
land in the in-memory buffer.

The same buffer is scanned by :mod:`free_claude_code.core.server_telemetry` to
derive admission waits, connection states, model circuit openings and model
fallbacks without touching provider code.
"""

import threading
from collections import deque
from datetime import datetime
from typing import Protocol, TypedDict, cast

from free_claude_code.core.trace import sanitize_trace_fields


class _LevelLike(Protocol):
    """Structural view of a loguru level (exposes ``name``)."""

    name: str


class _LoguruRecord(TypedDict):
    """Subset of a loguru record the sink reads."""

    time: datetime
    level: _LevelLike
    message: str
    extra: dict[str, object]


class _LoguruSinkMessage(Protocol):
    """Structural view of the object loguru passes to sinks (``.record``)."""

    record: _LoguruRecord


# Structured trace events the dashboard folds into health analytics.
ADMISSION_COMPLETED_EVENT = "provider.timing.admission_completed"
FIRST_OUTPUT_EVENT = "provider.timing.first_output"
CIRCUIT_OPEN_EVENT = "provider.model_circuit.open"
FALLBACK_STARTED_EVENT = "free_claude_code.model_fallback.started"

MAX_RECORDS = 500


class LogCapture:
    """A loguru sink retaining the last N log records."""

    def __init__(self, *, maxlen: int = MAX_RECORDS) -> None:
        self._maxlen = maxlen
        self._records: deque[dict[str, object]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def __call__(self, message: object) -> None:
        # loguru's sink contract is dynamic: the sink receives its `Message`,
        # but this version of loguru does not export that type at runtime, so
        # narrow via the structural view instead of importing private modules.
        record = cast(_LoguruSinkMessage, message).record
        fields: dict[str, object] = {
            "time": record["time"].timestamp(),
            "level": record["level"].name,
            "message": record["message"],
        }
        trace_payload = record.get("extra", {})
        event = trace_payload.get("event")
        fields["event"] = event if isinstance(event, str) else None
        fields["trace"] = sanitize_trace_fields(trace_payload)
        with self._lock:
            self._records.append(fields)

    def records(self) -> list[dict[str, object]]:
        with self._lock:
            return list(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


log_capture = LogCapture()

__all__ = [
    "ADMISSION_COMPLETED_EVENT",
    "CIRCUIT_OPEN_EVENT",
    "FALLBACK_STARTED_EVENT",
    "FIRST_OUTPUT_EVENT",
    "LogCapture",
    "log_capture",
]
