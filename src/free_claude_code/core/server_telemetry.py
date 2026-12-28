"""In-memory health telemetry for the ``fcc-server`` terminal dashboard.

The collector lives in the server process and records request outcomes, token and
byte throughput, first-frame latency, and a rolling request history since the
server started. All mutation is thread-safe so the uvicorn worker threads can
record observations while the Textual TUI reads snapshots on the main thread.

Admission queue waits, connection state, model circuit openings and model
fallbacks are observed from the structured log records captured by
:mod:`free_claude_code.core.log_capture` and folded into the snapshot on demand,
so no provider or admission code needs to change.
"""

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import TypedDict

from .log_capture import (
    ADMISSION_COMPLETED_EVENT,
    CIRCUIT_OPEN_EVENT,
    FALLBACK_STARTED_EVENT,
    FIRST_OUTPUT_EVENT,
    log_capture,
)

MAX_HISTORY = 200


class HistoryEntrySnapshot(TypedDict, total=False):
    started_at: float
    provider: str
    model: str
    wire_api: str
    duration_ms: float | None
    tokens_in: int
    tokens_out: int
    bytes_out: int
    first_frame_ms: float | None
    outcome: str


class BreakdownStatsSnapshot(TypedDict, total=False):
    requests: int
    tokens_in: int
    tokens_out: int
    bytes_out: int
    avg_duration_ms: float | None
    avg_first_frame_ms: float | None


class Snapshot(TypedDict, total=False):
    """Thread-safe snapshot rendered by the TUI."""

    uptime_s: float
    requests_started: int
    requests_completed: int
    requests_failed: int
    requests_active: int
    requests_total: int
    tokens_in: int
    tokens_out: int
    tokens_total: int
    bytes_out: int
    output_tok_s: float
    streaming_bytes_s: float
    first_frame_ms: float | None
    connection_states: dict[str, int]
    admission_wait_ms: float | None
    retries: int
    fallbacks: int
    circuits: int
    history: list[HistoryEntrySnapshot]
    breakdown: dict[str, BreakdownStatsSnapshot]


@dataclass(slots=True)
class _RequestStats:
    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    bytes_out: int = 0
    total_duration_ms: float = 0.0
    first_frame_ms_sum: float = 0.0
    first_frame_count: int = 0


@dataclass(slots=True)
class _HistoryEntry:
    started_at: float
    provider: str
    model: str
    wire_api: str
    duration_ms: float | None
    tokens_in: int
    tokens_out: int
    bytes_out: int
    first_frame_ms: float | None
    outcome: str  # "ok" | "error"


class ServerTelemetry:
    """Thread-safe in-memory health telemetry collector (singleton-like)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._requests_started = 0
        self._requests_completed = 0
        self._requests_failed = 0
        self._tokens_in = 0
        self._tokens_out = 0
        self._bytes_out = 0
        self._first_frame_latencies: deque[float] = deque(maxlen=MAX_HISTORY)
        self._admission_waits: deque[float] = deque(maxlen=MAX_HISTORY)
        self._connection_states: Counter[str] = Counter()
        self._retries = 0
        self._fallbacks = 0
        self._circuits = 0
        self._history: deque[_HistoryEntry] = deque(maxlen=MAX_HISTORY)
        self._breakdown: dict[tuple[str, str], _RequestStats] = {}

    # -- request lifecycle -------------------------------------------------

    def request_started(
        self,
        *,
        provider: str,
        model: str,
        wire_api: str,
        input_tokens: int,
    ) -> None:
        with self._lock:
            self._requests_started += 1
            self._tokens_in += input_tokens
            key = (provider, model)
            stats = self._breakdown.setdefault(key, _RequestStats())
            stats.requests += 1
            stats.tokens_in += input_tokens

    def request_completed(
        self,
        *,
        provider: str,
        model: str,
        wire_api: str,
        duration_ms: float,
        tokens_out: int,
        bytes_out: int,
        first_frame_ms: float | None = None,
    ) -> None:
        with self._lock:
            self._requests_completed += 1
            self._tokens_out += tokens_out
            self._bytes_out += bytes_out
            if first_frame_ms is not None:
                self._first_frame_latencies.append(first_frame_ms)
            key = (provider, model)
            stats = self._breakdown.setdefault(key, _RequestStats())
            stats.tokens_out += tokens_out
            stats.bytes_out += bytes_out
            stats.total_duration_ms += duration_ms
            if first_frame_ms is not None:
                stats.first_frame_ms_sum += first_frame_ms
                stats.first_frame_count += 1

    def request_failed(
        self,
        *,
        provider: str,
        model: str,
        wire_api: str,
        reason: str,
    ) -> None:
        with self._lock:
            self._requests_failed += 1

    def history_entry(
        self,
        *,
        started_at: float,
        provider: str,
        model: str,
        wire_api: str,
        duration_ms: float | None,
        tokens_in: int,
        tokens_out: int,
        bytes_out: int,
        first_frame_ms: float | None,
        outcome: str,
    ) -> None:
        with self._lock:
            self._history.append(
                _HistoryEntry(
                    started_at=started_at,
                    provider=provider,
                    model=model,
                    wire_api=wire_api,
                    duration_ms=duration_ms,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    bytes_out=bytes_out,
                    first_frame_ms=first_frame_ms,
                    outcome=outcome,
                )
            )

    # -- throughput / latency ----------------------------------------------

    def tokens_in(self, n: int) -> None:
        with self._lock:
            self._tokens_in += n

    def tokens_out(self, n: int) -> None:
        with self._lock:
            self._tokens_out += n

    def streaming_bytes(self, n: int) -> None:
        with self._lock:
            self._bytes_out += n

    def first_frame_latency_ms(self, ms: float) -> None:
        with self._lock:
            self._first_frame_latencies.append(ms)

    # -- admission / connection / recovery ---------------------------------

    def connection_state(self, state: str) -> None:
        with self._lock:
            self._connection_states[state] += 1

    def admission_wait_ms(self, ms: float) -> None:
        with self._lock:
            self._admission_waits.append(ms)

    def retry(self) -> None:
        with self._lock:
            self._retries += 1

    def fallback(self) -> None:
        with self._lock:
            self._fallbacks += 1

    def circuit(self) -> None:
        with self._lock:
            self._circuits += 1

    # -- snapshot ----------------------------------------------------------

    def snapshot(self) -> Snapshot:
        """Return a thread-safe snapshot the TUI can render."""
        with self._lock:
            uptime_s = time.monotonic() - self._started_at
            requests_started = self._requests_started
            requests_completed = self._requests_completed
            requests_failed = self._requests_failed
            tokens_in = self._tokens_in
            tokens_out = self._tokens_out
            bytes_out = self._bytes_out
            latencies = list(self._first_frame_latencies)
            admission_waits = list(self._admission_waits)
            connection_states = dict(self._connection_states)
            retries = self._retries
            fallbacks = self._fallbacks
            circuits = self._circuits
            history = list(self._history)
            breakdown = {
                f"{provider}/{model}": _stats_snapshot(stats)
                for (provider, model), stats in self._breakdown.items()
            }

        first_frame_ms: float | None = (
            round(sum(latencies) / len(latencies), 1) if len(latencies) > 0 else None
        )
        admission_wait_ms: float | None = (
            round(sum(admission_waits) / len(admission_waits), 1)
            if len(admission_waits) > 0
            else None
        )

        # Fold structured log observations (admission, connection, circuit,
        # fallback) into the counters so the dashboard reflects provider-side
        # telemetry without touching provider code.
        for record in log_capture.records():
            event = record.get("event")
            if event == ADMISSION_COMPLETED_EVENT:
                wait = record.get("admission_wait_ms")
                if isinstance(wait, (int, float)):
                    admission_wait_ms = _rolling_mean(admission_wait_ms, float(wait))
            elif event == FIRST_OUTPUT_EVENT:
                state = record.get("connection_state")
                if isinstance(state, str):
                    connection_states[state] = connection_states.get(state, 0) + 1
            elif event == CIRCUIT_OPEN_EVENT:
                circuits += 1
            elif event == FALLBACK_STARTED_EVENT:
                fallbacks += 1

        requests_active = max(
            0, requests_started - requests_completed - requests_failed
        )
        return Snapshot(
            uptime_s=round(uptime_s, 1),
            requests_started=requests_started,
            requests_completed=requests_completed,
            requests_failed=requests_failed,
            requests_active=requests_active,
            requests_total=requests_started,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_total=tokens_in + tokens_out,
            bytes_out=bytes_out,
            output_tok_s=_rate(tokens_out, uptime_s),
            streaming_bytes_s=_rate(bytes_out, uptime_s),
            first_frame_ms=first_frame_ms,
            connection_states=connection_states,
            admission_wait_ms=admission_wait_ms,
            retries=retries,
            fallbacks=fallbacks,
            circuits=circuits,
            history=[_history_snapshot(entry) for entry in history],
            breakdown=breakdown,
        )


def _stats_snapshot(stats: _RequestStats) -> BreakdownStatsSnapshot:
    return {
        "requests": stats.requests,
        "tokens_in": stats.tokens_in,
        "tokens_out": stats.tokens_out,
        "bytes_out": stats.bytes_out,
        "avg_duration_ms": (
            round(stats.total_duration_ms / stats.requests, 1)
            if stats.requests > 0
            else None
        ),
        "avg_first_frame_ms": (
            round(stats.first_frame_ms_sum / stats.first_frame_count, 1)
            if stats.first_frame_count > 0
            else None
        ),
    }


def _history_snapshot(entry: _HistoryEntry) -> HistoryEntrySnapshot:
    return {
        "started_at": entry.started_at,
        "provider": entry.provider,
        "model": entry.model,
        "wire_api": entry.wire_api,
        "duration_ms": entry.duration_ms,
        "tokens_in": entry.tokens_in,
        "tokens_out": entry.tokens_out,
        "bytes_out": entry.bytes_out,
        "first_frame_ms": entry.first_frame_ms,
        "outcome": entry.outcome,
    }


def _rate(count: int, uptime_s: float) -> float:
    if uptime_s <= 0:
        return 0.0
    return round(count / uptime_s, 1)


def _rolling_mean(current: float | None, value: float) -> float:
    if current is None:
        return value
    return round((current + value) / 2, 1)


telemetry = ServerTelemetry()

__all__ = ["ServerTelemetry", "Snapshot", "telemetry"]
