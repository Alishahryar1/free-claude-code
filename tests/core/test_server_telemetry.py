"""Focused tests for :mod:`free_claude_code.core.server_telemetry`.

The collector is intentionally dependency-free so these tests exercise the
snapshot shape, counters, history rollover and thread safety directly.
"""

import threading

from free_claude_code.core.server_telemetry import MAX_HISTORY, ServerTelemetry

PROVIDER = "provider"
MODEL = "model"
WIRE_API = "messages"


def _complete(
    telemetry: ServerTelemetry, *, first_frame_ms: float | None = None
) -> None:
    telemetry.request_completed(
        provider=PROVIDER,
        model=MODEL,
        wire_api=WIRE_API,
        duration_ms=10.0,
        tokens_out=3,
        bytes_out=12,
        first_frame_ms=first_frame_ms,
    )


def test_snapshot_starts_empty() -> None:
    telemetry = ServerTelemetry()
    snapshot = telemetry.snapshot()
    assert snapshot.get("requests_total") == 0
    assert snapshot.get("requests_completed") == 0
    assert snapshot.get("requests_failed") == 0
    assert snapshot.get("tokens_in") == 0
    assert snapshot.get("tokens_out") == 0
    assert snapshot.get("breakdown") == {}
    assert snapshot.get("history") == []
    assert snapshot.get("first_frame_ms") is None


def test_request_lifecycle_updates_snapshot() -> None:
    telemetry = ServerTelemetry()
    telemetry.request_started(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=7
    )
    _complete(telemetry, first_frame_ms=2.0)

    snapshot = telemetry.snapshot()
    assert snapshot.get("requests_started") == 1
    assert snapshot.get("requests_active") == 0
    assert snapshot.get("requests_completed") == 1
    assert snapshot.get("requests_total") == 1
    assert snapshot.get("tokens_in") == 7
    assert snapshot.get("tokens_out") == 3
    assert snapshot.get("tokens_total") == 10
    assert snapshot.get("bytes_out") == 12
    assert snapshot.get("first_frame_ms") == 2.0
    assert snapshot.get("breakdown") == {
        "provider/model": {
            "requests": 1,
            "tokens_in": 7,
            "tokens_out": 3,
            "bytes_out": 12,
            "avg_duration_ms": 10.0,
            "avg_first_frame_ms": 2.0,
        }
    }


def test_in_flight_requests_are_included_in_total_and_active_count() -> None:
    telemetry = ServerTelemetry()
    telemetry.request_started(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=7
    )

    snapshot = telemetry.snapshot()
    assert snapshot.get("requests_total") == 1
    assert snapshot.get("requests_active") == 1
    assert snapshot.get("requests_completed") == 0


def test_multiple_requests_aggregate_in_breakdown() -> None:
    telemetry = ServerTelemetry()
    telemetry.request_started(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=1
    )
    _complete(telemetry, first_frame_ms=2.0)
    telemetry.request_started(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=2
    )
    _complete(telemetry, first_frame_ms=4.0)

    snapshot = telemetry.snapshot()
    breakdown = snapshot.get("breakdown", {})
    assert snapshot.get("requests_completed") == 2
    stats = breakdown.get("provider/model", {})
    assert stats.get("requests") == 2
    assert stats.get("tokens_in") == 3
    assert stats.get("avg_duration_ms") == 10.0
    assert stats.get("avg_first_frame_ms") == 3.0


def test_first_frame_is_optional() -> None:
    telemetry = ServerTelemetry()
    telemetry.request_started(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=0
    )
    _complete(telemetry, first_frame_ms=None)

    snapshot = telemetry.snapshot()
    assert snapshot.get("first_frame_ms") is None
    assert (
        snapshot.get("breakdown", {})
        .get("provider/model", {})
        .get("avg_first_frame_ms")
        is None
    )


def test_request_failed_counts_as_error() -> None:
    telemetry = ServerTelemetry()
    telemetry.request_started(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=0
    )
    telemetry.request_failed(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, reason="stream_error"
    )

    snapshot = telemetry.snapshot()
    assert snapshot.get("requests_started") == 1
    assert snapshot.get("requests_failed") == 1
    assert snapshot.get("requests_total") == 1
    assert snapshot.get("requests_completed") == 0


def test_tokens_bytes_and_rates() -> None:
    telemetry = ServerTelemetry()
    telemetry.tokens_in(100)
    telemetry.tokens_out(50)
    telemetry.streaming_bytes(400)

    snapshot = telemetry.snapshot()
    assert snapshot.get("tokens_in") == 100
    assert snapshot.get("tokens_out") == 50
    assert snapshot.get("bytes_out") == 400
    output_tok_s = snapshot.get("output_tok_s")
    assert output_tok_s is None or output_tok_s >= 0
    streaming_bytes_s = snapshot.get("streaming_bytes_s")
    assert streaming_bytes_s is None or streaming_bytes_s >= 0


def test_history_rolls_over() -> None:
    telemetry = ServerTelemetry()
    for index in range(MAX_HISTORY + 10):
        telemetry.history_entry(
            started_at=float(index),
            provider=PROVIDER,
            model=MODEL,
            wire_api=WIRE_API,
            duration_ms=1.0,
            tokens_in=0,
            tokens_out=0,
            bytes_out=0,
            first_frame_ms=None,
            outcome="ok",
        )

    snapshot = telemetry.snapshot()
    history = snapshot.get("history", [])
    assert len(history) == MAX_HISTORY
    assert history[0].get("started_at") == 10.0
    assert history[-1].get("outcome") == "ok"


def test_snapshot_is_thread_safe() -> None:
    telemetry = ServerTelemetry()

    def worker() -> None:
        for _ in range(100):
            telemetry.request_started(
                provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=1
            )
            telemetry.request_completed(
                provider=PROVIDER,
                model=MODEL,
                wire_api=WIRE_API,
                duration_ms=1.0,
                tokens_out=0,
                bytes_out=0,
            )

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert telemetry.snapshot().get("requests_completed") == 1000


def test_snapshots_are_independent() -> None:
    telemetry = ServerTelemetry()
    telemetry.request_started(
        provider=PROVIDER, model=MODEL, wire_api=WIRE_API, input_tokens=1
    )
    first = telemetry.snapshot()
    _complete(telemetry)
    second = telemetry.snapshot()

    assert first.get("requests_completed") == 0
    assert second.get("requests_completed") == 1
    assert first is not second
