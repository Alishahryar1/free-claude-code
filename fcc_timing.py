#!/usr/bin/env python3
"""Summarize safe request and provider timing fields from an FCC JSON log."""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import cast


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile)
    return ordered[index]


def _mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {
        key: item
        for key, item in cast(Mapping[object, object], value).items()
        if isinstance(key, str)
    }


def _display_value(value: object | None, fallback: str) -> str:
    return str(value) if bool(value) else fallback


def _timestamp(record: Mapping[str, object]) -> float | None:
    value = _mapping(record.get("time"))
    if value is None:
        return None
    timestamp = value.get("timestamp")
    return timestamp if isinstance(timestamp, (int, float)) else None


def summarize(log_path: Path, limit: int | None, per_session: bool = False) -> int:
    requests: list[tuple[float, Mapping[str, object]]] = []
    timings: list[tuple[float, Mapping[str, object]]] = []
    progress_events: list[tuple[float, Mapping[str, object]]] = []
    malformed = 0
    trace_records = 0

    try:
        with log_path.open(encoding="utf-8", errors="replace") as log_file:
            for line in log_file:
                try:
                    decoded: object = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue

                entry = _mapping(decoded)
                if entry is None:
                    continue
                record = _mapping(entry.get("record"))
                if record is None:
                    continue
                extra = _mapping(record.get("extra"))
                if extra is None:
                    continue
                if _mapping(extra.get("trace_payload")) is not None:
                    trace_records += 1
                timestamp = _timestamp(record)
                event = extra.get("event")
                if timestamp is None or not isinstance(event, str):
                    continue
                if event == "request.completed":
                    requests.append((timestamp, extra))
                elif event in {
                    "provider.timing.admission_completed",
                    "provider.timing.first_output",
                    "provider.timing.stream_finished",
                } and bool(extra.get("request_id")):
                    timings.append((timestamp, extra))
                elif event == "provider.timing.stream_progress" and bool(
                    extra.get("request_id")
                ):
                    progress_events.append((timestamp, extra))
    except OSError as error:
        print(f"Cannot read {log_path}: {error}", file=sys.stderr)
        return 2

    requests.sort(key=lambda item: item[0])
    if limit is not None:
        requests = requests[-limit:]
    request_ids = {
        request_id
        for _, extra in requests
        if isinstance(request_id := extra.get("request_id"), str)
    }
    timing_cutoff = requests[0][0] if len(requests) > 0 else None
    timings = [
        item
        for item in timings
        if (
            isinstance(item[1].get("request_id"), str)
            and item[1].get("request_id") in request_ids
        )
        or (
            limit is not None and timing_cutoff is not None and item[0] >= timing_cutoff
        )
    ]
    progress_events = [
        item
        for item in progress_events
        if (
            isinstance(item[1].get("request_id"), str)
            and item[1].get("request_id") in request_ids
        )
        or (
            limit is not None and timing_cutoff is not None and item[0] >= timing_cutoff
        )
        or limit is None
    ]

    print(f"Log: {log_path}")
    print(f"Completed inference requests: {len(requests)}")
    if malformed > 0:
        print(f"Malformed JSON lines skipped: {malformed}")
    if len(requests) > 0:
        first = datetime.fromtimestamp(requests[0][0]).astimezone().isoformat()
        last = datetime.fromtimestamp(requests[-1][0]).astimezone().isoformat()
        print(f"Completed-request time range: {first} .. {last}")

        statuses = Counter(
            str(extra.get("status_code")) if bool(extra.get("status_code")) else "none"
            for _, extra in requests
        )
        outcomes = Counter(
            str(extra.get("outcome")) if bool(extra.get("outcome")) else "unknown"
            for _, extra in requests
        )
        durations: list[float] = []
        for _, extra in requests:
            value = extra.get("duration_ms")
            if isinstance(value, (int, float)):
                durations.append(float(value))
        print(f"HTTP statuses: {dict(sorted(statuses.items()))}")
        print(f"Outcomes: {dict(sorted(outcomes.items()))}")
        if len(durations) > 0:
            print(
                "End-to-end duration (ms): "
                f"min={min(durations):.0f} "
                f"median={statistics.median(durations):.0f} "
                f"p95={_percentile(durations, 0.95):.0f} "
                f"max={max(durations):.0f}"
            )
    else:
        print("No completed-request records in the selected window.")

    timing_fields = (
        (
            "provider.timing.admission_completed",
            "recovery_gate_wait_ms",
            "Recovery gate wait",
        ),
        (
            "provider.timing.admission_completed",
            "capacity_wait_ms",
            "Provider capacity wait",
        ),
        (
            "provider.timing.admission_completed",
            "admission_wait_ms",
            "Proxy admission wait",
        ),
        (
            "provider.timing.first_output",
            "first_output_ms",
            "First provider output after admission",
        ),
        (
            "provider.timing.stream_finished",
            "stream_elapsed_ms",
            "Provider stream elapsed",
        ),
        (
            "provider.timing.stream_finished",
            "provider_output_wait_ms",
            "Wait for next provider output",
        ),
        (
            "provider.timing.stream_finished",
            "downstream_pause_ms",
            "Downstream consumer pause",
        ),
    )
    for event_name, field_name, label in timing_fields:
        values: list[float] = []
        for _, extra in timings:
            value = extra.get(field_name)
            if extra.get("event") == event_name and isinstance(value, (int, float)):
                values.append(float(value))
        if len(values) > 0:
            print(
                f"{label} per attempt (ms): "
                f"n={len(values)} "
                f"median={statistics.median(values):.0f} "
                f"p95={_percentile(values, 0.95):.0f} "
                f"max={max(values):.0f}"
            )
        else:
            print(f"{label} per attempt: no timing events found")
    stream_outcomes = Counter(
        _display_value(extra.get("outcome"), "unknown")
        for _, extra in timings
        if extra.get("event") == "provider.timing.stream_finished"
    )
    if len(stream_outcomes) > 0:
        print(f"Provider stream outcomes: {dict(sorted(stream_outcomes.items()))}")
    stream_attempts = [
        extra
        for _, extra in timings
        if extra.get("event") == "provider.timing.stream_finished"
    ]
    attempts_by_request = Counter(
        str(extra["request_id"])
        for extra in stream_attempts
        if isinstance(extra.get("request_id"), str)
    )
    request_attempt_counts = [
        attempts_by_request.get(request_id, 0) for request_id in request_ids
    ]
    if len(request_attempt_counts) > 0:
        print(
            "Provider stream attempts per completed request: "
            f"median={statistics.median(request_attempt_counts):.1f} "
            f"p95={_percentile([float(value) for value in request_attempt_counts], 0.95):.0f} "
            f"max={max(request_attempt_counts)}"
        )
    else:
        print("Provider stream attempts per completed request: no attempt records")

    nim_stream_attempts = [
        extra
        for extra in stream_attempts
        if "nim" in _display_value(extra.get("provider"), "").casefold()
    ]
    nim_attempts_by_request = Counter(
        str(extra["request_id"])
        for extra in nim_stream_attempts
        if isinstance(extra.get("request_id"), str)
    )
    nim_request_attempt_counts = [
        nim_attempts_by_request.get(request_id, 0) for request_id in request_ids
    ]
    if len(nim_request_attempt_counts) > 0:
        print(
            "NIM stream attempts per completed request: "
            f"median={statistics.median(nim_request_attempt_counts):.1f} "
            f"p95={_percentile([float(value) for value in nim_request_attempt_counts], 0.95):.0f} "
            f"max={max(nim_request_attempt_counts)}"
        )

    prompt_sizes = _numeric_values(nim_stream_attempts, "prompt_size_bytes")
    if len(prompt_sizes) > 0:
        print(
            "NIM prompt size per attempt (serialized prompt bytes): "
            f"n={len(prompt_sizes)} median={statistics.median(prompt_sizes):.0f} "
            f"p95={_percentile(prompt_sizes, 0.95):.0f} max={max(prompt_sizes):.0f}"
        )
    else:
        print("NIM prompt size per attempt: no telemetry found")
    connection_states = Counter(
        _display_value(extra.get("connection_state"), "unknown")
        for extra in nim_stream_attempts
    )
    print(f"NIM attempt connection states: {dict(sorted(connection_states.items()))}")
    exception_types = Counter(
        _display_value(extra.get("exception_type"), "none")
        for extra in nim_stream_attempts
    )
    print(f"NIM attempt exception types: {dict(sorted(exception_types.items()))}")
    upstream_models = Counter(
        _display_value(
            model if bool(model := extra.get("upstream_model")) else extra.get("model"),
            "unknown",
        )
        for extra in nim_stream_attempts
    )
    print(f"NIM upstream models per attempt: {dict(sorted(upstream_models.items()))}")

    zero_frame_stalls = [
        extra for extra in nim_stream_attempts if _is_zero_frame_stall(extra)
    ]
    print(
        "NIM zero-frame attempts with >=55s next-output wait: "
        f"{len(zero_frame_stalls)} across "
        f"{len({extra.get('request_id') for extra in zero_frame_stalls})} requests"
    )
    first_output_timeouts = [
        extra
        for extra in nim_stream_attempts
        if extra.get("exception_type") == "FirstFrameTimeout"
        and extra.get("output_frame_count") == 0
    ]
    timeout_waits = _numeric_values(
        first_output_timeouts, "provider_output_wait_max_ms"
    )
    if len(timeout_waits) > 0:
        print(
            "NIM first-output timeout attempts: "
            f"{len(first_output_timeouts)} across "
            f"{len({extra.get('request_id') for extra in first_output_timeouts})} requests; "
            f"wait_p95_ms={_percentile(timeout_waits, 0.95):.0f} "
            f"max_ms={max(timeout_waits):.0f}"
        )
    else:
        print("NIM first-output timeout attempts: 0")
    admission_events = [
        (timestamp, extra)
        for timestamp, extra in timings
        if extra.get("event") == "provider.timing.admission_completed"
    ]
    peak_attempts = _peak_count([timestamp for timestamp, _ in admission_events])
    peak_nim_attempts = _peak_count(
        [
            timestamp
            for timestamp, extra in admission_events
            if "nim" in _display_value(extra.get("provider"), "").casefold()
        ]
    )
    print(
        "Peak admission attempts in any rolling 60s: "
        f"all_providers={peak_attempts} nim={peak_nim_attempts}"
    )
    if len(progress_events) > 0:
        progress_phases = Counter(
            _display_value(extra.get("phase"), "unknown")
            for _, extra in progress_events
        )
        elapsed = _numeric_values(
            [extra for _, extra in progress_events], "stream_elapsed_ms"
        )
        max_elapsed = f"{max(elapsed):.0f}ms" if len(elapsed) > 0 else "n/a"
        print(
            "Active stream progress snapshots: "
            f"n={len(progress_events)} phases={dict(sorted(progress_phases.items()))} "
            f"max_elapsed={max_elapsed}"
        )
    else:
        print("Active stream progress snapshots: 0")

    for field, label in (
        ("time_to_first_body_ms", "Time to first response body"),
        ("response_send_wait_ms", "HTTP response send wait"),
        ("response_send_max_ms", "Max single HTTP response send wait"),
        ("response_chunk_gap_max_ms", "Max gap between response chunks"),
    ):
        values = _numeric_values(
            [extra for _, extra in requests],
            field,
        )
        if len(values) > 0:
            print(
                f"{label} per request (ms): "
                f"n={len(values)} median={statistics.median(values):.0f} "
                f"p95={_percentile(values, 0.95):.0f} max={max(values):.0f}"
            )
        else:
            print(f"{label} per request: no timing events found")
    response_bytes = _numeric_values(
        [extra for _, extra in requests], "response_body_bytes"
    )
    if len(response_bytes) > 0:
        print(
            "Response body bytes per request: "
            f"n={len(response_bytes)} median={statistics.median(response_bytes):.0f} "
            f"max={max(response_bytes):.0f}"
        )
    response_chunks = _numeric_values(
        [extra for _, extra in requests], "response_body_chunks"
    )
    if len(response_chunks) > 0:
        print(
            "Response body chunks per request: "
            f"n={len(response_chunks)} median={statistics.median(response_chunks):.0f} "
            f"max={max(response_chunks):.0f}"
        )

    if per_session:
        _summarize_sessions(requests, timings, progress_events)

    if trace_records > 0:
        print(f"Verbose DEBUG trace records present: {trace_records}")
    else:
        print("Verbose DEBUG trace records present: 0")
    print(
        "Provider-output wait is time awaiting the transport's next output; "
        "downstream pause is time before the consumer asks for another output; "
        "first response body is ASGI send-start latency, not client-receive time; "
        "HTTP send wait is ASGI body-send time. Stream elapsed still includes "
        "downstream backpressure. First provider output is a stream frame, not "
        "necessarily visible text. Only timing and byte-count metadata is logged."
    )
    return 0


def _session_key(extra: Mapping[str, object]) -> tuple[str, str] | None:
    for field in ("fcc_launch_id", "claude_session_id"):
        value = extra.get(field)
        if isinstance(value, str) and bool(value.strip()):
            return field, value.strip()
    return None


def _session_label(key: tuple[str, str]) -> str:
    field, value = key
    if field == "fcc_launch_id" and value.startswith("tmux:%"):
        pane_id = value.removeprefix("tmux:")
        if pane_id[1:].isdigit():
            return f"tmux pane {pane_id}"
    kind = "Claude" if field == "claude_session_id" else "launch"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    return f"{kind} {digest}"


def _numeric_values(
    records: list[Mapping[str, object]],
    field: str,
    *,
    event: str | None = None,
) -> list[float]:
    values = []
    for record in records:
        if event is not None and record.get("event") != event:
            continue
        value = record.get(field)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _peak_count(timestamps: list[float], window_seconds: float = 60.0) -> int:
    ordered = sorted(timestamps)
    left = peak = 0
    for right, timestamp in enumerate(ordered):
        while timestamp - ordered[left] > window_seconds:
            left += 1
        peak = max(peak, right - left + 1)
    return peak


def _is_zero_frame_stall(record: Mapping[str, object]) -> bool:
    wait_ms = record.get("provider_output_wait_max_ms")
    return (
        record.get("output_frame_count") == 0
        and isinstance(wait_ms, (int, float))
        and wait_ms >= 55_000
    )


def _summarize_sessions(
    requests: list[tuple[float, Mapping[str, object]]],
    timings: list[tuple[float, Mapping[str, object]]],
    progress_events: list[tuple[float, Mapping[str, object]]],
) -> None:
    groups: dict[tuple[str, str], dict[str, list[Mapping[str, object]]]] = {}
    attributed_requests = 0
    attributed_timings = 0
    attributed_progress = 0
    for _, extra in requests:
        key = _session_key(extra)
        if key is None:
            continue
        group = groups.setdefault(key, {"requests": [], "timings": [], "progress": []})
        group["requests"].append(extra)
        attributed_requests += 1
    for _, extra in timings:
        key = _session_key(extra)
        if key is None:
            continue
        group = groups.setdefault(key, {"requests": [], "timings": [], "progress": []})
        group["timings"].append(extra)
        attributed_timings += 1
    for _, extra in progress_events:
        key = _session_key(extra)
        if key is None:
            continue
        group = groups.setdefault(key, {"requests": [], "timings": [], "progress": []})
        group["progress"].append(extra)
        attributed_progress += 1

    print(
        "Per-session attribution: "
        f"{attributed_requests}/{len(requests)} completed requests, "
        f"{attributed_timings}/{len(timings)} timing events, "
        f"{attributed_progress}/{len(progress_events)} progress snapshots"
    )
    if len(groups) == 0:
        print("No session identifiers were present in the selected log records.")
        return

    print("Session IDs are hashed; tmux pane IDs are shown for direct mapping.")
    for key in sorted(groups, key=_session_label):
        group = groups[key]
        session_requests = group["requests"]
        session_timings = group["timings"]
        session_progress = group["progress"]
        outcomes = Counter(
            _display_value(extra.get("outcome"), "unknown")
            for extra in session_requests
        )
        durations = _numeric_values(session_requests, "duration_ms")
        admission = _numeric_values(
            session_timings,
            "admission_wait_ms",
            event="provider.timing.admission_completed",
        )
        first_output = _numeric_values(
            session_timings,
            "first_output_ms",
            event="provider.timing.first_output",
        )
        streams = _numeric_values(
            session_timings,
            "stream_elapsed_ms",
            event="provider.timing.stream_finished",
        )
        provider_wait = _numeric_values(
            session_timings,
            "provider_output_wait_ms",
            event="provider.timing.stream_finished",
        )
        downstream_pause = _numeric_values(
            session_timings,
            "downstream_pause_ms",
            event="provider.timing.stream_finished",
        )
        send_wait = _numeric_values(session_requests, "response_send_wait_ms")
        first_body = _numeric_values(session_requests, "time_to_first_body_ms")
        chunk_gap = _numeric_values(session_requests, "response_chunk_gap_max_ms")
        progress_elapsed = _numeric_values(session_progress, "stream_elapsed_ms")
        nim_stream_timings = [
            extra
            for extra in session_timings
            if extra.get("event") == "provider.timing.stream_finished"
            and "nim" in _display_value(extra.get("provider"), "").casefold()
        ]
        prompt_sizes = _numeric_values(nim_stream_timings, "prompt_size_bytes")
        connection_states = Counter(
            _display_value(extra.get("connection_state"), "unknown")
            for extra in nim_stream_timings
        )

        def metric(values: list[float]) -> str:
            if len(values) == 0:
                return "n=0"
            return (
                f"n={len(values)} median={statistics.median(values):.0f}ms "
                f"p95={_percentile(values, 0.95):.0f}ms max={max(values):.0f}ms"
            )

        print(
            f"{_session_label(key)}: requests={len(session_requests)} "
            f"outcomes={dict(sorted(outcomes.items()))} "
            f"end_to_end[{metric(durations)}] "
            f"admission[{metric(admission)}] "
            f"first_output[{metric(first_output)}] "
            f"stream_elapsed[{metric(streams)}] "
            f"provider_wait[{metric(provider_wait)}] "
            f"consumer_pause[{metric(downstream_pause)}] "
            f"first_body[{metric(first_body)}] "
            f"http_send[{metric(send_wait)}] "
            f"chunk_gap[{metric(chunk_gap)}] "
            f"progress={len(session_progress)} "
            f"progress_elapsed[{metric(progress_elapsed)}] "
            f"nim_prompt_bytes[{metric(prompt_sizes)}] "
            f"nim_connections={dict(sorted(connection_states.items()))}"
        )


def main() -> int:
    class Arguments(argparse.Namespace):
        log_file: Path = Path("~/.fcc/logs/server.log").expanduser()
        last: int | None = None
        per_session: bool = False

    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument(
        "log_file",
        nargs="?",
        type=Path,
        default=Path("~/.fcc/logs/server.log").expanduser(),
        help="FCC JSON log path (default: ~/.fcc/logs/server.log)",
    )
    _ = parser.add_argument(
        "--last",
        type=int,
        metavar="N",
        help="summarize only the N most recent completed requests",
    )
    _ = parser.add_argument(
        "--per-session",
        action="store_true",
        help="also group timing data by Claude session or FCC launch ID",
    )
    args = parser.parse_args(namespace=Arguments())
    if args.last is not None and args.last < 1:
        parser.error("--last must be positive")
    return summarize(args.log_file, args.last, args.per_session)


if __name__ == "__main__":
    raise SystemExit(main())
