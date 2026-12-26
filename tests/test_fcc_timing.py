import json
import subprocess
import sys
from pathlib import Path


def _record(event: str, **extra: object) -> dict[str, object]:
    return {
        "record": {
            "time": {"timestamp": 1_700_000_000},
            "message": "private prompt must not be printed",
            "extra": {"event": event, **extra},
        }
    }


def test_timing_summary_can_group_requests_by_tmux_pane(tmp_path: Path) -> None:
    log_path = tmp_path / "server.log"
    records = [
        _record(
            "request.completed",
            request_id="req_a",
            fcc_launch_id="tmux:%4",
            duration_ms=10_000,
            outcome="success",
            response_send_wait_ms=125,
            response_send_max_ms=80,
            response_chunk_gap_max_ms=450,
        ),
        _record(
            "request.completed",
            request_id="req_b",
            fcc_launch_id="tmux:%2",
            duration_ms=20_000,
            outcome="cancelled",
            response_send_wait_ms=20,
        ),
        _record(
            "request.completed",
            request_id="req_c",
            duration_ms=30_000,
            outcome="success",
        ),
        _record(
            "provider.timing.admission_completed",
            request_id="req_a",
            fcc_launch_id="tmux:%4",
            provider="nvidia_nim",
            admission_wait_ms=500,
        ),
        _record(
            "provider.timing.stream_finished",
            request_id="req_a",
            fcc_launch_id="tmux:%4",
            provider="nvidia_nim",
            upstream_model="model-a",
            attempt=1,
            stream_elapsed_ms=900,
            provider_output_wait_ms=300,
            provider_output_wait_max_ms=60_000,
            downstream_pause_ms=400,
            output_frame_count=0,
            prompt_size_bytes=1000,
            connection_state="reused",
            exception_type="ReadTimeout",
            outcome="interrupted",
        ),
        _record(
            "provider.timing.stream_finished",
            request_id="req_a",
            fcc_launch_id="tmux:%4",
            provider="nvidia_nim",
            upstream_model="model-a",
            attempt=2,
            stream_elapsed_ms=45_000,
            provider_output_wait_max_ms=45_000,
            output_frame_count=0,
            exception_type="FirstFrameTimeout",
            outcome="interrupted",
        ),
        _record(
            "provider.timing.stream_progress",
            request_id="req_a",
            fcc_launch_id="tmux:%4",
            phase="awaiting_provider_output",
            stream_elapsed_ms=700,
        ),
    ]
    _ = log_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "fcc_timing.py"

    result = subprocess.run(
        [sys.executable, str(script), "--per-session", str(log_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (
        "Per-session attribution: 2/3 completed requests, 3/3 timing events, "
        "1/1 progress snapshots"
    ) in result.stdout
    assert "tmux pane %4: requests=1" in result.stdout
    assert "admission[n=1 median=500ms" in result.stdout
    assert "provider_wait[n=1 median=300ms" in result.stdout
    assert "http_send[n=1 median=125ms" in result.stdout
    assert "chunk_gap[n=1 median=450ms" in result.stdout
    assert "NIM prompt size per attempt (serialized prompt bytes): n=1 median=1000" in (
        result.stdout
    )
    assert "NIM attempt connection states: {'reused': 1, 'unknown': 1}" in result.stdout
    assert (
        "NIM attempt exception types: {'FirstFrameTimeout': 1, 'ReadTimeout': 1}"
        in result.stdout
    )
    assert (
        "NIM zero-frame attempts with >=55s next-output wait: 1 across 1 requests"
        in (result.stdout)
    )
    assert (
        "NIM first-output timeout attempts: 1 across 1 requests; "
        "wait_p95_ms=45000 max_ms=45000"
    ) in result.stdout
    assert "Peak admission attempts in any rolling 60s: all_providers=1 nim=1" in (
        result.stdout
    )
    assert "Active stream progress snapshots: n=1" in result.stdout
    assert "private prompt" not in result.stdout
