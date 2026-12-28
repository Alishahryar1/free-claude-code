"""Provider-stream instrumentation for the server health dashboard."""

import time

import pytest

from free_claude_code.application.execution import _InstrumentedStream
from free_claude_code.core.server_telemetry import ServerTelemetry
from free_claude_code.core.stream_output import StreamOutput


@pytest.mark.asyncio
async def test_successful_stream_metrics_count_bytes_once(monkeypatch) -> None:
    collector = ServerTelemetry()
    monkeypatch.setattr("free_claude_code.application.execution.telemetry", collector)
    collector.request_started(
        provider="provider",
        model="model",
        wire_api="messages",
        input_tokens=5,
    )

    async def source():
        yield StreamOutput(("four",))

    stream = _InstrumentedStream(
        source(),
        provider="provider",
        model="model",
        wire_api="messages",
        request_id="request",
        input_tokens=5,
        start_time=time.monotonic(),
    )
    chunks = [chunk async for chunk in stream]

    snapshot = collector.snapshot()
    assert chunks == [StreamOutput(("four",))]
    assert snapshot["requests_total"] == 1
    assert snapshot["tokens_in"] == 5
    assert snapshot["tokens_out"] == 1
    assert snapshot["bytes_out"] == 4
    assert snapshot["history"][0]["outcome"] == "ok"


@pytest.mark.asyncio
async def test_failed_stream_records_partial_bytes_and_error(monkeypatch) -> None:
    collector = ServerTelemetry()
    monkeypatch.setattr("free_claude_code.application.execution.telemetry", collector)
    collector.request_started(
        provider="provider",
        model="model",
        wire_api="messages",
        input_tokens=0,
    )

    async def source():
        yield StreamOutput(("part",))
        raise RuntimeError("upstream failed")

    stream = _InstrumentedStream(
        source(),
        provider="provider",
        model="model",
        wire_api="messages",
        request_id="request",
        input_tokens=0,
        start_time=time.monotonic(),
    )
    with pytest.raises(RuntimeError, match="upstream failed"):
        async for _chunk in stream:
            pass

    snapshot = collector.snapshot()
    assert snapshot["requests_failed"] == 1
    assert snapshot["bytes_out"] == 4
    assert snapshot["history"][0]["outcome"] == "error"
