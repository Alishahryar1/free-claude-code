import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from free_claude_code.autorouter.auto import AutoDecision
from free_claude_code.autorouter.classify import Tier
from free_claude_code.autorouter.decision_log import record_auto_decision
from free_claude_code.autorouter.report import (
    aggregate,
    parse_prices,
    parse_since,
    read_records,
    render,
)

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def _row(
    ts: datetime,
    served: str,
    tokens: int,
    escalations: tuple[str, ...] = (),
    secondary: bool = False,
) -> dict[str, object]:
    return {
        "ts": ts.isoformat(),
        "served": served,
        "input_tokens": tokens,
        "escalations": list(escalations),
        "secondary": secondary,
        "latency_ms": 100,
    }


def test_parse_since_units_and_invalid() -> None:
    assert parse_since("7d", NOW) == NOW - timedelta(days=7)
    assert parse_since("30m", NOW) == NOW - timedelta(minutes=30)
    with pytest.raises(ValueError):
        parse_since("7w", NOW)


def test_parse_prices_defaults_and_rejects_unknown_tier() -> None:
    assert parse_prices(None) == {"light": 0.0, "standard": 0.0, "heavy": 0.0}
    assert parse_prices('{"heavy": 3}')["heavy"] == 3.0
    with pytest.raises(ValueError):
        parse_prices('{"ultra": 9}')


def test_aggregate_cost_and_rates() -> None:
    rows = [
        _row(NOW, "light", 1_000_000),
        _row(NOW, "heavy", 1_000_000, escalations=("error_streak",), secondary=True),
    ]
    summary = aggregate(rows, {"light": 0.0, "standard": 1.0, "heavy": 3.0})
    assert summary.total == 2
    assert summary.served == {"light": 1, "standard": 0, "heavy": 1}
    assert summary.escalation_rate == 0.5
    assert summary.secondary_rate == 0.5
    assert summary.cost == pytest.approx(3.0)
    assert summary.baseline_cost == pytest.approx(6.0)


def test_render_sample_log(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    rows = [_row(NOW, "light", 400), _row(NOW - timedelta(days=30), "heavy", 400)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    kept = read_records(path, NOW - timedelta(days=7))
    assert len(kept) == 1
    out = render(aggregate(kept, {"light": 0.0, "heavy": 3.0}), "7d")
    assert "decisions        1" in out
    assert "saved            $0.0012" in out


def test_writer_stores_no_prompt_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "free_claude_code.autorouter.decision_log.log_path",
        lambda: tmp_path / "decisions.jsonl",
    )
    secret = "SUPER-SECRET-PROMPT-TEXT"
    decision = AutoDecision(
        model="free/light-model",
        session="session-abc",
        turn="turn123",
        proposed=Tier.LIGHT,
        locked=Tier.LIGHT,
        served=Tier.LIGHT,
        confidence=0.9,
        reasons=("short prompt",),
        secondary=False,
    )
    raw = {"messages": [{"role": "user", "content": secret}]}
    record_auto_decision(decision, raw, latency_ms=12, escalation=None)

    text = (tmp_path / "decisions.jsonl").read_text(encoding="utf-8")
    assert secret not in text
    assert "session-abc" not in text
    assert json.loads(text)["served"] == "light"


def test_escalation_arg_reaches_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "free_claude_code.autorouter.decision_log.log_path",
        lambda: tmp_path / "decisions.jsonl",
    )
    decision = AutoDecision(
        model="m",
        session=None,
        turn="t",
        proposed=Tier.LIGHT,
        locked=Tier.STANDARD,
        served=Tier.STANDARD,
        confidence=0.5,
        reasons=(),
        secondary=False,
    )
    record_auto_decision(
        decision, {"messages": []}, latency_ms=1, escalation="context_overflow"
    )
    row: dict[str, object] = json.loads((tmp_path / "decisions.jsonl").read_text())
    assert row["escalations"] == ["context_overflow"]
    assert row["session"] == "none"


def test_log_rotates_and_keeps_one_archive(tmp_path: Path) -> None:
    from free_claude_code.autorouter.decision_log import (
        DecisionRecord,
        append_record,
        rotated_path,
    )

    path = tmp_path / "decisions.jsonl"
    record = DecisionRecord(
        ts=NOW.isoformat(),
        session="s",
        turn="t",
        proposed="light",
        locked="light",
        served="light",
        model="open_router/x",
        confidence=1.0,
        reasons=("r",),
        secondary=False,
        escalations=(),
        input_tokens=1,
        latency_ms=1,
    )
    append_record(record, path, max_bytes=10)
    append_record(record, path, max_bytes=10)
    append_record(record, path, max_bytes=10)

    archive = rotated_path(path)
    assert archive.exists()
    # Only the active file and one archive exist; no .1.1 chain.
    assert not rotated_path(archive).exists()
    assert path.exists()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_cli_archive_flag_reads_the_rotated_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from free_claude_code.autorouter import report as report_module

    active = tmp_path / "decisions.jsonl"
    archive = tmp_path / "decisions.jsonl.1"
    from datetime import UTC, datetime

    row = {
        "ts": datetime.now(UTC).isoformat(),
        "served": "heavy",
        "input_tokens": 100,
        "latency_ms": 5,
        "escalations": [],
        "secondary": False,
    }
    active.write_text("", encoding="utf-8")
    archive.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(report_module, "log_path", lambda: active)
    monkeypatch.setattr(report_module, "rotated_path", lambda _p: archive)

    assert report_module.main(["stats", "--since", "7d", "--archive"]) == 0
    assert "decisions        1" in capsys.readouterr().out
