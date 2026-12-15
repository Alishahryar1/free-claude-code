import json
from pathlib import Path

import pytest

from free_claude_code.autorouter.report import (
    aggregate,
    aggregate_models,
    cost_breakdown,
)

PRICES = {"light": 0.0, "standard": 1.0, "heavy": 3.0}


def _row(model: str, served: str, tokens: int, latency: int = 100) -> dict[str, object]:
    return {
        "model": model,
        "served": served,
        "escalations": [],
        "secondary": False,
        "input_tokens": tokens,
        "latency_ms": latency,
    }


def test_aggregate_models_groups_by_model_and_tier() -> None:
    rows = [
        _row("open_router/cheap", "light", 1_000, 80),
        _row("open_router/cheap", "light", 1_000, 120),
        _row("open_router/dear", "heavy", 2_000, 400),
    ]
    models = aggregate_models(rows, PRICES, {"open_router/cheap": 0.1})
    by_name = {m.model: m for m in models}
    assert [m.model for m in models] == ["open_router/cheap", "open_router/dear"]
    cheap = by_name["open_router/cheap"]
    assert cheap.requests == 2
    assert cheap.tiers == {"light": 2}
    assert cheap.input_tokens == 2_000
    assert cheap.avg_latency_ms == 100
    assert cheap.usd_per_1m_input == 0.1
    assert cheap.price_source == "model"


def test_unknown_model_price_falls_back_to_tier_price() -> None:
    rows = [_row("open_router/unknown", "heavy", 1_000)]
    (only,) = aggregate_models(rows, PRICES, {})
    assert only.usd_per_1m_input == 3.0
    assert only.price_source == "tier"


def test_zero_tier_price_is_still_a_tier_price() -> None:
    rows = [_row("open_router/free", "light", 1_000)]
    (only,) = aggregate_models(rows, PRICES, {})
    assert only.usd_per_1m_input == 0.0
    assert only.price_source == "tier"


def test_render_by_model_lines() -> None:
    from free_claude_code.autorouter.report import render_by_model

    rows = [_row("open_router/cheap", "light", 1_000_000)]
    models = aggregate_models(rows, PRICES, {"open_router/cheap": 0.1})
    text = render_by_model(models)
    assert "open_router/cheap" in text
    assert "$0.1000" in text


def test_cost_breakdown_counts_price_sources() -> None:
    rows = [
        _row("open_router/cheap", "light", 1_000_000),
        _row("open_router/dear", "heavy", 1_000_000),
        _row("open_router/free", "light", 1_000_000),
    ]
    models = aggregate_models(
        rows, PRICES, {"open_router/cheap": 0.1, "open_router/dear": 3.0}
    )
    cost = cost_breakdown(models, PRICES)
    assert cost.priced_by_model == 2
    assert cost.priced_by_tier == 1
    assert cost.unpriced == 0
    assert cost.estimated_usd == 0.1 + 3.0 + 0.0
    assert cost.baseline_heavy_usd == 9.0
    assert cost.saved_usd == cost.baseline_heavy_usd - cost.estimated_usd


def test_naive_timestamp_line_is_skipped() -> None:
    from datetime import UTC, datetime

    from free_claude_code.autorouter.report import _parse_lines

    raw = b'{"ts": "2026-12-13T12:00:00", "served": "light", "input_tokens": 1, "latency_ms": 1, "escalations": [], "secondary": false}\n'
    rows, skipped = _parse_lines(raw, datetime(2026, 12, 13, tzinfo=UTC))
    assert rows == []
    assert skipped == 1


def test_missing_required_field_line_is_skipped() -> None:
    from datetime import UTC, datetime

    from free_claude_code.autorouter.report import _parse_lines

    raw = b'{"ts": "2026-12-13T12:00:00+00:00"}\n'
    rows, skipped = _parse_lines(raw, datetime(2026, 12, 13, tzinfo=UTC))
    assert rows == []
    assert skipped == 1


def test_multitier_model_is_priced_per_tier() -> None:
    """A model that escalates light->heavy must not be billed entirely at light."""
    rows = [
        _row("open_router/flappy", "light", 1_000_000),
        _row("open_router/flappy", "heavy", 1_000_000),
    ]
    (only,) = aggregate_models(rows, PRICES, {})
    # 1M tokens at light ($0) + 1M at heavy ($3) = $3, not $6 (all heavy)
    # and not $0 (all light, the old first_tier bug).
    assert only.estimated_usd == pytest.approx(3.0)
    cost = cost_breakdown([only], PRICES)
    assert cost.estimated_usd == pytest.approx(3.0)
    assert cost.baseline_heavy_usd == pytest.approx(6.0)


def test_cost_breakdown_matches_aggregate_for_multitier() -> None:
    rows = [
        _row("open_router/flappy", "light", 1_000_000),
        _row("open_router/flappy", "heavy", 1_000_000),
    ]
    tier_cost = aggregate(rows, PRICES).cost
    model_cost = cost_breakdown(aggregate_models(rows, PRICES, {}), PRICES)
    assert model_cost.estimated_usd == pytest.approx(tier_cost)


def test_read_records_skips_malformed_and_caps(tmp_path: Path) -> None:
    """The CLI entry point must not 500 on a hand-edited or huge log."""
    from datetime import UTC, datetime, timedelta

    from free_claude_code.autorouter.report import read_records

    path = tmp_path / "decisions.jsonl"
    good = {
        "ts": datetime.now(UTC).isoformat(),
        "served": "light",
        "input_tokens": 1,
        "latency_ms": 1,
        "escalations": [],
        "secondary": False,
    }
    path.write_text(
        json.dumps(good) + "\nnot json\n" + json.dumps(good) + "\n",
        encoding="utf-8",
    )
    rows = read_records(path, datetime.now(UTC) - timedelta(days=1))
    assert len(rows) == 2
