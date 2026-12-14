"""Read-only auto-routing dashboard endpoints."""

from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request

from free_claude_code.autorouter.decision_log import log_path
from free_claude_code.autorouter.report import (
    aggregate,
    aggregate_models,
    cost_breakdown,
    parse_prices,
    parse_since,
    read_tail,
    read_window,
)
from free_claude_code.config.settings import Settings

from .admin_security import require_loopback_admin
from .dependencies import get_services
from .ports import ApiServices

router = APIRouter()

_TAIL_LIMIT = 50


def _model_prices(services: ApiServices) -> dict[str, float]:
    snapshot = services.requests.catalog_snapshot()
    return {
        info.model_id: info.input_price_per_token * 1_000_000
        for info in snapshot.cached_prefixed_model_infos()
        if info.input_price_per_token is not None
    }


def _session_filter(rows: tuple[dict[str, object], ...], session: str | None):
    if session is None:
        return rows
    return tuple(row for row in rows if str(row.get("session")) == session)


def _payload(
    settings: Settings,
    rows: tuple[dict[str, object], ...],
    *,
    since_label: str,
    offset: int,
    truncated: bool,
    skipped: int,
    model_prices: dict[str, float],
) -> dict[str, object]:
    tier_prices = parse_prices(settings.auto_routing_prices)
    summary = aggregate(rows, tier_prices)
    models = aggregate_models(rows, tier_prices, model_prices)
    cost = cost_breakdown(models, tier_prices)
    return {
        "window": {
            "since": since_label,
            "records": summary.total,
            "after": offset,
            "truncated": truncated,
            "skipped_lines": skipped,
        },
        "tier_mix": summary.served,
        "escalation_rate": summary.escalation_rate,
        "secondary_rate": summary.secondary_rate,
        "avg_latency_ms": summary.avg_latency_ms,
        "input_tokens": summary.input_tokens,
        "cost": {
            "estimated_usd": cost.estimated_usd,
            "baseline_heavy_usd": cost.baseline_heavy_usd,
            "saved_usd": cost.saved_usd,
            "priced_by_model": cost.priced_by_model,
            "priced_by_tier": cost.priced_by_tier,
            "unpriced": cost.unpriced,
        },
        "models": [
            {
                "model": item.model,
                "requests": item.requests,
                "tiers": item.tiers,
                "input_tokens": item.input_tokens,
                "avg_latency_ms": item.avg_latency_ms,
                "usd_per_1m_input": item.usd_per_1m_input,
                "price_source": item.price_source,
            }
            for item in models
        ],
        "tail": list(rows[-_TAIL_LIMIT:]),
    }


@router.get("/admin/api/routing")
def routing_summary(
    request: Request,
    since: str = "24h",
    after: int | None = None,
    session: str | None = None,
    services: ApiServices = Depends(get_services),
):
    """Auto-routing decisions for the Admin dashboard."""
    require_loopback_admin(request)
    if after is not None and after < 0:
        raise HTTPException(status_code=400, detail="after must be >= 0")
    settings = services.requests.catalog_snapshot().settings
    since_dt: datetime = parse_since(since, datetime.now(UTC))
    path: Path = log_path()
    window = (
        read_tail(path, after, since_dt)
        if after is not None
        else read_window(path, since_dt)
    )
    rows = _session_filter(window.rows, session)
    return _payload(
        settings,
        rows,
        since_label=since,
        offset=window.offset,
        truncated=window.truncated,
        skipped=window.skipped_lines,
        model_prices=_model_prices(services),
    )
