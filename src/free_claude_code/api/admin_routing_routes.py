"""Read-only auto-routing dashboard endpoints."""

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.autorouter.decision_log import log_path
from free_claude_code.autorouter.report import (
    ModelSummary,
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


def _model_prices(model_infos: Iterable[ProviderModelInfo]) -> dict[str, float]:
    return {
        info.model_id: info.input_price_per_token * 1_000_000
        for info in model_infos
        if info.input_price_per_token is not None
    }


def _display_names(
    settings: Settings, models: Sequence[ModelSummary]
) -> dict[str, str]:
    """Short provider labels for model refs, so the table does not show raw ids."""
    names: dict[str, str] = {}
    for item in models:
        ref = item.model
        provider_id = ref.partition("/")[0]
        if not provider_id:
            continue
        definition = settings.custom_provider(provider_id)
        names[ref] = (
            f"{definition.display_name}/{ref.partition('/')[2]}" if definition else ref
        )
    return names


def _session_filter(
    rows: tuple[dict[str, object], ...], session: str | None
) -> tuple[dict[str, object], ...]:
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
            # False when neither a model price nor a non-zero tier price exists,
            # so the UI can show "not set" instead of a misleading $0.0000.
            "prices_configured": bool(model_prices) or any(tier_prices.values()),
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
        "display_names": _display_names(settings, models),
        "sessions": sorted(
            {str(row.get("session", "")) for row in rows if row.get("session")}
        )[:20],
        "tail": list(rows[-_TAIL_LIMIT:]),
    }


@router.get("/admin/api/routing")
async def routing_summary(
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
    since_dt: datetime = parse_since(since, datetime.now(UTC))
    # Read the catalog snapshot on the event loop: it mutates the model cache's
    # provider map, which a worker thread must not touch concurrently.
    snapshot = services.requests.catalog_snapshot()
    settings = snapshot.settings
    model_infos = snapshot.cached_prefixed_model_infos()
    path: Path = log_path()
    window = (
        await run_in_threadpool(read_tail, path, after, since_dt)
        if after is not None
        else await run_in_threadpool(read_window, path, since_dt)
    )
    rows = _session_filter(window.rows, session)
    return _payload(
        settings,
        rows,
        since_label=since,
        offset=window.offset,
        truncated=window.truncated,
        skipped=window.skipped_lines,
        model_prices=_model_prices(model_infos),
    )
