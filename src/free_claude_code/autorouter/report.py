"""Aggregate routing decision logs and print them via ``fcc-routing stats``."""

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from free_claude_code.config.loader import get_settings

from .decision_log import log_path, rotated_path

_SINCE_RE = re.compile(r"(\d+)([mhd])")
_TIERS = ("light", "standard", "heavy")


def _parse_object(raw: str) -> dict[str, object]:
    parsed: object = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return {str(key): value for key, value in parsed.items()}


def parse_since(value: str, now: datetime) -> datetime:
    match = _SINCE_RE.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"invalid --since {value!r}; use e.g. 30m, 24h, 7d")
    amount, unit = int(match.group(1)), match.group(2)
    if unit == "m":
        return now - timedelta(minutes=amount)
    if unit == "h":
        return now - timedelta(hours=amount)
    return now - timedelta(days=amount)


def parse_prices(raw: str | None) -> dict[str, float]:
    """Parse ``{"light": 0, "heavy": 3}`` ($ per 1M input tokens). Missing tier = 0."""
    prices = dict.fromkeys(_TIERS, 0.0)
    if not raw:
        return prices
    for tier, value in _parse_object(raw).items():
        if tier not in prices:
            raise ValueError(f"unknown tier in AUTO_ROUTING_PRICES: {tier!r}")
        prices[tier] = float(str(value))
    return prices


def read_records(path: Path, since: datetime) -> list[dict[str, object]]:
    """Read a bounded window. Kept as the CLI's entry point.

    Delegates to ``read_window`` so the CLI gets the same size cap, schema
    validation and partial-line handling as the dashboard instead of loading
    the whole file and raising on the first malformed row.
    """
    return list(read_window(path, since).rows)


@dataclass(frozen=True, slots=True)
class LogWindow:
    rows: tuple[dict[str, object], ...]
    offset: int
    truncated: bool
    skipped_lines: int


_REQUIRED_FIELDS = (
    "ts",
    "input_tokens",
    "served",
    "latency_ms",
    "escalations",
    "secondary",
)


def _parse_lines(raw: bytes, since: datetime) -> tuple[list[dict[str, object]], int]:
    """Parse complete JSONL lines; malformed ones are skipped, never fatal."""
    rows: list[dict[str, object]] = []
    skipped = 0
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = _parse_object(line)
            if any(key not in row for key in _REQUIRED_FIELDS):
                raise KeyError("missing field")
            timestamp = datetime.fromisoformat(str(row["ts"]))
            if timestamp.tzinfo is None:
                raise ValueError("naive timestamp")
            int(str(row["input_tokens"]))
            int(str(row["latency_ms"]))
            served = str(row["served"])
            if served not in _TIERS:
                raise ValueError(f"unknown tier {served!r}")
            keep = timestamp >= since
        except ValueError, KeyError, TypeError:
            skipped += 1
            continue
        if keep:
            rows.append(row)
    return rows, skipped


def _complete_prefix(buffer: bytes) -> bytes:
    """Drop a trailing partial line so a writer mid-append is re-read next poll."""
    if buffer.endswith(b"\n"):
        return buffer
    cut = buffer.rfind(b"\n")
    return buffer[: cut + 1] if cut >= 0 else b""


def read_window(
    path: Path,
    since: datetime,
    *,
    chunk: int = 262_144,
    cap: int = 8_388_608,
) -> LogWindow:
    """Read backward from EOF until the window is covered or the cap is hit."""
    if not path.exists():
        return LogWindow((), 0, False, 0)
    size = path.stat().st_size
    consumed = 0
    pos = size
    with path.open("rb") as handle:
        buffer = b""
        while pos > 0 and consumed < cap:
            step = min(chunk, pos, cap - consumed)
            pos -= step
            handle.seek(pos)
            buffer = handle.read(step) + buffer
            consumed += step
    truncated = pos > 0
    if truncated:
        # The first line is probably cut mid-record; drop it.
        buffer = buffer.split(b"\n", 1)[1] if b"\n" in buffer else b""
    complete = _complete_prefix(buffer)
    rows, skipped = _parse_lines(complete, since)
    return LogWindow(
        tuple(rows), size - (len(buffer) - len(complete)), truncated, skipped
    )


def read_tail(
    path: Path,
    offset: int,
    since: datetime,
    *,
    cap: int = 8_388_608,
) -> LogWindow:
    """Read records appended past a byte offset, bounded by ``cap`` bytes."""
    if not path.exists():
        return LogWindow((), offset, False, 0)
    size = path.stat().st_size
    if offset > size or size - offset > cap:
        # Restart from the beginning when the log was replaced or the tail is
        # larger than the cap; ``truncated`` surfaces the capped slice.
        return read_window(path, since, cap=cap)
    with path.open("rb") as handle:
        handle.seek(offset)
        buffer = handle.read()
    complete = _complete_prefix(buffer)
    rows, skipped = _parse_lines(complete, since)
    return LogWindow(tuple(rows), offset + len(complete), False, skipped)


@dataclass(frozen=True, slots=True)
class Summary:
    total: int
    served: dict[str, int]
    escalation_rate: float
    secondary_rate: float
    input_tokens: int
    cost: float
    baseline_cost: float
    avg_latency_ms: float


def aggregate(
    rows: Sequence[Mapping[str, object]], prices: dict[str, float]
) -> Summary:
    """Cost uses input tokens only (output tokens are not logged on streams)."""
    total = len(rows)
    tokens = [int(str(row["input_tokens"])) for row in rows]
    served = [str(row["served"]) for row in rows]
    cost = sum(t * prices[tier] for t, tier in zip(tokens, served, strict=True))
    latencies = [int(str(row["latency_ms"])) for row in rows]
    return Summary(
        total=total,
        served={tier: served.count(tier) for tier in _TIERS},
        escalation_rate=_rate(sum(bool(row["escalations"]) for row in rows), total),
        secondary_rate=_rate(sum(bool(row["secondary"]) for row in rows), total),
        input_tokens=sum(tokens),
        cost=cost / 1_000_000,
        baseline_cost=sum(tokens) * prices["heavy"] / 1_000_000,
        avg_latency_ms=(sum(latencies) / total) if total else 0,
    )


def _rate(part: int, total: int) -> float:
    return part / total if total else 0.0


@dataclass(frozen=True, slots=True)
class ModelSummary:
    model: str
    requests: int
    tiers: dict[str, int]
    input_tokens: int
    avg_latency_ms: float
    usd_per_1m_input: float | None
    price_source: str
    # Total estimated cost for this model's requests; per-tier when the price
    # came from AUTO_ROUTING_PRICES, flat when it came from the model catalog.
    estimated_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    estimated_usd: float
    baseline_heavy_usd: float
    saved_usd: float
    priced_by_model: int
    priced_by_tier: int
    unpriced: int


@dataclass(slots=True)
class _ModelAcc:
    requests: int = 0
    tiers: dict[str, int] = field(default_factory=dict)
    tokens: int = 0
    latency_total: int = 0
    first_tier: str = ""
    tokens_by_tier: dict[str, int] = field(default_factory=dict)


def aggregate_models(
    rows: Sequence[Mapping[str, object]],
    tier_prices: dict[str, float],
    model_prices: Mapping[str, float],
) -> list[ModelSummary]:
    """Group rows by model, newest data only; sorted by request count."""
    grouped: dict[str, _ModelAcc] = {}
    for row in rows:
        model = str(row.get("model", ""))
        if not model:
            continue
        acc = grouped.setdefault(model, _ModelAcc())
        if not acc.first_tier:
            acc.first_tier = str(row.get("served", ""))
        acc.requests += 1
        tier = str(row.get("served", ""))
        acc.tiers[tier] = acc.tiers.get(tier, 0) + 1
        tokens = int(str(row.get("input_tokens", 0)))
        acc.tokens += tokens
        acc.tokens_by_tier[tier] = acc.tokens_by_tier.get(tier, 0) + tokens
        acc.latency_total += int(str(row.get("latency_ms", 0)))

    summaries: list[ModelSummary] = []
    for model, acc in grouped.items():
        if model in model_prices:
            usd, source = model_prices[model], "model"
            estimated = acc.tokens * usd / 1_000_000
        else:
            usd, source = tier_prices[acc.first_tier], "tier"
            # A model can serve several tiers. Price each tier's tokens at that
            # tier, or a light-to-heavy escalation is billed as light.
            estimated = sum(
                tokens * tier_prices.get(tier, 0.0) / 1_000_000
                for tier, tokens in acc.tokens_by_tier.items()
            )
        summaries.append(
            ModelSummary(
                model=model,
                requests=acc.requests,
                tiers=dict(acc.tiers),
                input_tokens=acc.tokens,
                avg_latency_ms=acc.latency_total / acc.requests,
                usd_per_1m_input=usd,
                price_source=source,
                estimated_usd=estimated,
            )
        )
    summaries.sort(key=lambda item: item.requests, reverse=True)
    return summaries


def cost_breakdown(
    summaries: Sequence[ModelSummary], tier_prices: dict[str, float]
) -> CostBreakdown:
    priced_by_model = priced_by_tier = 0
    estimated = 0.0
    tokens_total = 0
    for summary in summaries:
        tokens_total += summary.input_tokens
        if summary.usd_per_1m_input is None:
            continue
        estimated += summary.estimated_usd
        if summary.price_source == "model":
            priced_by_model += summary.requests
        else:
            priced_by_tier += summary.requests
    baseline = tokens_total * tier_prices["heavy"] / 1_000_000
    unpriced = sum(s.requests for s in summaries) - (priced_by_model + priced_by_tier)
    return CostBreakdown(
        estimated_usd=estimated,
        baseline_heavy_usd=baseline,
        saved_usd=baseline - estimated,
        priced_by_model=priced_by_model,
        priced_by_tier=priced_by_tier,
        unpriced=unpriced,
    )


def render(summary: Summary, since_label: str) -> str:
    lines = [
        f"Auto routing stats (since {since_label})",
        f"decisions        {summary.total}",
    ]
    for tier in _TIERS:
        count = summary.served[tier]
        share = _rate(count, summary.total) * 100
        lines.append(f"  {tier:<14} {count:>6}  ({share:5.1f}%)")
    lines += [
        f"escalation rate  {summary.escalation_rate * 100:.1f}%",
        f"secondary rate   {summary.secondary_rate * 100:.1f}%"
        "  (served by non-primary model in tier)",
        f"input tokens     {summary.input_tokens} (estimated, chars/4)",
        f"est. cost        ${summary.cost:.4f}",
        f"always-HEAVY     ${summary.baseline_cost:.4f}",
        f"saved            ${summary.baseline_cost - summary.cost:.4f}",
        f"avg latency      {summary.avg_latency_ms:.0f} ms (to response start)",
    ]
    return "\n".join(lines)


def render_by_model(models: Sequence[ModelSummary]) -> str:
    lines = ["model                          reqs  $/1M"]
    for item in models:
        price = (
            "n/a" if item.usd_per_1m_input is None else f"${item.usd_per_1m_input:.4f}"
        )
        lines.append(f"{item.model:<30} {item.requests:>4}  {price}")
    return "\n".join(lines)


@dataclass
class _Args:
    command: str = ""
    since: str = "7d"
    path: Path | None = None
    by_model: bool = False
    archive: bool = False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fcc-routing")
    sub = parser.add_subparsers(dest="command", required=True)
    stats = sub.add_parser("stats", help="Summarize auto routing decisions.")
    stats.add_argument("--since", default="7d", help="Window: 30m, 24h, 7d.")
    stats.add_argument("--path", type=Path, default=None, help="Decision log file.")
    stats.add_argument("--by-model", action="store_true", help="Per-model totals.")
    stats.add_argument(
        "--archive",
        action="store_true",
        help="Read the rotated archive (decisions.jsonl.1) instead of the active log.",
    )
    args = parser.parse_args(argv, namespace=_Args())

    now = datetime.now(UTC)
    since = parse_since(args.since, now)
    prices = parse_prices(get_settings().auto_routing_prices)
    if args.path is not None:
        log_file = args.path
    elif args.archive:
        log_file = rotated_path(log_path())
    else:
        log_file = log_path()
    rows = read_records(log_file, since)
    if args.by_model:
        print(render_by_model(aggregate_models(rows, prices, {})))
        return 0
    print(render(aggregate(rows, prices), args.since))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
