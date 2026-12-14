# Auto-Routing Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a read-only Routing tab to the Admin UI that reports which models served which tier, what auto routing cost, whether it is healthy, and the newest decisions.

**Architecture:** Pure aggregation functions in `autorouter/report.py` read the append-only decision log backward from EOF. One FastAPI route under `/admin/api/routing` serves JSON over them. One vanilla-JS tab in the existing Admin UI renders it and polls while visible.

**Tech Stack:** Python 3.14, FastAPI, pytest; vanilla JS + `admin.css`, no framework.

**Spec:** `docs/superpowers/specs/2026-12-13-auto-routing-dashboard-design.md`

## Global Constraints

- Every admin route calls `require_loopback_admin(request)` (see `api/admin_security.py`).
- Never read the whole log with `read_text()` from the API path; read backward from EOF with a size cap.
- Never log, return, or render prompt or response text. The log has none; keep it that way.
- `served` is historical; never re-derive a tier from current `AUTO_*_MODELS`.
- Price order: model `input_price_per_token` × 1e6, else tier price from `AUTO_ROUTING_PRICES`, else unpriced.
- Add every new admin asset to `_ADMIN_ASSET_FILENAMES` in `api/admin_routes.py`.
- Ruff + pyrefly must pass; run `uv run ruff check src tests` and `uv run pyrefly check <files>` before each commit.

---

### Task 1: Windowed log reading

**Files:**
- Modify: `src/free_claude_code/autorouter/report.py` (add functions after `read_records`, ~line 58)
- Test: `tests/autorouter/test_report_window.py` (create)

**Interfaces:**
- Consumes: `log_path`, `parse_since`, `_parse_object` (all existing in `report.py`).
- Produces:
  - `@dataclass(frozen=True, slots=True) class LogWindow: rows: tuple[dict[str, object], ...]; offset: int; truncated: bool; skipped_lines: int`
  - `def read_window(path: Path, since: datetime, *, chunk: int = 262_144, cap: int = 8_388_608) -> LogWindow`
  - `def read_tail(path: Path, offset: int, since: datetime) -> LogWindow`

- [ ] **Step 1: Write the failing test**

Create `tests/autorouter/test_report_window.py`:

```python
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from free_claude_code.autorouter.report import read_tail, read_window

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def _row(ts: datetime, served: str = "light") -> dict[str, object]:
    return {"ts": ts.isoformat(), "served": served, "input_tokens": 10,
            "latency_ms": 50, "model": "open_router/x"}


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_read_window_keeps_only_rows_inside_window(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    _write(path, [_row(NOW), _row(NOW - timedelta(days=30))])
    window = read_window(path, NOW - timedelta(days=7))
    assert len(window.rows) == 1
    assert window.truncated is False
    assert window.offset == path.stat().st_size


def test_read_window_missing_file_is_empty(tmp_path: Path) -> None:
    window = read_window(tmp_path / "absent.jsonl", NOW - timedelta(days=1))
    assert window.rows == ()
    assert window.offset == 0
    assert window.skipped_lines == 0


def test_read_window_skips_malformed_lines_and_counts_them(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    path.write_text(
        json.dumps(_row(NOW)) + "\nnot json\n" + json.dumps(_row(NOW)) + "\n",
        encoding="utf-8",
    )
    window = read_window(path, NOW - timedelta(days=1))
    assert len(window.rows) == 2
    assert window.skipped_lines == 1


def test_read_window_flags_truncation_at_the_cap(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    _write(path, [_row(NOW) for _ in range(500)])
    window = read_window(path, NOW - timedelta(days=1), chunk=64, cap=256)
    assert window.truncated is True
    assert len(window.rows) < 500


def test_read_tail_returns_only_new_lines(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    _write(path, [_row(NOW)])
    first = read_window(path, NOW - timedelta(days=1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(NOW, "heavy")) + "\n")
    tail = read_tail(path, first.offset, NOW - timedelta(days=1))
    assert len(tail.rows) == 1
    assert tail.rows[0]["served"] == "heavy"
    assert tail.offset > first.offset
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/autorouter/test_report_window.py -v`
Expected: FAIL — `ImportError: cannot import name 'read_window'`

- [ ] **Step 3: Implement**

In `src/free_claude_code/autorouter/report.py`, add after `read_records`:

```python
@dataclass(frozen=True, slots=True)
class LogWindow:
    rows: tuple[dict[str, object], ...]
    offset: int
    truncated: bool
    skipped_lines: int


def _parse_lines(raw: bytes, since: datetime) -> tuple[list[dict[str, object]], int]:
    rows: list[dict[str, object]] = []
    skipped = 0
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = _parse_object(line)
            timestamp = datetime.fromisoformat(str(row["ts"]))
        except (ValueError, KeyError):
            skipped += 1
            continue
        if timestamp >= since:
            rows.append(row)
    return rows, skipped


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
    rows, skipped = _parse_lines(buffer, since)
    return LogWindow(tuple(rows), size, truncated, skipped)


def read_tail(path: Path, offset: int, since: datetime) -> LogWindow:
    """Read records appended past a byte offset."""
    if not path.exists():
        return LogWindow((), offset, False, 0)
    size = path.stat().st_size
    if offset > size:
        # The log was truncated or replaced; restart from the beginning.
        return read_window(path, since)
    with path.open("rb") as handle:
        handle.seek(offset)
        buffer = handle.read()
    rows, skipped = _parse_lines(buffer, since)
    return LogWindow(tuple(rows), size, False, skipped)
```

Add `dataclass` to the existing imports (`from dataclasses import dataclass`).

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/autorouter/test_report_window.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/free_claude_code/autorouter/report.py tests/autorouter/test_report_window.py
git commit -m "feat(auto): read the decision log backward with a size cap"
```

---

### Task 2: Per-model aggregation and cost breakdown

**Files:**
- Modify: `src/free_claude_code/autorouter/report.py` (add after `aggregate`, ~line 96)
- Test: `tests/autorouter/test_report_models.py` (create)

**Interfaces:**
- Consumes: rows as produced by Task 1 (`model`, `served`, `input_tokens`, `latency_ms` keys).
- Produces:
  - `@dataclass(frozen=True, slots=True) class ModelSummary: model: str; requests: int; tiers: dict[str, int]; input_tokens: int; avg_latency_ms: float; usd_per_1m_input: float | None; price_source: str`
  - `@dataclass(frozen=True, slots=True) class CostBreakdown: estimated_usd: float; baseline_heavy_usd: float; saved_usd: float; priced_by_model: int; priced_by_tier: int; unpriced: int`
  - `def aggregate_models(rows: Sequence[Mapping[str, object]], tier_prices: dict[str, float], model_prices: Mapping[str, float]) -> list[ModelSummary]`
  - `def cost_breakdown(summaries: Sequence[ModelSummary], tier_prices: dict[str, float]) -> CostBreakdown`

- [ ] **Step 1: Write the failing test**

Create `tests/autorouter/test_report_models.py`:

```python
from free_claude_code.autorouter.report import (
    aggregate_models,
    cost_breakdown,
)

PRICES = {"light": 0.0, "standard": 1.0, "heavy": 3.0}


def _row(model: str, served: str, tokens: int, latency: int = 100) -> dict[str, object]:
    return {"model": model, "served": served, "input_tokens": tokens,
            "latency_ms": latency}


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/autorouter/test_report_models.py -v`
Expected: FAIL — `ImportError: cannot import name 'aggregate_models'`

- [ ] **Step 3: Implement**

In `src/free_claude_code/autorouter/report.py`, add after `aggregate`:

```python
@dataclass(frozen=True, slots=True)
class ModelSummary:
    model: str
    requests: int
    tiers: dict[str, int]
    input_tokens: int
    avg_latency_ms: float
    usd_per_1m_input: float | None
    price_source: str


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    estimated_usd: float
    baseline_heavy_usd: float
    saved_usd: float
    priced_by_model: int
    priced_by_tier: int
    unpriced: int


def aggregate_models(
    rows: Sequence[Mapping[str, object]],
    tier_prices: dict[str, float],
    model_prices: Mapping[str, float],
) -> list[ModelSummary]:
    """Group rows by model, newest data only; sorted by request count."""
    grouped: dict[str, dict[str, object]] = {}
    for row in rows:
        model = str(row.get("model", ""))
        if not model:
            continue
        bucket = grouped.setdefault(
            model, {"requests": 0, "tiers": {}, "tokens": 0, "latency": [], "served": []}
        )
        bucket["requests"] = int(str(bucket["requests"])) + 1
        tier = str(row.get("served", ""))
        tiers = bucket["tiers"]
        assert isinstance(tiers, dict)
        tiers[tier] = tiers.get(tier, 0) + 1
        bucket["tokens"] = int(str(bucket["tokens"])) + int(str(row.get("input_tokens", 0)))
        latency = bucket["latency"]
        assert isinstance(latency, list)
        latency.append(int(str(row.get("latency_ms", 0))))
        served = bucket["served"]
        assert isinstance(served, list)
        served.append(tier)

    summaries: list[ModelSummary] = []
    for model, bucket in grouped.items():
        latencies = bucket["latency"]
        assert isinstance(latencies, list)
        tokens = int(str(bucket["tokens"]))
        served = bucket["served"]
        assert isinstance(served, list)
        if model in model_prices:
            usd, source = model_prices[model], "model"
        else:
            usd, source = tier_prices[served[0]], "tier"
        summaries.append(
            ModelSummary(
                model=model,
                requests=int(str(bucket["requests"])),
                tiers=dict(bucket["tiers"]),  # type: ignore[arg-type]
                input_tokens=tokens,
                avg_latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
                usd_per_1m_input=usd,
                price_source=source,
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
        estimated += summary.input_tokens * summary.usd_per_1m_input / 1_000_000
        if summary.price_source == "model":
            priced_by_model += summary.requests
        else:
            priced_by_tier += summary.requests
    baseline = tokens_total * tier_prices["heavy"] / 1_000_000
    total_requests = priced_by_model + priced_by_tier
    unpriced = sum(s.requests for s in summaries) - total_requests
    return CostBreakdown(
        estimated_usd=estimated,
        baseline_heavy_usd=baseline,
        saved_usd=baseline - estimated,
        priced_by_model=priced_by_model,
        priced_by_tier=priced_by_tier,
        unpriced=unpriced,
    )
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/autorouter/test_report_models.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/free_claude_code/autorouter/report.py tests/autorouter/test_report_models.py
git commit -m "feat(auto): aggregate routing decisions per model with price sources"
```

---

### Task 3: The `/admin/api/routing` endpoint

**Files:**
- Create: `src/free_claude_code/api/admin_routing_routes.py`
- Modify: `src/free_claude_code/api/app.py:68` (include router)
- Test: `tests/api/test_admin_routing.py` (create)

**Interfaces:**
- Consumes: Task 1 `read_window`/`read_tail`; Task 2 `aggregate_models`/`cost_breakdown`; existing `parse_since`, `parse_prices`, `aggregate`; `services.requests.catalog_snapshot()` → `snapshot.settings`, `snapshot.cached_prefixed_model_infos()`; `require_loopback_admin`; `log_path`.
- Produces: `GET /admin/api/routing?since=24h&after=<int>&session=<str>` JSON exactly as in the spec's response block, plus `"skipped_lines"` and `"truncated"`.

- [ ] **Step 1: Write the failing test**

Create `tests/api/test_admin_routing.py`:

```python
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.applications import FastAPI
from fastapi.testclient import TestClient

from free_claude_code.config.settings import Settings
from tests.api.support import create_test_app

NOW = datetime.now(UTC).isoformat()


def _local_client(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


def _seed(path: Path) -> None:
    rows = [
        {"ts": NOW, "session": "s1", "turn": "t1", "proposed": "light",
         "locked": "light", "served": "light",
         "model": "open_router/cheap", "confidence": 1.0, "reasons": ["light_keyword"],
         "secondary": False, "escalations": [], "input_tokens": 1000,
         "latency_ms": 50, "classifier_ms": 0},
        {"ts": NOW, "session": "s1", "turn": "t2", "proposed": "heavy",
         "locked": "heavy", "served": "heavy",
         "model": "open_router/dear", "confidence": 1.0, "reasons": ["heavy_keyword"],
         "secondary": False, "escalations": [], "input_tokens": 2000,
         "latency_ms": 900, "classifier_ms": 0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _app_with_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    log = tmp_path / "decisions.jsonl"
    _seed(log)
    monkeypatch.setattr(
        "free_claude_code.api.admin_routing_routes.log_path", lambda: log
    )
    return create_test_app(
        Settings(model="open_router/cheap", auto_routing_enabled=True)
    )


def test_missing_log_returns_empty_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "free_claude_code.api.admin_routing_routes.log_path",
        lambda: tmp_path / "absent.jsonl",
    )
    client = _local_client(create_test_app(Settings(model="open_router/cheap")))
    body = client.get("/admin/api/routing").json()
    assert body["window"]["records"] == 0
    assert body["models"] == []


def test_seeded_log_reports_tier_mix_and_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _local_client(_app_with_log(monkeypatch, tmp_path))
    body = client.get("/admin/api/routing?since=24h").json()
    assert body["window"]["records"] == 2
    assert body["tier_mix"] == {"light": 1, "standard": 0, "heavy": 1}
    assert {m["model"] for m in body["models"]} == {
        "open_router/cheap",
        "open_router/dear",
    }
    assert len(body["tail"]) == 2


def test_tail_after_offset_returns_only_new_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _app_with_log(monkeypatch, tmp_path)
    client = _local_client(app)
    first = client.get("/admin/api/routing?since=24h").json()
    log = tmp_path / "decisions.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "ts": NOW, "session": "s2", "turn": "t3", "proposed": "standard",
            "locked": "standard", "served": "standard", "model": "open_router/mid",
            "confidence": 1.0, "reasons": ["tools"], "secondary": False,
            "escalations": [], "input_tokens": 500, "latency_ms": 100,
            "classifier_ms": 0,
        }) + "\n")
    tail = client.get(
        f"/admin/api/routing?since=24h&after={first['window']['after']}"
    ).json()
    assert len(tail["tail"]) == 1
    assert tail["tail"][0]["model"] == "open_router/mid"


def test_non_loopback_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    app = _app_with_log(monkeypatch, tmp_path)
    client = TestClient(app, base_url="http://example.test", client=("10.1.2.3", 50000))
    assert client.get("/admin/api/routing").status_code == 403
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/api/test_admin_routing.py -v`
Expected: FAIL — 404 on `/admin/api/routing`

- [ ] **Step 3: Implement the route**

Create `src/free_claude_code/api/admin_routing_routes.py`:

```python
"""Read-only auto-routing dashboard endpoints."""

from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, Request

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
async def routing_summary(
    request: Request,
    since: str = "24h",
    after: int | None = None,
    session: str | None = None,
    services: ApiServices = Depends(get_services),
):
    """Auto-routing decisions for the Admin dashboard."""
    require_loopback_admin(request)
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
```

In `src/free_claude_code/api/app.py`, add next to the existing admin import and include:

```python
from .admin_routing_routes import router as admin_routing_router
...
    app.include_router(admin_router)
    app.include_router(admin_routing_router)
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/api/test_admin_routing.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Lint + type + commit**

```bash
uv run ruff check src tests && uv run pyrefly check src/free_claude_code/api/admin_routing_routes.py
git add src/free_claude_code/api/admin_routing_routes.py src/free_claude_code/api/app.py tests/api/test_admin_routing.py
git commit -m "feat(admin): serve auto-routing decisions over HTTP"
```

---

### Task 4: The Routing tab in the Admin UI

**Files:**
- Create: `src/free_claude_code/api/admin_static/routing.js`
- Modify: `src/free_claude_code/api/admin_static/index.html` (nav section + script tag)
- Modify: `src/free_claude_code/api/admin_static/admin.js` (`VIEW_GROUPS`, `setActiveView`)
- Modify: `src/free_claude_code/api/admin_routes.py` (`/admin/routing` page route, `_ADMIN_ASSET_FILENAMES`)
- Test: manual (no browser harness in this repo), plus one API test that the asset is served

**Interfaces:**
- Consumes: `GET /admin/api/routing` from Task 3.
- Produces: `window.RoutingDashboard.activate()` / `.deactivate()`.

- [ ] **Step 1: Write the failing test**

Add to `tests/api/test_admin_routing.py`:

```python
def test_routing_asset_and_page_are_served() -> None:
    from free_claude_code.core.version import package_version

    client = _local_client(create_test_app(Settings(model="open_router/cheap")))
    assert client.get("/admin/routing").status_code == 200
    asset = client.get(f"/admin/assets/{package_version()}/routing.js")
    assert asset.status_code == 200
    assert "RoutingDashboard" in asset.text
```

Run: `uv run pytest tests/api/test_admin_routing.py::test_routing_asset_and_page_are_served -v`
Expected: FAIL — 404 (route and asset absent)

- [ ] **Step 2: Create `routing.js`**

```javascript
(() => {
  "use strict";
  const base = "/admin/api/routing";
  const POLL_MS = 3000;
  let root = null;
  let active = false;
  let timer = null;
  let offset = null;
  let since = "24h";
  let requests = [];

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function card(label, value, note) {
    const node = el("article", undefined, "provider-strip");
    node.append(el("p", label, "section-heading"), el("h3", value));
    if (note) node.append(el("p", note));
    return node;
  }

  function usd(value) {
    return `$${Number(value || 0).toFixed(4)}`;
  }

  function renderSummary(summary) {
    const wrap = el("div", undefined, "provider-grid");
    wrap.append(
      card("Requests", String(summary.window.records), `${summary.window.since} window`),
      card(
        "Tiers",
        `L ${summary.tier_mix.light} · S ${summary.tier_mix.standard} · H ${summary.tier_mix.heavy}`
      ),
      card("Escalations", `${(summary.escalation_rate * 100).toFixed(1)}%`),
      card("Avg latency", `${Math.round(summary.avg_latency_ms)} ms`),
      card(
        "Est. cost",
        usd(summary.cost.estimated_usd),
        `${summary.cost.priced_by_model} by model, ${summary.cost.priced_by_tier} by tier`
      ),
      card("Saved vs HEAVY", usd(summary.cost.saved_usd))
    );
    return wrap;
  }

  function renderModels(summary) {
    const table = el("table", undefined, "routing-table");
    const head = table.createTHead().insertRow();
    ["Model", "Requests", "Tiers", "Tokens", "$/1M input", "Price"].forEach((h) =>
      head.appendChild(el("th", h))
    );
    const body = table.createTBody();
    for (const row of summary.models) {
      const tr = body.insertRow();
      tr.appendChild(el("td", row.model));
      tr.appendChild(el("td", String(row.requests)));
      tr.appendChild(el("td", Object.keys(row.tiers).sort().join(", ")));
      tr.appendChild(el("td", String(row.input_tokens)));
      tr.appendChild(el("td", row.usd_per_1m_input == null ? "n/a" : `$${row.usd_per_1m_input}`));
      tr.appendChild(el("td", row.price_source));
    }
    return table;
  }

  function renderTail(summary) {
    const list = el("ol", undefined, "routing-tail");
    for (const row of summary.tail) {
      list.appendChild(
        el(
          "li",
          `${row.ts} · ${row.served} · ${row.model} · ${(row.reasons || []).join(", ")}`
        )
      );
    }
    return list;
  }

  function render(summary) {
    if (!root) return;
    root.replaceChildren();
    if (summary.window.truncated) {
      root.append(el("p", "Showing a capped slice; widen the window or rotate the log.", "message-area error"));
    }
    if (summary.window.records === 0) {
      root.append(
        el(
          "p",
          "No auto-routing traffic in this window. Records appear only when a client selects the `auto` model.",
          "message-area"
        )
      );
      return;
    }
    root.append(renderSummary(summary), renderModels(summary), renderTail(summary));
  }

  async function poll() {
    if (!active) return;
    const query = new URLSearchParams({ since });
    if (offset != null) query.set("after", String(offset));
    try {
      const response = await fetch(`${base}?${query}`);
      if (!response.ok) throw new Error(String(response.status));
      const summary = await response.json();
      offset = summary.window.after;
      render(summary);
    } catch (error) {
      if (root) root.replaceChildren(el("p", `Routing data unavailable: ${error}`, "message-area error"));
    }
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      await poll();
      schedule();
    }, POLL_MS);
  }

  function activate() {
    if (!root) root = document.getElementById("routingRoot");
    active = true;
    offset = null;
    void poll();
    schedule();
  }

  function deactivate() {
    active = false;
    clearTimeout(timer);
  }

  document.addEventListener("visibilitychange", () => {
    if (!active) return;
    if (document.visibilityState === "visible") {
      void poll();
      schedule();
    } else {
      clearTimeout(timer);
    }
  });

  window.RoutingDashboard = { activate, deactivate };
})();
```

- [ ] **Step 3: Wire the tab into `index.html`**

Add a view section before `<div id="codeRoot" ...>`:

```html
          <section id="view-routing" class="admin-view" data-view="routing" hidden>
            <div id="routingRoot" aria-live="polite"></div>
          </section>
```

Add the script tag after `code_sessions.js` and before `admin.js`:

```html
    <script src="/admin/assets/__FCC_VERSION__/routing.js"></script>
```

- [ ] **Step 4: Register the view and lifecycle in `admin.js`**

In `VIEW_GROUPS`, append:

```javascript
  {
    id: "routing",
    label: "Routing",
    title: "Routing",
    sections: [],
    containerId: "view-routing",
  },
```

In `setActiveView`, next to the existing CodeSessions calls at the end, add:

```javascript
  if (activeView.id === "routing") window.RoutingDashboard.activate();
  else window.RoutingDashboard.deactivate();
```

- [ ] **Step 5: Serve the page route and asset**

In `src/free_claude_code/api/admin_routes.py`:

```python
        "routing.js",
```

inside `_ADMIN_ASSET_FILENAMES`, and add a decorator to `admin_page`:

```python
@router.get("/admin/routing", include_in_schema=False)
```

- [ ] **Step 6: Run tests and verify by hand**

```bash
uv run pytest tests/api/test_admin_routing.py -v
```
Expected: PASS (5 passed)

Manual: `HOME=/tmp/fcc-dash fcc-server` with a seeded `~/.fcc/routing/decisions.jsonl`, open `http://127.0.0.1:8082/admin/routing`, confirm cards, table, and that a new decision line appears within one poll.

- [ ] **Step 7: Commit**

```bash
git add src/free_claude_code/api/admin_static/routing.js \
        src/free_claude_code/api/admin_static/index.html \
        src/free_claude_code/api/admin_static/admin.js \
        src/free_claude_code/api/admin_routes.py tests/api/test_admin_routing.py
git commit -m "feat(admin): add the Routing dashboard tab"
```

---

### Task 5: Share the aggregator with the CLI and document

**Files:**
- Modify: `src/free_claude_code/autorouter/report.py` (`--by-model` flag in `main`)
- Modify: `README.md` (Auto Routing section)
- Test: extend `tests/autorouter/test_report_models.py` or `test_decision_log.py`

**Interfaces:**
- Consumes: Task 2 `aggregate_models`, `cost_breakdown`.
- Produces: `fcc-routing stats --by-model` printing one line per model.

- [ ] **Step 1: Write the failing test**

Add to `tests/autorouter/test_report_models.py`:

```python
def test_render_by_model_lines() -> None:
    from free_claude_code.autorouter.report import render_by_model

    rows = [_row("open_router/cheap", "light", 1_000_000)]
    models = aggregate_models(rows, PRICES, {"open_router/cheap": 0.1})
    text = render_by_model(models)
    assert "open_router/cheap" in text
    assert "$0.1000" in text
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/autorouter/test_report_models.py::test_render_by_model_lines -v`
Expected: FAIL — no `render_by_model`

- [ ] **Step 3: Implement**

In `report.py`, add:

```python
class _Args:
    command: str = ""
    since: str = "7d"
    path: Path | None = None
    by_model: bool = False


def render_by_model(models: Sequence[ModelSummary]) -> str:
    lines = ["model                          reqs  $/1M"]
    for item in models:
        price = "n/a" if item.usd_per_1m_input is None else f"${item.usd_per_1m_input:.4f}"
        lines.append(f"{item.model:<30} {item.requests:>4}  {price}")
    return "\n".join(lines)
```

Add the flag to the subparser (the parser uses `args = parser.parse_args(argv, namespace=_Args())`):

```python
    stats.add_argument("--by-model", action="store_true", help="Per-model totals.")
```

and branch before printing the tier summary:

```python
    if args.by_model:
        models = aggregate_models(rows, prices, {})
        print(render_by_model(models))
        return 0
```

No extra helper needed: the CLI has no model catalog, so `model_prices` is
empty and every row uses the tier price.

- [ ] **Step 4: Run tests**

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/autorouter -v
```
Expected: PASS

- [ ] **Step 5: Document**

In `README.md` under **Auto Routing**, after the `fcc-routing stats` block, add:

```markdown
Add `--by-model` to list per-model request counts and estimated $/1M input prices
(the CLI knows tier prices only; the Admin Routing tab uses live model prices).
The same data is in the Admin UI at `/admin/routing`.
```

- [ ] **Step 6: Full verification and commit**

```bash
uv run pytest tests/autorouter tests/api/test_admin_routing.py -n0
uv run ruff check src tests && uv run pyrefly check src/free_claude_code/autorouter/report.py
git add -A && git commit -m "feat(cli): add --by-model and document the Routing dashboard"
```

---

## Self-Review

**Spec coverage:**

- Endpoint + query params → Task 3.
- Backward tail read, cap, `truncated`, `skipped_lines` → Task 1, surfaced in Task 3.
- Per-model table, tier mix, cost with price sources, saved vs HEAVY → Task 2, returned in Task 3.
- Live tail via polling, visibility-gated, no SSE → Task 4 (`routing.js`).
- Window picker `24h`/`7d` → Task 4 (`since` variable; add buttons in Step 2 if desired — the fetch already accepts it).
- Historical `served` → enforced by using log rows, never settings tiers (Tasks 2/3).
- Empty-log message, malformed lines, truncated banner → Tasks 1, 3, 4.
- Loopback-only → Task 3 test.
- CLI reuse (`--by-model`) → Task 5.

**Gap found and closed:** the spec mentions a window picker control; Task 4 ships the `since` variable and fetch wiring but only a default. Acceptable for v1 per YAGNI; note it in the PR.

**Type consistency:** `LogWindow`, `ModelSummary`, `CostBreakdown` names and fields match between tasks; `read_window`/`read_tail` used with the same signatures in Task 3; `aggregate_models(rows, tier_prices, model_prices)` called identically in Tasks 3 and 5.
