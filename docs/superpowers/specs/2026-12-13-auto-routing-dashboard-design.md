# Design: Auto-routing dashboard

Add a **Routing** tab to the existing Admin UI that answers four questions about
the `auto` router from the decision log:

1. Which models actually served requests, and for which tier.
2. What the routing cost, and what it saved against always-HEAVY.
3. Whether routing is healthy: tier mix, escalation rate, latency.
4. What the most recent decisions were, live.

Status: proposed. No code yet.

## Scope

In scope:

- One new read-only HTTP endpoint under `/admin/api/routing`.
- One new Admin UI tab reading that endpoint.
- Per-model aggregation that does not exist in `fcc-routing stats`.

Out of scope:

- Any write path. The dashboard never edits configuration or the log.
- Persistent browser state beyond the selected `since` window.
- A new frontend framework, a database, websockets, or server-sent events.
- Playwright test coverage for the Admin UI; the repo has none.

## Data source

`~/.fcc/routing/decisions.jsonl`, written by `record_auto_decision`
(`src/free_claude_code/autorouter/decision_log.py`). One JSON object per line:

```
ts, session, turn, proposed, locked, served, model, confidence,
reasons, secondary, escalations, input_tokens, latency_ms, classifier_ms
```

Facts the dashboard must respect:

- **The log is append-only and never rotated.** It grows without bound.
- **Records exist only for `auto` requests.** A fixed-model request writes
  nothing, so the dashboard shows auto-routing traffic only and must say so.
- **`served` is historical.** It records the tier used at request time. The
  current `AUTO_*_MODELS` may differ; the dashboard never re-derives tiers from
  current configuration.
- **No prompt or response text is logged.** The dashboard cannot and must not
  show it.
- **`session` is a hash of `metadata.user_id`.** It groups one turn/session, not
  a user identity.

## Backend

New module `src/free_claude_code/api/admin_routing_routes.py`, included by
`create_app` alongside `admin_router`. Every route calls
`require_loopback_admin`, matching the existing admin surface.

### `GET /admin/api/routing`

Query: `since` (default `24h`, accepts `30m`/`24h`/`7d`), `after` (optional
integer byte offset for tailing), `session` (optional filter).

Response:

```json
{
  "window": {"since": "24h", "records": 312, "after": 184320},
  "tier_mix": {"light": 210, "standard": 80, "heavy": 22},
  "escalation_rate": 0.02,
  "secondary_rate": 0.01,
  "avg_latency_ms": 1840,
  "input_tokens": 128400,
  "cost": {"estimated_usd": 0.0412, "baseline_heavy_usd": 0.3852,
           "saved_usd": 0.3440,
           "priced_by_model": 180, "priced_by_tier": 120,
           "unpriced": 12, "skipped_from_cost": 12},
  "models": [
    {"model": "open_router/openai/gpt-6.1-terra-pro", "requests": 22,
     "tiers": {"heavy": 22}, "input_tokens": 31200, "avg_latency_ms": 4820,
     "usd_per_1m_input": 30.0, "price_source": "model"}
  ],
  "tail": [ { ...one decision record... } ]
}
```

- `after` returns only records past that byte offset in `tail`, and echoes the
  new offset so the caller can poll.
- Without `after`, `tail` holds the last 50 records in the window.
- `models` is sorted by request count, descending.

### Reading the tail, not the whole file

`report.py` currently does `read_text()` on the entire log. That is fine for a
CLI run once; a dashboard polling every few seconds cannot do it. The endpoint
reads backward from end-of-file in fixed chunks until it has covered the window
or a size cap, then parses only complete lines. Same behavior, bounded work.

`ponytail:` fixed 256 KiB chunk, 8 MiB hard cap per request. A 7d window on a
very busy machine may truncate to the cap; the response says
`"truncated": true` so the UI can warn. Raise the cap when it misfires.

### Cost

Two price sources, in order:

1. **Model price** from the discovered catalog (`ProviderModelInfo.input_price_per_token`
   × 1e6 = USD per 1M input tokens), when the provider reports it.
2. **Tier price** from `AUTO_ROUTING_PRICES`, when the model price is unknown.

Each `models` row carries its own `price_source` (`model`, `tier`, or `none`),
so the UI can mark which numbers are a tier estimate rather than a model price.
A model with neither price reports `usd_per_1m_input: null` and is excluded from
the cost sum. The top-level `cost` reports how many requests were priced by
model, by tier, and left unpriced, so a mixed estimate is visible rather than
hidden behind one number.

`baseline_heavy_usd` uses the HEAVY tier price applied to every input token —
the existing `fcc-routing stats` baseline, kept for comparability.

### Loading the model catalog in the endpoint

`input_price_per_token` lives in the provider model cache. The endpoint reads it
through `services.requests.catalog_snapshot()`, the same source the auto router
uses, and builds a `model_ref -> price` map before aggregating. No new cache.

## Frontend

Add a `<section data-page="routing">` to `admin_static/index.html` and a sidebar
link, matching existing tabs. New `admin_static/routing.js`, loaded with the
versioned asset path. Styling reuses `admin.css`.

Layout:

- **KPI row**: total requests, tier mix (LIGHT/STANDARD/HEAVY counts), escalation
  rate, estimated cost, saved vs always-HEAVY.
- **Model table**: model, requests, tiers served, input tokens, avg latency,
  $/1M input, price source. Sortable by clicking a header; client-side only.
- **Recent decisions**: newest 20, columns time, served tier, model, reasons.
  `reasons` is the point of the tab: it explains each routing choice.

Live tail without SSE:

- Poll `GET /admin/api/routing?since=<window>&after=<offset>` every 3 s **only
  while the tab is visible** (`document.visibilityState === "visible"`), and
  stop when it is not. This is the reason there is no `EventSource`: the file is
  append-only, so a byte cursor is enough, and polling removes a server-side
  watcher plus per-client state.
- A poll that returns no new records does no DOM work.

Window picker: `24h` / `7d` segmented control; changing it resets the cursor and
refetches.

## Error handling

- Log missing: return an empty summary with `"records": 0`, not a 404. The UI
  shows a short "no auto-routing traffic yet" note explaining that records exist
  only when the client selects `auto`.
- Malformed line: skip it, count it in `"skipped_lines"`, never fail the request.
  `record_auto_decision` already guards against partial writes, but a
  hand-edited file or a crash mid-line should not take the dashboard down.
- Truncated window: `"truncated": true`; UI shows a banner.
- All routes loopback-only; a non-loopback call gets the standard admin 403.

## Testing

Unit (new `tests/autorouter/test_report_models.py` or extend `test_report.py`):

- Per-model aggregation: counts, tier breakdown, token and latency sums.
- Price resolution order: model price wins over tier price; unknown model price
  falls back to tier; null price excluded from cost and counted.
- Tail-by-offset: appending a line makes `after` return exactly the new line and
  the correct new offset.
- Backward chunk read returns the same window as a full read for a small file,
  and flags `truncated` at the cap.

API (new `tests/api/test_admin_routing.py`):

- Empty log gives a 200 with zero records.
- A seeded log yields the expected tier mix and model table.
- `after=` tailing returns only new lines.
- Non-loopback request is rejected.

No browser test. The JS is verified by hand against a seeded log during review.

## Files

- New: `api/admin_routing_routes.py`, `api/admin_static/routing.js`,
  `tests/api/test_admin_routing.py`, aggregator tests.
- Edit: `api/app.py` (include router), `api/admin_static/index.html` (tab +
  `_ADMIN_ASSET_FILENAMES`), `autorouter/report.py` (shared per-model
  aggregation, reused by both CLI and dashboard).

## Open questions

1. Should `fcc-routing stats` grow a `--by-model` flag reusing the same
   aggregator? Assumed yes; it is nearly free once the aggregator exists.
2. Retention: do we add log rotation now? Assumed no for v1; the backward read
   keeps the dashboard bounded, and rotation is a separate concern.
