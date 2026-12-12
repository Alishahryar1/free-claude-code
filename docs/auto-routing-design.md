# Design: complexity-aware `auto` routing

Spike for the auto routing epic. Records how requests flow today and where the router hooks in. No behavior change in this document.

Companion docs: [design/auto-routing-spike.md](./design/auto-routing-spike.md) holds the captured request evidence and open-question decisions.

## 1. Where the requested model is resolved

- `ModelRouter.resolve(claude_model_name)` in [routing.py](../src/free_claude_code/application/routing.py) (~line 131) maps a Claude model name to a `provider/model` ref.
- Tier mapping comes from `MODEL`, `MODEL_OPUS`, `MODEL_SONNET`, `MODEL_HAIKU`, and `MODEL_FABLE` settings. Claude Code's tier name picks which one.
- `_resolve_model_ref` (~line 270) falls back to `settings.model` for unknown names. This is why `auto` must be replaced before `resolve` runs.
- Fallback models are applied in the application layer: [runner.py](../src/free_claude_code/application/model_fallback/runner.py) and [decision.py](../src/free_claude_code/application/model_fallback/decision.py). They try the next model within one request.

## 2. Format translation

- Requests arrive in Anthropic Messages format at `POST /v1/messages` in [routes.py](../src/free_claude_code/api/routes.py).
- Provider adapters translate to and from each provider's format. Streaming events, `tool_use` and `tool_result` blocks, and `thinking` blocks pass through these adapters.
- The auto router sits before this layer and only changes the model field. It does not touch message content, so translation and passthrough are unchanged.

## 3. What Claude Code sends

- Each request carries `metadata.user_id`, a JSON string that includes `session_id`. This is the session key.
- **Decision:** the session key comes only from `metadata.user_id`. There is no fallback hash of the system prompt, because Claude Code sends the same system prompt in every session. If `user_id` is missing, no tier is locked and each request is decided on its own.
- A new user turn has a latest `user` message with human text. A tool continuation has only `tool_result` blocks in its latest `user` message. Harness messages wrapped in `<system-reminder>` are not human text.
- Title requests have no tools and no prior assistant message. They are routed to LIGHT and do not lock a tier.
- Captured examples and field details are in [design/auto-routing-spike.md](./design/auto-routing-spike.md#turn-detection-verified-by-capture).

## 4. Model picker and `/v1/models`

- `GET /v1/models` (and `/muse-code/models`) lists models. Path handling is in [request_lifetime.py](../src/free_claude_code/api/request_lifetime.py) and [request_ids.py](../src/free_claude_code/api/request_ids.py).
- `auto` is listed in the Claude view of the models listing (`list_models` in [model_catalog.py](../src/free_claude_code/api/model_catalog.py)) only when `AUTO_ROUTING_ENABLED=true`. When the flag is off, the listing is unchanged.
- Claude Code's `/model` picker shows what the proxy lists, so the same change makes `auto` selectable there.

## 5. Config

- Settings live in [settings.py](../src/free_claude_code/config/settings.py). Auto routing adds `AUTO_LIGHT_MODELS`, `AUTO_STANDARD_MODELS`, and `AUTO_HEAVY_MODELS` (lines ~442–448). Each is an ordered, comma-separated list of `provider/model` refs.
- Values are parsed and validated by `parse_tier_models` in [tiers.py](../src/free_claude_code/autorouter/tiers.py).
- When all three are unset, tiers are derived from discovered provider models in [discovery.py](../src/free_claude_code/autorouter/discovery.py). Ranking is layered: `AUTO_MODEL_SCORES` (manual `provider/model` → 1-10, same scale as $/1M tokens) wins over a provider-reported input price (cheapest → LIGHT), which wins over context window (smallest first). `AUTO_ROUTING_BY_PRICE=false` drops the price layer. None of these is a true capability score; setting any `AUTO_*_MODELS` variable disables derivation. `AUTO_ROUTING_ENABLED` starts discovery at server startup, so the first `auto` request may arrive before any models are cached.
- `AUTO_ROUTING_PRICES` remains separate: it feeds `fcc-routing stats` cost estimates, not tier selection.
- Env vars are the MVP. The Admin UI can read the same fields later. No model names are hardcoded.

## 5a. Privacy guard

- Code: [privacy.py](../src/free_claude_code/autorouter/privacy.py). Applied in `route_auto` after the tier's candidates are built and before `_choose`.
- Detector: regexes for PEM private keys, `UPPER_KEY=value` lines where the key contains KEY/SECRET/TOKEN/PASSWORD/PASSWD and the value is 8+ chars, and token prefixes (`sk-`, `sk-ant-`, `gh[pousr]_`, `github_pat_`, `AKIA`, `xox[bp]-`, `AIza`). Only `messages` and `system` are scanned.
- Settings: `AUTO_NO_TRAIN_MODELS` (allow-list), `AUTO_SENSITIVE_MODE` (only allow-listed models are eligible), `AUTO_SECRET_ACTION` (`block` default, or `warn`).
- Assumption: `data_policy` is an allow-list, not per-model `unknown`/`may_train` metadata. Anything not listed is ineligible when the guard fires.

## 5b. Optional LLM second opinion

- Code: [llm.py](../src/free_claude_code/autorouter/llm.py). Pure logic plus an injected `ask(system, prompt) -> str`; the provider call itself is built in `routes.py`, so the module stays provider-agnostic and mockable.
- Only consulted when `Decision.needs_second_opinion` is true (the no-clear-signal case). A confident heuristic verdict never pays for a classifier call.
- Raise-only: a verdict can move the tier up, never down. Under-routing is the expensive failure, so the heuristic floor stands.
- Bounded: normalized prompt truncated to `AUTO_LLM_CLASSIFIER_MAX_CHARS`, hard `AUTO_LLM_CLASSIFIER_TIMEOUT_MS` timeout, LRU cache (`AUTO_LLM_CLASSIFIER_CACHE_SIZE`) keyed by `sha256` of the normalized prompt.
- Failure policy: timeout, exception, unparsable JSON, or an unknown tier all return `None`, and the caller keeps the heuristic tier. The classifier never raises into the request path.
- Privacy: the same guard as the router runs before dispatch. Sensitive mode, or a detected secret, blocks the call unless the classifier model is in `AUTO_NO_TRAIN_MODELS`.
- Latency lands in the decision log as `classifier_ms`.
- Assumption: title requests stay LIGHT and never reach the classifier.

## 6. Hook point and files

Smallest hook: in `_create_messages_response` in [routes.py](../src/free_claude_code/api/routes.py), before the request is built. There we:

1. Check `is_auto_model(raw["model"])`.
2. Call `select_auto_model(raw, tier_models, TIER_LOCK)` in [auto.py](../src/free_claude_code/autorouter/auto.py). It returns a real `provider/model` ref.
3. Substitute that ref into both `raw` and `request_data`. Substituting only one leaves `auto` in place, and `resolve("auto")` then silently falls back to `settings.model`.

Files that change:
- [routes.py](../src/free_claude_code/api/routes.py): the hook and the failure check for escalation.
- `src/free_claude_code/autorouter/` (new subpackage): `classify.py`, `turn.py`, `tiers.py`, `auto.py`.
- [settings.py](../src/free_claude_code/config/settings.py): three tier settings.
- `tests/autorouter/` and `tests/contracts/test_import_boundaries.py` (allowed dependencies for the new package).

Edits to existing code stay limited to the hook, settings, and models listing.

## Proposed interface

```python
@dataclass(frozen=True, slots=True)
class RoutingDecision:
    tier: Tier  # LIGHT | STANDARD | HEAVY
    model_ref: str  # provider/model, already chosen from the tier list
    locked: bool  # True when the tier is locked for this turn
    reason: str  # short code such as "classifier", "locked", "title"


def decide(
    request: Mapping[str, object],  # raw Anthropic Messages body
    session: TierLock,  # per-session, per-turn lock state
    tiers: TierModels,
) -> RoutingDecision: ...
```

The current code uses `select_auto_model` and `TierLock.decide`. `decide` above is the target shape for consolidating them. It returns a decision object rather than just a string, so logs and the savings report can read the reason.

Escalation is a separate step: `TierLock.escalate(session, turn)` after a 429 or 5xx response. It moves the tier up one step and stops at STANDARD.

## Risks

- **Misclassification.** Under-routing is the main risk. Keyword heuristics can send hard work to LIGHT. Mitigation: escalation on failure, and an LLM classifier later.
- **Over-triggering HEAVY.** Words like "design" or "analisis" may send easy work to HEAVY. Mitigation: tune with logs.
- **Escalation is status-only.** A provider that answers with a weak reply without an error will not escalate. Mitigation: out of scope for v1.
- **Lock is in memory.** A restart clears locks. A turn may re-decide mid-way. Acceptable for v1. The lock has a 6-hour TTL and a cap of 1024 entries (LRU).
- **No `user_id`, no lock.** Requests without a session key are decided per request, so the tier can change within one turn. This is accepted, and a hash fallback is not used (see section 3).
- **Non-Messages endpoints** (`/v1/responses`, chat completions, Gemini, count_tokens) do not handle `auto`. Clients using them get the default model.
- **Prompt cache.** Switching models mid-session can break cache reuse. The tier lock limits switching to one turn.
- **Privacy.** Logs record tier names and model refs only, never prompt or response text. Free or unknown-policy models need a guard (separate child issue).

## Escalation on failure

- **Implemented:** N consecutive trailing `is_error` tool results (`AUTO_ESCALATE_ERROR_STREAK`, default 3). Escalates one tier, capped at STANDARD. Reason logged as `tool_error_streak`.
- **Provider failure (429/5xx):** escalates for the next request in the same turn. Reason logged as `provider_failure`.
- **Context-window overflow:** a 400 whose message starts with "prompt is too long" escalates the next request in the same turn. Reason logged as `context_window_exceeded`.
- **Not covered (documented gaps):**
  - Malformed tool-call JSON and empty responses do not escalate. The non-stream path turns malformed tool JSON into a 502, which is not checked yet.
  - Mid-stream provider errors do not escalate. Streaming needs more work.
  - Non-stream truncation is served as 200 because the `complete` flag from `aggregate_anthropic_sse_to_message` is discarded in `api/handlers/messages.py`. Fixing this changes behavior for all requests, so it is deferred.
  - "All tier models exhausted" is not wired to the router. Exhaustion usually shows up as 429/5xx, which is already covered.
- **Never moves down** within a turn. The next turn starts fresh.
- **Deferred:** "stay elevated for K turns" option.

## Cross-model compatibility

- **Already handled (not changed):** thinking and signature replay (`core/anthropic/conversion.py`, `core/history_replay.py`) and `cache_control` passthrough (`core/anthropic/models.py`).
- **Capability skip (new):** `autorouter/capability.py` filters each tier's candidates before dispatch.
  - Images in the request skip models whose `input_modalities` lack `IMAGE`.
  - Estimated input tokens (chars/4) skip models whose `context_window_tokens` is too small.
  - Models with no reported metadata count as capable.
  - Skips are logged as `AUTO skip ... reason=capability`. Skips do not trigger escalation.
  - If no candidate fits, the first candidate is used and the provider returns its own error.
- **Not done:** history sanitizing. Existing replay logic covers the known cases.

## Open questions (default assumed)

1. Should `auto` appear in `/v1/models` by default? Decided: no, only when `AUTO_ROUTING_ENABLED=true`.
6. Session key without a hash fallback. Decided: `metadata.user_id` only (see section 3).
2. Escalation on failure: retry the failed request at a higher tier, or only raise the tier for later requests? Default: later requests only. Retry adds cost per failure.
3. Is the escalation ceiling STANDARD or HEAVY? Default: STANDARD. HEAVY is chosen only by the classifier.
4. Which endpoints must support `auto`? Default: `/v1/messages` only for v1.
5. Should keyword lists be configurable? Default: hardcoded in `classify.py` for MVP, moved to config later.

## Observability

- One JSONL record per decision in `~/.fcc/routing/decisions.jsonl`: `ts`, `session` hash, `turn`, `tier`, `confidence`, `reasons`, `served` tier, `secondary` (non-primary model in tier), `escalations`, `input_tokens`, `latency_ms`.
- No prompt or response text. Redacted-sample mode is deferred and off.
- `fcc-routing stats --since 7d` reports tier distribution, escalation rate, secondary rate, estimated cost, and always-HEAVY baseline.
- Cost uses input tokens only, because output tokens are not logged on streams.
- Fallback rate is not available in v1. The secondary rate is used instead.
- Latency is time to response start.

## Next

- Observability: JSON Lines decision log (no prompt text) and a savings report.
- Session compatibility and privacy guard.
- Optional small-LLM classifier for ambiguous prompts.
