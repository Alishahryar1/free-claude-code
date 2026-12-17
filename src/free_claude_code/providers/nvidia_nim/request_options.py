"""NVIDIA NIM request adaptation."""

from copy import deepcopy
from typing import Any

from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.core.anthropic import ReasoningReplayMode, set_if_not_none
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.openai_chat import (
    NamedEffortReasoning,
    OpenAIChatRequestPolicy,
    build_openai_chat_request_body,
)

from .tool_schema import sanitize_nim_tool_schemas

NIM_REASONING = NamedEffortReasoning(
    tuple((effort, effort.value) for effort in ReasoningEffort),
    disabled_value="none",
    enabled_value="high",
)

NIM_REQUEST_POLICY = OpenAIChatRequestPolicy(
    provider_name="NIM",
    reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
)


def build_nim_request_body(
    request_data: MessagesRequest, *, reasoning: ReasoningPolicy
) -> JsonObject:
    """Build an OpenAI-format request with NIM protocol adaptation."""
    return build_openai_chat_request_body(
        request_data,
        reasoning=reasoning,
        policy=NIM_REQUEST_POLICY,
        postprocessors=(_apply_nim_messages_request_options,),
    )


def _apply_nim_messages_request_options(
    body: dict[str, Any],
    request_data: MessagesRequest,
    reasoning: ReasoningPolicy,
) -> None:
    """Copy Messages-only fields, then apply the common NIM finalizer."""
    extra_body = deepcopy(request_data.extra_body or {})
    _set_extra(extra_body, "top_k", request_data.top_k, ignore_value=-1)
    if extra_body:
        body["extra_body"] = extra_body
    apply_nim_request_options(body, reasoning)


def apply_nim_request_options(
    body: dict[str, Any],
    reasoning: ReasoningPolicy,
) -> None:
    """Apply source-independent NIM policy to one Chat body."""
    sanitize_nim_tool_schemas(body)

    max_tokens: int | None = body.get("max_tokens")
    default_max_tokens = NIM_REQUEST_POLICY.default_max_tokens
    if max_tokens is None:
        max_tokens = default_max_tokens
    elif default_max_tokens is not None:
        max_tokens = min(max_tokens, default_max_tokens)
    set_if_not_none(body, "max_tokens", max_tokens)

    request_extra = body.get("extra_body")
    extra_body: dict[str, Any] = (
        deepcopy(request_extra) if isinstance(request_extra, dict) else {}
    )
    for key in (
        "reasoning",
        "reasoning_budget",
        "reasoning_effort",
        "reasoning_tokens",
        "thinking",
        "thinking_budget_tokens",
    ):
        extra_body.pop(key, None)
    request_template_kwargs = extra_body.get("chat_template_kwargs")
    if isinstance(request_template_kwargs, dict):
        for key in ("thinking", "enable_thinking", "reasoning_budget"):
            request_template_kwargs.pop(key, None)
        if not request_template_kwargs:
            extra_body.pop("chat_template_kwargs", None)

    NIM_REASONING.encode(body, reasoning)
    _clamp_built_in_effort_vocabulary(body)

    if extra_body:
        body["extra_body"] = extra_body
    else:
        body.pop("extra_body", None)


def _set_extra(
    extra_body: JsonObject, key: str, value: JsonValue, ignore_value: JsonValue = None
) -> None:
    if key in extra_body:
        return
    if value is None:
        return
    if ignore_value is not None and value == ignore_value:
        return
    extra_body[key] = value


# ── Per-model reasoning-effort vocabularies ───────────────────────────────
# NIM deployments reject some FCC effort values per model, and the rejection
# is not a clean 4xx: NIM answers HTTP 200 and emits
# {"error":{"message":"Invalid request"}} as the first SSE event, which the
# OpenAI SDK surfaces as openai.APIError mid-stream. Verified 2026-12-17
# against integrate.api.nvidia.com:
#   qwen/qwen4-35b-a3b      accepts low/high/xhigh/none, rejects max/medium/minimal
#   moonshotai/kimi-k3.1-pro accepts max/high, rejects xhigh
# Models absent from this map are untouched; the correction loop in
# NvidiaNimChatBehavior.retry_request_body learns further rejections at runtime.
_NIM_UNSUPPORTED_EFFORTS: dict[str, frozenset[str]] = {
    "qwen/qwen4-35b-a3b": frozenset({"minimal", "medium", "max"}),
    "moonshotai/kimi-k3.1-pro": frozenset({"xhigh"}),
}

# FCC's enum order, weakest to strongest, for the overshoot walk below.
_EFFORT_ORDER = tuple(effort.value for effort in ReasoningEffort)


def clamp_nim_effort(
    model: str, effort: str, *, rejected: frozenset[str] = frozenset()
) -> str | None:
    """Return the effort value to send for ``model``, or None to drop it.

    - Model absent from the static map and effort not learned-rejected:
      unchanged (we have no knowledge, pass the client's intent through).
    - Effort accepted (not unsupported/rejected for this model): unchanged.
    - Rejected effort: replace it with the closest ACCEPTED effort *above*
      the request — overshooting is preferred to undershooting so the model
      still reasons harder than asked rather than weaker. When nothing is
      accepted above (e.g. ``max`` itself), use the strongest accepted
      effort. None only when the model accepts nothing at all.
    - Unknown model whose deployment learned-rejected this exact effort:
      None — drop the parameter and let NIM apply its own default, which is
      valid by construction. Converges in at most one failed attempt per
      new (model, effort) pair.
    """
    unsupported = _NIM_UNSUPPORTED_EFFORTS.get(model)
    if unsupported is None:
        return None if effort in rejected else effort
    bad = unsupported | rejected
    if effort not in bad:
        return effort
    if effort not in _EFFORT_ORDER:
        return None
    position = _EFFORT_ORDER.index(effort)
    for candidate in _EFFORT_ORDER[position + 1 :]:
        if candidate not in bad:
            return candidate
    for candidate in reversed(_EFFORT_ORDER):
        if candidate not in bad:
            return candidate
    return None


def _clamp_built_in_effort_vocabulary(body: dict[str, Any]) -> None:
    """Clamp reasoning_effort to the model's statically known vocabulary."""
    model = body.get("model")
    effort = body.get("reasoning_effort")
    if not isinstance(model, str) or not isinstance(effort, str):
        return
    clamped = clamp_nim_effort(model, effort)
    if clamped is None:
        body.pop("reasoning_effort", None)
    else:
        body["reasoning_effort"] = clamped
