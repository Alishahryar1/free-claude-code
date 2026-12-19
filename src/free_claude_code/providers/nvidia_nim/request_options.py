"""NVIDIA NIM request adaptation."""

from copy import deepcopy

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
    body: JsonObject,
    request_data: MessagesRequest,
    reasoning: ReasoningPolicy,
) -> None:
    """Copy Messages-only fields, then apply the common NIM finalizer."""
    extra_body = deepcopy(
        request_data.extra_body if request_data.extra_body is not None else {}
    )
    _set_extra(extra_body, "top_k", request_data.top_k, ignore_value=-1)
    if len(extra_body) > 0:
        body["extra_body"] = extra_body
    apply_nim_request_options(body, reasoning)


def apply_nim_request_options(
    body: JsonObject,
    reasoning: ReasoningPolicy,
) -> None:
    """Apply source-independent NIM policy to one Chat body."""
    sanitize_nim_tool_schemas(body)

    max_tokens = body.get("max_tokens")
    default_max_tokens = NIM_REQUEST_POLICY.default_max_tokens
    if max_tokens is None:
        set_if_not_none(body, "max_tokens", default_max_tokens)
    elif isinstance(max_tokens, int) and default_max_tokens is not None:
        body["max_tokens"] = min(max_tokens, default_max_tokens)

    request_extra = body.get("extra_body")
    extra_body: JsonObject = (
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
        _ = extra_body.pop(key, None)
    request_template_kwargs = extra_body.get("chat_template_kwargs")
    if isinstance(request_template_kwargs, dict):
        for key in ("thinking", "enable_thinking", "reasoning_budget"):
            _ = request_template_kwargs.pop(key, None)
        if len(request_template_kwargs) == 0:
            del extra_body["chat_template_kwargs"]

    NIM_REASONING.encode(body, reasoning)

    if len(extra_body) > 0:
        body["extra_body"] = extra_body
    else:
        _ = body.pop("extra_body", None)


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
