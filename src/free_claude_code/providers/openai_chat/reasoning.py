"""Provider-owned reasoning translations for OpenAI-compatible APIs."""

from dataclasses import dataclass
from typing import Protocol

from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import (
    ReasoningControl,
    ReasoningEffort,
    ReasoningPolicy,
)

EffortValues = tuple[tuple[ReasoningEffort, str], ...]


class ReasoningEncoder(Protocol):
    """Translate provider-neutral reasoning intent into one wire shape."""

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None: ...

    @property
    def off_field(self) -> tuple[str, ...] | None: ...


@dataclass(frozen=True, slots=True)
class NoReasoning:
    """Leave reasoning computation entirely to the upstream provider."""

    @property
    def off_field(self) -> None:
        return None

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        return


@dataclass(frozen=True, slots=True)
class NamedEffortReasoning:
    """Encode a provider's documented named-effort vocabulary."""

    efforts: EffortValues
    disabled_value: str | bool | None = None
    enabled_value: str | bool | None = None
    field: str = "reasoning_effort"
    budget_field: str | None = None
    use_extra_body: bool = False
    preserve_client_disabled: bool = False

    @property
    def off_field(self) -> tuple[str, ...] | None:
        if self.disabled_value is None:
            return None
        return ("extra_body", self.field) if self.use_extra_body else (self.field,)

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        if policy.control is ReasoningControl.OFF:
            if self.disabled_value is not None:
                target = _extra_body(body) if self.use_extra_body else body
                target[self.field] = self.disabled_value
            else:
                target = body.get("extra_body") if self.use_extra_body else body
                if (
                    isinstance(target, dict)
                    and self.field in target
                    and not (
                        self.preserve_client_disabled
                        and _is_disabled_value(target[self.field])
                    )
                ):
                    _ = target.pop(self.field, None)
                    if self.use_extra_body and len(target) == 0:
                        _ = body.pop("extra_body", None)
            return

        target = _extra_body(body) if self.use_extra_body else body

        if policy.budget_tokens is not None and self.budget_field is not None:
            target[self.budget_field] = policy.budget_tokens
            return

        effort = (
            dict(self.efforts).get(policy.effort) if policy.effort is not None else None
        )
        if effort is not None:
            target[self.field] = effort
            return

        if policy.control is ReasoningControl.ON and self.enabled_value is not None:
            target[self.field] = self.enabled_value


@dataclass(frozen=True, slots=True)
class ReasoningObject:
    """Encode gateways that accept a top-level ``reasoning`` object."""

    efforts: EffortValues
    supports_budget: bool = True

    off_field = ("extra_body", "reasoning")

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        if policy.control is ReasoningControl.OFF:
            _extra_body(body)["reasoning"] = {"enabled": False}
            return

        reasoning: JsonObject = {}
        if policy.budget_tokens is not None and self.supports_budget:
            reasoning["max_tokens"] = policy.budget_tokens
        elif policy.effort is not None and (
            (effort := dict(self.efforts).get(policy.effort)) not in (None, "")
        ):
            reasoning["effort"] = effort
        elif policy.control is ReasoningControl.ON:
            reasoning["enabled"] = True

        if len(reasoning) > 0:
            _extra_body(body)["reasoning"] = reasoning


@dataclass(frozen=True, slots=True)
class ThinkingObjectReasoning:
    """Encode providers with an enabled/disabled ``thinking`` object."""

    enabled: JsonObject
    disabled: JsonObject

    off_field = ("extra_body", "thinking")

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        if policy.control is ReasoningControl.OFF:
            _extra_body(body)["thinking"] = dict(self.disabled)
        elif policy.requests_reasoning:
            _extra_body(body)["thinking"] = dict(self.enabled)


@dataclass(frozen=True, slots=True)
class ChatTemplateReasoning:
    """Encode a provider-wide chat-template boolean without model guessing."""

    field: str = "thinking"

    @property
    def off_field(self) -> tuple[str, ...]:
        return ("extra_body", "chat_template_kwargs", self.field)

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        if not policy.requests_reasoning and policy.control is not ReasoningControl.OFF:
            return
        kwargs = _nested_dict(_extra_body(body), "chat_template_kwargs")
        kwargs[self.field] = policy.control is not ReasoningControl.OFF


@dataclass(frozen=True, slots=True)
class LlamaCppReasoning:
    """Encode llama.cpp's per-request numeric thinking budget."""

    off_field = ("extra_body", "thinking_budget_tokens")

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        if policy.control is ReasoningControl.OFF:
            _extra_body(body)["thinking_budget_tokens"] = 0
        elif (budget := policy.numeric_budget_tokens) is not None:
            _extra_body(body)["thinking_budget_tokens"] = budget


@dataclass(frozen=True, slots=True)
class SplitReasoningOutput:
    """Request separate reasoning output where compute is not controllable."""

    @property
    def off_field(self) -> None:
        return None

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        _extra_body(body)["reasoning_split"] = True


@dataclass(frozen=True, slots=True)
class ModelPrefixReasoning:
    """Select one reasoning encoder by case-insensitive model-ID prefix."""

    routes: tuple[tuple[tuple[str, ...], ReasoningEncoder], ...]
    default: ReasoningEncoder

    def for_model(self, model: object) -> ReasoningEncoder:
        if isinstance(model, str):
            normalized = model.strip().lower()
            for prefixes, encoder in self.routes:
                if any(normalized.startswith(prefix.lower()) for prefix in prefixes):
                    return encoder
        return self.default

    @property
    def off_field(self) -> tuple[str, ...] | None:
        return self.default.off_field

    def off_field_for_model(self, model: str | None) -> tuple[str, ...] | None:
        selected = self.for_model(model)
        if isinstance(selected, ModelPrefixReasoning):
            return selected.off_field_for_model(model)
        return selected.off_field

    def encode(self, body: JsonObject, policy: ReasoningPolicy) -> None:
        self.for_model(body.get("model")).encode(body, policy)


def _is_disabled_value(value: JsonValue) -> bool:
    return value is False or (
        isinstance(value, str) and value.strip().lower() == "none"
    )


def _extra_body(body: JsonObject) -> JsonObject:
    value: JsonValue = body.setdefault("extra_body", {})
    if not isinstance(value, dict):
        raise TypeError("OpenAI extra_body must be an object.")
    return value


def _nested_dict(container: JsonObject, key: str) -> JsonObject:
    value = container.setdefault(key, {})
    if not isinstance(value, dict):
        raise TypeError(f"{key} must be an object.")
    return value


NO_REASONING = NoReasoning()
LLAMACPP_REASONING = LlamaCppReasoning()
SPLIT_REASONING_OUTPUT = SplitReasoningOutput()
