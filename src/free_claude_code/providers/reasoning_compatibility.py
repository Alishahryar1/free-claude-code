"""Prepare tolerant computation intent without guessing backend identity."""

import re
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.diagnostics import extract_upstream_error_detail
from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
    is_wire_list,
    is_wire_mapping,
    json_object,
    load_json_value,
)
from free_claude_code.core.reasoning import (
    ReasoningCapability,
    ReasoningControl,
    ReasoningPolicy,
)


def prepare_messages_reasoning(
    request: MessagesRequest,
    reasoning: ReasoningPolicy,
    *,
    model_info: ProviderModelInfo | None,
    can_disable: bool,
    normal_max_tokens: int | None,
) -> tuple[MessagesRequest, ReasoningPolicy]:
    """Resolve only tolerant intent; retain original intent in execution owners."""
    if reasoning.control is not ReasoningControl.PREFER_OFF:
        return request, reasoning
    capability = (
        model_info.reasoning_capability
        if model_info is not None
        else ReasoningCapability.UNKNOWN
    )
    disable = can_disable and capability not in {
        ReasoningCapability.NONE,
        ReasoningCapability.REQUIRED,
    }
    normal_allowance = capability not in {
        ReasoningCapability.NONE,
        ReasoningCapability.OPTIONAL,
    } or (capability is ReasoningCapability.OPTIONAL and not can_disable)
    output_config = (
        dict(request.output_config) if request.output_config is not None else {}
    )
    _ = output_config.pop("effort", None)
    limit = request.max_tokens
    if normal_allowance:
        limit = (
            max(limit or 0, normal_max_tokens)
            if normal_max_tokens is not None
            else None
        )
    return request.model_copy(
        update={
            "thinking": None,
            "output_config": output_config if len(output_config) > 0 else None,
            "max_tokens": limit,
        }
    ), ReasoningPolicy.off() if disable else ReasoningPolicy.provider_default()


@dataclass(frozen=True, slots=True)
class ReasoningCorrection:
    """One request's owned OFF field and normal output allowance."""

    off_fields: tuple[tuple[str, ...], ...]
    limit_field: str | tuple[str, ...]
    normal_max_tokens: int | None
    output_cap: int | None = None
    provider_rejection: Callable[[Exception], bool] | None = None

    def retry_body(
        self,
        error: Exception,
        body: JsonObject,
        *,
        sent_body: Mapping[str, object] | None = None,
    ) -> JsonObject | None:
        """Remove the sent control only after an explicit validation rejection."""
        present: list[tuple[str, ...]] = []
        for path in self.off_fields:
            target: JsonValue = body
            sent: object = body if sent_body is None else sent_body
            for key in path:
                if (
                    not isinstance(target, Mapping)
                    or key not in target
                    or not is_wire_mapping(sent)
                    or key not in sent
                ):
                    break
                target = target[key]
                sent = sent[key]
            else:
                if target == sent:
                    present.append(path)
        if len(present) == 0 or not (
            any(_disable_rejected(error, path) for path in present)
            or (self.provider_rejection is not None and self.provider_rejection(error))
        ):
            return None
        result = deepcopy(body)
        for path in present:
            parents = []
            current = result
            for key in path[:-1]:
                parents.append((current, key))
                current = json_object(current[key])
            del current[path[-1]]
            for parent, key in reversed(parents):
                if not bool(parent[key]):
                    del parent[key]
        limit_path = (
            (self.limit_field,)
            if isinstance(self.limit_field, str)
            else self.limit_field
        )
        limit_body = result
        for key in limit_path[:-1]:
            limit_body = json_object(limit_body.setdefault(key, {}))
        limit_field = limit_path[-1]
        if self.normal_max_tokens is None:
            _ = limit_body.pop(limit_field, None)
        else:
            existing = limit_body.get(limit_field)
            limit = max(
                existing if isinstance(existing, int) else 0, self.normal_max_tokens
            )
            limit_body[limit_field] = (
                min(limit, self.output_cap) if self.output_cap is not None else limit
            )
        return result


def _disable_rejected(error: Exception, field: tuple[str, ...]) -> bool:
    detail = extract_upstream_error_detail(error)
    if not detail.is_invalid_request(code=getattr(error, "code", None)):
        return False
    text = detail.body_text or detail.exception_text or ""
    try:
        payload = load_json_value(text)
    except ValueError:
        payload = {"message": text}
    return reasoning_control_rejected(payload, field)


def reasoning_control_rejected(payload: object, field: tuple[str, ...]) -> bool:
    """Match an explicit rejection tied to an owned field in an error payload."""
    return any(
        _record_rejects_control(record, field) for record in _error_records(payload)
    )


def _error_records(payload: object) -> Iterator[Mapping[object, object]]:
    if is_wire_mapping(payload):
        if any(
            isinstance(payload.get(key), str) for key in ("message", "msg", "detail")
        ):
            yield payload
        for key in ("error", "errors", "detail"):
            if key in payload:
                yield from _error_records(payload[key])
    elif is_wire_list(payload):
        for item in payload:
            yield from _error_records(item)


def _record_rejects_control(
    record: Mapping[object, object], field: tuple[str, ...]
) -> bool:
    message = next(
        (
            record[key]
            for key in ("message", "msg", "detail")
            if isinstance(record.get(key), str)
        ),
        "",
    )
    text = str(message).lower()
    param = record.get("param", record.get("loc"))
    rejected = r"(?:not supported|unsupported|unknown parameter|unrecognized|extra inputs are not permitted|must be one of|not allowed|invalid value)"
    if param is not None:
        parts = [
            match[0] for match in re.finditer(r"[a-z_][a-z_0-9]*", str(param).lower())
        ]
        while len(parts) > 0 and parts[0] in ("body", "request", "extra_body"):
            del parts[0]
        expected = [part.lower() for part in field if part != "extra_body"]
        matches = parts[: len(expected)] == expected or parts == [field[-1].lower()]
        if not matches:
            return False
        return re.search(rejected, text) is not None or _mandatory_reasoning(text)
    if _mandatory_reasoning(text):
        return True
    name = re.escape(field[-1].lower()) + r"(?:\.[a-z_][a-z_0-9]*)*"
    return bool(
        re.search(
            rf"\b{name}\b['\"\s:]*(?:(?:parameter|field|value)\s+)?(?:is\s+)?{rejected}"
            rf"|\b(?:unsupported|unrecognized|unknown)(?:\s+(?:parameter|field|argument))?[:\s'\"]+{name}\b"
            rf"|\bdoes not support\s+['\"]?{name}\b",
            text,
        )
    )


def _mandatory_reasoning(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:reasoning|thinking)\s+(?:is\s+)?(?:mandatory|required|cannot be disabled|can't be disabled)\b",
            text,
        )
    )
