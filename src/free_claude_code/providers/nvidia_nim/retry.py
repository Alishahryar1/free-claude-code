"""NVIDIA NIM retry-body downgrade helpers."""

from collections.abc import Callable
from copy import deepcopy

from free_claude_code.core.json_types import JsonObject


def clone_body_without_chat_template(body: JsonObject) -> JsonObject | None:
    """Clone a request body and strip NIM chat-template control fields."""
    return _clone_strip_extra_body(body, _strip_chat_template_fields)


def clone_body_without_reasoning_effort(body: JsonObject) -> JsonObject | None:
    """Clone a request body and strip NIM reasoning_effort when not disabling reasoning."""
    effort = body.get("reasoning_effort")
    extra_body = body.get("extra_body")
    extra_effort = (
        extra_body.get("reasoning_effort") if isinstance(extra_body, dict) else None
    )
    if effort == "none" or extra_effort == "none":
        return None
    removed = False
    cloned_body = deepcopy(body)
    if cloned_body.pop("reasoning_effort", None) is not None:
        removed = True
    cloned_extra = cloned_body.get("extra_body")
    if isinstance(cloned_extra, dict):
        if cloned_extra.pop("reasoning_effort", None) is not None:
            removed = True
        if len(cloned_extra) == 0:
            _ = cloned_body.pop("extra_body", None)
    return cloned_body if removed else None


def _clone_strip_extra_body(
    body: JsonObject,
    strip: Callable[[JsonObject], bool],
) -> JsonObject | None:
    cloned_body = deepcopy(body)
    extra_body = cloned_body.get("extra_body")
    if not isinstance(extra_body, dict):
        return None
    if not strip(extra_body):
        return None
    if len(extra_body) == 0:
        del cloned_body["extra_body"]
    return cloned_body


def _strip_chat_template_fields(extra_body: JsonObject) -> bool:
    removed = extra_body.pop("chat_template", None) is not None
    if extra_body.pop("chat_template_kwargs", None) is not None:
        removed = True
    return removed
