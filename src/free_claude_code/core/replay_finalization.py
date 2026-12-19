"""Seal native continuation replay against output actually released to the client."""

from collections.abc import Callable, Iterator
from dataclasses import replace

from .chat_completions.response import chat_delta
from .continuation_request import ContinuationRequest
from .history_replay import (
    HistoryReplayError,
    decode_gemini_replay,
    decode_replay,
    encode_gemini_replay,
    encode_replay,
    is_replay,
)
from .json_types import (
    DecimalJsonObject,
    JsonObject,
    json_array_or_empty,
    json_object,
    json_object_or_empty,
    json_objects,
    json_objects_or_empty,
)
from .recovery_limits import RECOVERY_RETENTION_BYTES
from .stream_recovery import DeliveredPrefix


def _carrier_fields(
    payload: DecimalJsonObject,
) -> Iterator[tuple[DecimalJsonObject, str]]:
    block = payload.get("content_block")
    if isinstance(block, dict):
        if block.get("type") == "redacted_thinking":
            yield block, "data"
        elif block.get("type") == "thinking":
            yield block, "signature"
    response = json_object_or_empty(payload.get("response"))
    for item in [payload.get("item"), *json_array_or_empty(response.get("output"))]:
        if isinstance(item, dict) and item.get("type") == "reasoning":
            yield item, "encrypted_content"
    for choice in json_objects_or_empty(payload.get("choices")):
        delta = chat_delta(choice)
        for detail in json_array_or_empty(delta.get("reasoning_details")):
            if isinstance(detail, dict) and detail.get("type") == "reasoning.encrypted":
                yield detail, "data"
    for candidate in json_objects(payload.get("candidates", [])):
        content = json_object(candidate.get("content", {}))
        for part in json_objects(content.get("parts", [])):
            yield part, "thoughtSignature"


def finalize_replay(
    payload: DecimalJsonObject,
    prefix: Callable[[], DeliveredPrefix],
    sealed: dict[str, str],
) -> bool:
    """Replace draft carriers in known protocol fields, before their publication."""
    changed = False
    for container, key in _carrier_fields(payload):
        value = container.get(key)
        if not isinstance(value, str):
            continue
        if value in sealed:
            container[key] = sealed[value]
            changed = True
            continue
        native = key == "thoughtSignature"
        record = (
            decode_gemini_replay(value)
            if native
            else decode_replay(value)
            if is_replay(value)
            else None
        )
        if record is None:
            continue
        continuation = record.continuation
        if continuation is None or continuation.echo is not None:
            continue
        seed = prefix().continuation
        if seed is None:
            raise HistoryReplayError(
                "The public response cannot be retained for continuation replay."
            )
        # These calls are completed output. Their results arrive next turn.
        history = ContinuationRequest("gemini").history(
            seed, {"model": record.origin.model}, allow_pending_calls=True
        )
        if len(history) != 1:
            raise HistoryReplayError(
                "Continuation replay requires one public assistant turn."
            )
        # Gemini history is projected through the native JSON model before replay.
        turn: JsonObject = history[0]
        echo = tuple(json_objects(turn["parts"]))
        encoded = (encode_gemini_replay if native else encode_replay)(
            replace(
                record,
                continuation=replace(continuation, echo=echo),
            )
        )
        if (
            sum(len(item) for item in sealed.values()) + len(encoded)
            > RECOVERY_RETENTION_BYTES
        ):
            raise HistoryReplayError(
                "Continuation replay exceeded the retention limit."
            )
        sealed[value] = encoded
        container[key] = encoded
        changed = True
    return changed
