"""Validate Gemini call associations without changing caller-owned history."""

from dataclasses import dataclass
from hashlib import sha256

from ..history_replay import decode_gemini_replay
from .errors import GeminiConversionError
from .models import Content, GeminiRequest, Part
from .replay import ReplayBundle, decode_bundle


@dataclass(frozen=True, slots=True)
class GeminiTurn:
    content: Content
    replay: tuple[ReplayBundle, ...]


def _bundle(signature: str) -> ReplayBundle | None:
    record = decode_gemini_replay(signature)
    if record is None:
        return decode_bundle(signature)
    return ReplayBundle(
        sha256(signature.encode("utf-8")).hexdigest(), records=(record,)
    )


def replay_turns(request: GeminiRequest) -> list[GeminiTurn]:
    """Join SDK chunks closed by an FCC bundle without rewriting unrelated native turns."""
    bundles: dict[str, ReplayBundle] = {}
    turns: list[GeminiTurn] = []
    start = 0
    for content in request.contents:
        replay: list[ReplayBundle] = []
        for part in content.parts:
            if not part.thought_signature or not (
                bundle := _bundle(part.thought_signature)
            ):
                continue
            if content.role == "user":
                raise GeminiConversionError("Reasoning replay requires model content")
            previous = bundles.get(bundle.response_id)
            if previous is not None and previous != bundle:
                raise GeminiConversionError("Conflicting echoed replay bundles")
            if content.role is None:
                content = content.model_copy(update={"role": "model"})
            if previous is None:
                bundles[bundle.response_id] = bundle
                replay.append(bundle)
        if content.role is None and any(part.function_call for part in content.parts):
            content = content.model_copy(update={"role": "model"})
        if replay:
            if start < len(turns):
                parts = [part for row in turns[start:] for part in row.content.parts]
                content = content.model_copy(update={"parts": [*parts, *content.parts]})
                del turns[start:]
            calls = {
                part.function_call.id for part in content.parts if part.function_call
            }
            if any(
                record.call_id not in calls
                for bundle in replay
                for record in bundle.calls
            ):
                raise GeminiConversionError(
                    "Replay metadata does not match this generation's function calls"
                )
        turns.append(GeminiTurn(content, tuple(replay)))
        if (
            replay
            or content.role != "model"
            or any(part.function_response for part in content.parts)
        ):
            start = len(turns)
    return turns


def normalized_history(request: GeminiRequest) -> tuple[GeminiTurn, ...]:
    """Assign portable IDs only on routes that translate Gemini calls."""
    pending: dict[str, str] = {}
    seen: set[str] = set()
    turns = []
    for index, turn in enumerate(replay_turns(request)):
        parts: list[Part] = []
        for part_index, part in enumerate(turn.content.parts):
            call, response = part.function_call, part.function_response
            if call is not None:
                call_id = call.id or f"call_gemini_{index}_{part_index}"
                if call_id in seen:
                    raise GeminiConversionError("Duplicate functionCall id")
                seen.add(call_id)
                pending[call_id] = call.name
                part = part.model_copy(
                    update={"function_call": call.model_copy(update={"id": call_id})}
                )
            elif response is not None:
                matches = [
                    call_id
                    for call_id, name in pending.items()
                    if name == response.name
                ]
                call_id = response.id or (matches[0] if len(matches) == 1 else None)
                if call_id is None or pending.get(call_id) != response.name:
                    raise GeminiConversionError(
                        "Ambiguous, orphaned or duplicate functionResponse"
                    )
                del pending[call_id]
                part = part.model_copy(
                    update={
                        "function_response": response.model_copy(update={"id": call_id})
                    }
                )
            parts.append(part)
        turns.append(
            GeminiTurn(turn.content.model_copy(update={"parts": parts}), turn.replay)
        )
    if pending:
        raise GeminiConversionError("Gemini history has unresolved function calls")
    return tuple(turns)
