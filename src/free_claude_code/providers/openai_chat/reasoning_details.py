"""OpenRouter-format structured reasoning replay and stream conversion."""

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TypeGuard

from free_claude_code.core.history_replay import (
    ReplayRecord,
    encode_replay,
    readable_reasoning,
)
from free_claude_code.core.json_types import JsonObject, wire_field

from .stream_output import ChatStreamOutput


@dataclass(slots=True)
class _ReasoningGroup:
    replay_owner: int
    details: list[JsonObject] = field(default_factory=list)
    slots: dict[tuple[object, object], int] = field(default_factory=dict)
    native_parts: list[str] = field(default_factory=list)
    native_fields: dict[str, list[str]] = field(default_factory=dict)
    visible_parts: dict[tuple[str, int], str] = field(default_factory=dict)
    output_reasoning: bool = True
    after_content: bool = False
    # Publish the first readable source while later aliases retain native metadata.
    native_primary: bool | None = None


class StructuredReasoningStream:
    """Collect replay groups independently of their visible wire blocks."""

    def __init__(self, *, structured_details: bool = True) -> None:
        self._group: _ReasoningGroup | None = None
        self._structured_details = structured_details
        self._next_replay_owner = 0

    @property
    def active(self) -> bool:
        return self._group is not None

    def before_reasoning(self, output: ChatStreamOutput) -> Iterator[str]:
        if self._group is not None and self._group.after_content:
            yield from self.finish(output)

    def before_content(self, output: ChatStreamOutput) -> Iterator[str]:
        if not self._structured_details:
            return self.finish(output)
        if self._group is not None and not self._group.after_content:
            self._group.after_content = True
        return iter(())

    def events(
        self,
        delta: object,
        output: ChatStreamOutput,
        *,
        native_reasoning: str | None,
        native_field: str = "reasoning_content",
        output_reasoning: bool = True,
    ) -> Iterator[str]:
        details = _reasoning_details(delta) if self._structured_details else ()
        if (
            native_reasoning
            and self._group is not None
            and self._group.native_primary
            and self._group.after_content
        ):
            yield from self.before_reasoning(output)
            yield from output.close_content_blocks()
        if self._group is None and (
            (output_reasoning and native_reasoning)
            or any(
                (output_reasoning and _reasoning_detail_text(detail))
                or _reasoning_detail_opaque(detail)
                for detail in details
            )
        ):
            self._group = _ReasoningGroup(
                self._next_replay_owner, output_reasoning=output_reasoning
            )
            self._next_replay_owner += 1
        group = self._group
        if group is None:
            return
        if group.native_primary is None:
            if any(
                wire_field(detail, "type") == "reasoning.text"
                and _reasoning_detail_text(detail)
                for detail in details
            ):
                group.native_primary = False
            elif native_reasoning:
                group.native_primary = True
            elif any(_reasoning_detail_text(detail) for detail in details):
                group.native_primary = False
        if native_reasoning is not None:
            # Later structured details can be aliases, but must not delay the
            # readable source that the provider is already streaming.
            group.native_parts.append(native_reasoning)
            group.native_fields.setdefault(native_field, []).append(native_reasoning)
            if group.native_primary and output_reasoning and native_reasoning:
                yield from output.ensure_reasoning_block()
                yield output.emit_reasoning_delta(
                    native_reasoning, replay_owner=group.replay_owner
                )
                key = ("native", 0)
                group.visible_parts[key] = (
                    group.visible_parts.get(key, "") + native_reasoning
                )
        visible_parts: list[tuple[tuple[str, int], str, bool]] = []
        for detail in details:
            if isinstance(detail, Mapping):
                value: JsonObject = deepcopy(dict(detail))
                identity = value.get("index", value.get("id"))
                key = (identity, value.get("type"))
                if isinstance(identity, str | int) and key in group.slots:
                    slot = group.slots[key]
                    current = group.details[slot]
                    for name, part in value.items():
                        if (
                            name
                            in {
                                "text",
                                "summary",
                                "content",
                                "reasoning",
                                "data",
                                "signature",
                            }
                            and isinstance(part, str)
                            and isinstance(previous := current.get(name), str)
                        ):
                            current[name] = previous + part
                        else:
                            current[name] = part
                else:
                    slot = len(group.details)
                    if isinstance(identity, str | int):
                        group.slots[key] = slot
                    group.details.append(value)
                if (
                    output_reasoning
                    and not group.after_content
                    and not group.native_primary
                    and (text := _reasoning_detail_text(detail))
                ):
                    visible_parts.append(
                        (
                            ("detail", slot),
                            text,
                            wire_field(detail, "type") == "reasoning.summary",
                        )
                    )
        for key, text, summary in visible_parts:
            yield from output.ensure_reasoning_block()
            yield output.emit_reasoning_delta(
                text, summary=summary, replay_owner=group.replay_owner
            )
            group.visible_parts[key] = group.visible_parts.get(key, "") + text

    def _remaining_readable(
        self, output: ChatStreamOutput, group: _ReasoningGroup
    ) -> Iterator[str]:
        if not group.output_reasoning:
            return
        typed = [
            (("detail", slot), text, detail.get("type") == "reasoning.summary")
            for slot, detail in enumerate(group.details)
            if (text := _reasoning_detail_text(detail))
        ]
        aliases = _native_aliases(group)
        for key, text, summary in typed:
            if key in aliases:
                group.visible_parts[key] = text
                continue
            yield from self._remaining_part(output, group, key, text, summary=summary)
            group.visible_parts[key] = text
        represented = set(group.visible_parts.values())
        for summary in (None, False, True):
            emitted = [
                group.visible_parts.get(key, "")
                for key, _, is_summary in typed
                if summary is None or summary == is_summary
            ]
            represented.update(("".join(emitted), "\n\n".join(emitted)))
        native = "".join(group.native_parts)
        if native:
            if native not in represented:
                yield from self._remaining_part(
                    output, group, ("native", 0), native, summary=False
                )
            group.visible_parts[("native", 0)] = native

    def _remaining_part(
        self,
        output: ChatStreamOutput,
        group: _ReasoningGroup,
        key: tuple[str, int],
        text: str,
        *,
        summary: bool,
    ) -> Iterator[str]:
        remaining = text.removeprefix(group.visible_parts.get(key, ""))
        if remaining:
            yield from output.begin_reasoning_record()
            yield output.emit_reasoning_delta(
                remaining,
                summary=summary,
                replay_owner=group.replay_owner,
            )

    def finish(self, output: ChatStreamOutput) -> Iterator[str]:
        group, self._group = self._group, None
        if group is None:
            return
        yield from self._remaining_readable(output, group)
        native = _native_record(group)
        if native and output.capture_reasoning_record(
            native, replay_owner=group.replay_owner
        ):
            yield from output.complete_reasoning_record([])
            return

        opaque = [
            value
            for detail in group.details
            for value in _reasoning_detail_opaque(detail)
        ]
        if opaque and output.replay_origin:
            # One carrier owns the original sequence, including its unsigned siblings.
            opaque = [encode_replay(ReplayRecord(output.replay_origin, native))]
        if (
            opaque
            and group.output_reasoning
            and not group.visible_parts
            and any(
                detail.get("type") == "reasoning.text" and detail.get("text") == ""
                for detail in group.details
            )
        ):
            yield from output.begin_reasoning_record()
            yield output.emit_reasoning_delta("", replay_owner=group.replay_owner)
        yield from output.complete_reasoning_record(opaque)


def _native_aliases(group: _ReasoningGroup) -> set[tuple[str, int]]:
    published = group.visible_parts.get(("native", 0))
    if not group.native_primary or not published:
        return set()
    aliases = {
        ("detail", slot)
        for slot, detail in enumerate(group.details)
        if _reasoning_detail_text(detail) == published
    }
    for summary in (None, False, True):
        parts = [
            (("detail", slot), text)
            for slot, detail in enumerate(group.details)
            if (text := _reasoning_detail_text(detail))
            and (
                summary is None
                or (detail.get("type") == "reasoning.summary") == summary
            )
        ]
        if published in {
            "".join(text for _, text in parts),
            "\n\n".join(text for _, text in parts),
        }:
            aliases.update(key for key, _ in parts)
    return aliases


def _native_record(group: _ReasoningGroup) -> JsonObject:
    native: JsonObject = {
        key: "".join(parts) for key, parts in group.native_fields.items()
    }
    if group.details:
        native["reasoning_details"] = deepcopy(group.details)
    return native


def _reasoning_details(delta: object) -> Sequence[object]:
    details = wire_field(delta, "reasoning_details")
    if details is None:
        extra = wire_field(delta, "model_extra")
        if isinstance(extra, Mapping):
            details = extra.get("reasoning_details")
    return details if _is_sequence(details) else ()


def _reasoning_detail_text(detail: object) -> str | None:
    if isinstance(detail, Mapping) and detail.get("type") == "reasoning.summary":
        return (
            "".join(
                text
                for text, _ in readable_reasoning({"reasoning_details": [dict(detail)]})
            )
            or None
        )
    kind = str(wire_field(detail, "type") or "").lower()
    if "encrypted" in kind or "redacted" in kind:
        return None
    for key in ("text", "content", "reasoning"):
        value = wire_field(detail, key)
        if isinstance(value, str) and value:
            return value
    return None


def _reasoning_detail_opaque(detail: object) -> list[str]:
    kind = str(wire_field(detail, "type") or "").lower()
    keys = (
        ("data", "signature")
        if "encrypted" in kind or "redacted" in kind
        else ("signature",)
        if kind.startswith("reasoning.")
        else ()
    )
    return [
        value
        for key in keys
        if isinstance(value := wire_field(detail, key), str) and value
    ]


def _is_sequence(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray
    )
