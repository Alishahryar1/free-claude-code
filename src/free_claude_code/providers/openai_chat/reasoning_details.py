"""OpenRouter-format structured reasoning replay and stream conversion."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

from free_claude_code.core.history_replay import (
    ReplayRecord,
    encode_replay,
    protected_reasoning,
    readable_reasoning,
)
from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
)
from free_claude_code.core.text import text_or

from .stream_output import ChatStreamOutput


@dataclass(slots=True)
class _ReasoningGroup:
    replay_owner: int
    details: list[JsonObject] = field(default_factory=list)
    slots: dict[tuple[object, object], int] = field(default_factory=dict)
    native_parts: list[str] = field(default_factory=list)
    native_fields: dict[str, list[str]] = field(default_factory=dict)
    visible_parts: dict[tuple[str, int], str] = field(default_factory=dict)
    output_sources: dict[tuple[str, int], int] = field(default_factory=dict)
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

    def before_content(self, output: ChatStreamOutput) -> Iterable[str]:
        if not self._structured_details:
            return self.finish(output)
        if self._group is not None and not self._group.after_content:
            self._group.after_content = True
        return ()

    def events(
        self,
        delta: Mapping[str, JsonValue],
        output: ChatStreamOutput,
        *,
        native_reasoning: str | None,
        native_field: str = "reasoning_content",
        output_reasoning: bool = True,
    ) -> Iterator[str]:
        details = _reasoning_details(delta) if self._structured_details else ()
        if (
            native_reasoning not in (None, "")
            and self._group is not None
            and self._group.native_primary is True
            and self._group.after_content
        ):
            yield from self.before_reasoning(output)
            yield from output.close_content_blocks()
        if self._group is None and (
            (output_reasoning and native_reasoning not in (None, ""))
            or any(
                (output_reasoning and _reasoning_detail_text(detail) is not None)
                or len(_reasoning_detail_opaque(detail)) > 0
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
                detail.get("type") == "reasoning.text"
                and _reasoning_detail_text(detail)
                for detail in details
            ):
                group.native_primary = False
            elif native_reasoning not in (None, ""):
                group.native_primary = True
            elif any(_reasoning_detail_text(detail) for detail in details):
                group.native_primary = False
        if native_reasoning is not None:
            # Later structured details can be aliases, but must not delay the
            # readable source that the provider is already streaming.
            group.native_parts.append(native_reasoning)
            group.native_fields.setdefault(native_field, []).append(native_reasoning)
            if (
                group.native_primary is True
                and output_reasoning
                and native_reasoning != ""
            ):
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
                and group.native_primary is not True
                and ((text := _reasoning_detail_text(detail)) not in (None, ""))
            ):
                visible_parts.append(
                    (
                        ("detail", slot),
                        text,
                        detail.get("type") == "reasoning.summary",
                    )
                )
        for key, text, summary in visible_parts:
            source = _output_source(group, key)
            group.output_sources[key] = source
            yield from output.ensure_reasoning_block(source=source)
            yield output.emit_reasoning_delta(
                text, summary=summary, source=source, replay_owner=group.replay_owner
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
            if ((text := _reasoning_detail_text(detail)) not in (None, ""))
        ]
        aliases = _native_aliases(group)
        for key, text, summary in typed:
            if key in aliases:
                group.output_sources[key] = 0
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
        if native != "":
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
        if remaining != "":
            source = _output_source(group, key)
            group.output_sources[key] = source
            yield from output.begin_reasoning_record(source=source)
            yield output.emit_reasoning_delta(
                remaining,
                summary=summary,
                source=source,
                replay_owner=group.replay_owner,
            )

    def finish(self, output: ChatStreamOutput) -> Iterator[str]:
        group, self._group = self._group, None
        if group is not None:
            yield from self._remaining_readable(output, group)
            native = _native_record(group)
            captured = bool(native) and output.capture_reasoning_record(
                native, replay_owner=group.replay_owner
            )
            captured_zero = (
                not captured
                and output.replay_origin is not None
                and len(_native_aliases(group)) > 0
                and any(
                    protected_reasoning(detail)
                    for slot, detail in enumerate(group.details)
                    if _output_source(group, ("detail", slot)) == 0
                )
            )
            if captured_zero:
                # Late typed aliases belong to the already published scalar.
                # Other full-text sources retain their own records and signatures.
                yield from output.complete_reasoning_record(
                    [_alias_carrier(output, group, native)],
                    source=0,
                )
            for slot, detail in enumerate(group.details):
                if detail.get("type") != "reasoning.text":
                    continue
                key = ("detail", slot)
                source = group.output_sources.get(key, slot + 1)
                opaque = (
                    _reasoning_detail_opaque(detail)
                    if not captured and not (captured_zero and source == 0)
                    else []
                )
                if len(opaque) > 0 and output.replay_origin is not None:
                    # Preserve this source boundary through history conversion.
                    # An independent ordinary thought may have identical text.
                    opaque = [
                        encode_replay(
                            ReplayRecord(
                                output.replay_origin, {"reasoning_details": [detail]}
                            )
                        )
                    ]
                if (
                    group.output_reasoning
                    and detail.get("text") == ""
                    and len(opaque) > 0
                    and key not in group.output_sources
                ):
                    yield from output.begin_reasoning_record(source=source)
                    yield output.emit_reasoning_delta(
                        "", source=source, replay_owner=group.replay_owner
                    )
                yield from output.complete_reasoning_record(opaque, source=source)
            yield from output.complete_reasoning_record(
                [
                    value
                    for detail in group.details
                    if detail.get("type") != "reasoning.text"
                    for value in _reasoning_detail_opaque(detail)
                ]
                if not captured and not captured_zero
                else []
            )


def _alias_carrier(
    output: ChatStreamOutput, group: _ReasoningGroup, native: JsonObject
) -> str:
    assert output.replay_origin is not None
    scoped: JsonObject = {
        **native,
        "reasoning_details": [
            detail
            for slot, detail in enumerate(group.details)
            if _output_source(group, ("detail", slot)) == 0
        ],
    }
    return encode_replay(ReplayRecord(output.replay_origin, scoped))


def _native_aliases(group: _ReasoningGroup) -> set[tuple[str, int]]:
    published = group.visible_parts.get(("native", 0))
    if group.native_primary is not True or published in (None, ""):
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
            if ((text := _reasoning_detail_text(detail)) not in (None, ""))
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


def _output_source(group: _ReasoningGroup, key: tuple[str, int]) -> int:
    if key in group.output_sources:
        return group.output_sources[key]
    if key[0] == "detail" and group.details[key[1]].get("type") == "reasoning.text":
        return key[1] + 1
    return 0


def _native_record(group: _ReasoningGroup) -> JsonObject:
    native: JsonObject = {
        key: "".join(parts) for key, parts in group.native_fields.items()
    }
    if len(group.details) > 0:
        native["reasoning_details"] = deepcopy(group.details)
    return native


def hide_readable_reasoning(delta: JsonObject) -> None:
    """Drop reasoning text from a native delta, keeping opaque replay state."""
    for key in ("reasoning_content", "reasoning"):
        _ = delta.pop(key, None)
    details = delta.pop("reasoning_details", None)
    if not isinstance(details, list):
        return
    opaque: list[JsonValue] = [
        detail
        if _is_opaque_detail(detail)
        else {
            key: value
            for key, value in detail.items()
            if key not in {"text", "summary", "content", "reasoning"}
        }
        for detail in details
        if isinstance(detail, dict) and len(_reasoning_detail_opaque(detail)) > 0
    ]
    if len(opaque) > 0:
        delta["reasoning_details"] = opaque


def _reasoning_details(
    delta: Mapping[str, JsonValue],
) -> Sequence[Mapping[str, JsonValue]]:
    details = delta.get("reasoning_details")
    if details is None:
        extra = delta.get("model_extra")
        if isinstance(extra, Mapping):
            details = extra.get("reasoning_details")
    if not isinstance(details, Sequence) or isinstance(details, str):
        return ()
    return [detail for detail in details if isinstance(detail, Mapping)]


def _reasoning_detail_text(detail: Mapping[str, JsonValue]) -> str | None:
    if detail.get("type") == "reasoning.summary":
        return text_or(
            "".join(
                text
                for text, _ in readable_reasoning({"reasoning_details": [dict(detail)]})
            ),
            None,
        )
    if _is_opaque_detail(detail):
        return None
    for key in ("text", "content", "reasoning"):
        value = detail.get(key)
        if isinstance(value, str) and value != "":
            return value
    return None


def _is_opaque_detail(detail: Mapping[str, JsonValue]) -> bool:
    kind = str(detail.get("type", "")).lower()
    return "encrypted" in kind or "redacted" in kind


def _reasoning_detail_opaque(detail: Mapping[str, JsonValue]) -> list[str]:
    kind = str(detail.get("type", "")).lower()
    keys = (
        ("data", "signature")
        if _is_opaque_detail(detail)
        else ("signature",)
        if kind.startswith("reasoning.")
        else ()
    )
    return [
        value
        for key in keys
        if isinstance(value := detail.get(key), str) and value != ""
    ]
