"""Identify Groq reasoning choices from a rejection and adapt a Chat request."""

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import openai

from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
    is_list_or_tuple,
    is_wire_mapping,
    load_json_value,
)

REASONING_FIELD = "reasoning_effort"
_KNOWN_VALUES = frozenset({"none", "default", "low", "medium", "high"})
_FIELD_PATTERN = re.compile(r"(?<![a-z0-9_])reasoning_effort(?![a-z0-9_])", re.I)
_VALUE_PATTERN = re.compile(
    r"(?<![a-z0-9_])(none|default|low|medium|high)(?![a-z0-9_])",
    re.I,
)
_ALLOWED_MARKER = re.compile(
    r"(?:"
    r"(?:must|should|needs?\s+to)\s+be\s+one\s+of"
    r"|expected(?:\s+to\s+be)?\s+one\s+of"
    r"|(?:allowed|valid|accepted)\s+(?:values?|options?)"
    r")",
    re.I,
)
_CLAUSE_END = re.compile(r"(?:\r?\n|;|[.!?](?:\s|$))")
_UNSUPPORTED_PHRASE = re.compile(
    r"(?:"
    r"unsupported\s+(?:parameter|field)"
    r"|(?:parameter|field)(?:\s+\S+){0,3}\s+is\s+not\s+supported"
    r"|unknown\s+(?:parameter|field)"
    r"|unrecognized\s+(?:parameter|field)"
    r"|does\s+not\s+support"
    r"|is\s+not\s+supported"
    r")",
    re.I,
)


@dataclass(frozen=True, slots=True)
class _ErrorCandidate:
    text: str
    field_context: bool = False


def parse_reasoning_vocabulary(error: Exception) -> frozenset[str] | None:
    """Return Groq's accepted known values, or an understood empty vocabulary."""
    if not _is_bad_request(error):
        return None

    candidates = _error_candidates(error)
    for candidate in candidates:
        for marker in _ALLOWED_MARKER.finditer(candidate.text):
            if not _marker_targets_reasoning(candidate, marker):
                continue
            tail = candidate.text[marker.end() : marker.end() + 512]
            clause = _CLAUSE_END.split(tail, maxsplit=1)[0]
            values: set[str] = set()
            for match in _VALUE_PATTERN.finditer(clause):
                candidate_value: str = match[1]
                value = candidate_value.lower()
                if value in _KNOWN_VALUES:
                    values.add(value)
            return frozenset(values)

    for candidate in candidates:
        for phrase in _UNSUPPORTED_PHRASE.finditer(candidate.text):
            if _marker_targets_reasoning(candidate, phrase):
                return frozenset()

    return None


def rewrite_reasoning_effort(
    body: JsonObject, accepted: frozenset[str]
) -> JsonObject | None:
    """Clone ``body`` with a compatible known effort, or omit the field."""
    current = body.get(REASONING_FIELD)
    if not isinstance(current, str):
        return None

    normalized = current.lower()
    if normalized in accepted:
        return None

    rewritten = dict(body)
    if normalized in {"low", "medium", "high"} and "default" in accepted:
        rewritten[REASONING_FIELD] = "default"
    else:
        del rewritten[REASONING_FIELD]
    return rewritten


def _is_bad_request(error: Exception) -> bool:
    if isinstance(error, openai.BadRequestError):
        return True
    if getattr(error, "status_code", None) == 400:
        return True
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None) == 400


def _error_candidates(error: Exception) -> tuple[_ErrorCandidate, ...]:
    body: object = getattr(error, "body", None)
    if body is not None:
        return _payload_error_candidates(body)

    response = getattr(error, "response", None)
    try:
        response_text = getattr(response, "text", None)
    except Exception:
        response_text = None
    if isinstance(response_text, str) and response_text.strip() != "":
        return _payload_error_candidates(response_text)

    try:
        error_text = str(error)
    except Exception:
        error_text = ""
    return _payload_error_candidates(error_text)


def _payload_error_candidates(value: object) -> tuple[_ErrorCandidate, ...]:
    if isinstance(value, str):
        parsed = _parse_json_container(value)
        if parsed is not None:
            value = parsed
    return _deduplicate_candidates(_body_error_candidates(value))


def _deduplicate_candidates(
    candidates: Iterator[_ErrorCandidate],
) -> tuple[_ErrorCandidate, ...]:
    result: list[_ErrorCandidate] = []
    positions: dict[str, int] = {}
    for candidate in candidates:
        text = candidate.text.strip()
        if text == "":
            continue
        normalized = _ErrorCandidate(text, candidate.field_context)
        position = positions.get(text)
        if position is None:
            positions[text] = len(result)
            result.append(normalized)
        elif candidate.field_context and not result[position].field_context:
            result[position] = normalized
    return tuple(result)


def _parse_json_container(
    text: str,
) -> Mapping[str, JsonValue] | list[JsonValue] | None:
    try:
        parsed = load_json_value(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, (Mapping, list)) else None


def _body_error_candidates(value: object) -> Iterator[_ErrorCandidate]:
    if isinstance(value, str):
        yield _ErrorCandidate(value)
        return

    if is_wire_mapping(value):
        local_context = _mapping_names_reasoning_field(value)
        for key, child in value.items():
            if str(key).lower() in {"message", "detail"} and isinstance(child, str):
                yield _ErrorCandidate(child, local_context)
        for child in value.values():
            if is_wire_mapping(child) or is_list_or_tuple(child):
                yield from _body_error_candidates(child)
        return

    if is_list_or_tuple(value):
        for child in value:
            yield from _body_error_candidates(child)


def _mapping_names_reasoning_field(value: Mapping[object, object]) -> bool:
    for key, parameter in value.items():
        if (
            str(key).lower() in {"param", "parameter"}
            and isinstance(parameter, str)
            and parameter.strip().lower() == REASONING_FIELD
        ):
            return True
    return False


def _marker_targets_reasoning(
    candidate: _ErrorCandidate, marker: re.Match[str]
) -> bool:
    if candidate.field_context:
        return True
    for field in _FIELD_PATTERN.finditer(candidate.text):
        start = min(field.start(), marker.start())
        end = max(field.end(), marker.end())
        between = candidate.text[start:end]
        if len(between) <= 128 and _CLAUSE_END.search(between) is None:
            return True
    return False
