"""Stateless source-native state carried in Gemini's opaque signature field."""

import base64
import json
import re
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import cast

from free_claude_code.core.json_types import load_json_value

from ..history_replay import (
    GEMINI_BUNDLE_PREFIX,
    HistoryProtocol,
    ReplayOrigin,
    ReplayRecord,
    decode_replay,
    encode_replay,
    is_gemini_bundle,
    protected_reasoning,
)
from ..json_types import JsonObject
from .errors import GeminiConversionError

_PREFIX = GEMINI_BUNDLE_PREFIX + b"v1:"
_PROTECTED_PREFIX = GEMINI_BUNDLE_PREFIX + b"v2:"


@dataclass(frozen=True, slots=True)
class CallReplay:
    origin: ReplayOrigin
    call_id: str
    extra_content: JsonObject


@dataclass(frozen=True, slots=True)
class ReplayBundle:
    response_id: str
    records: tuple[ReplayRecord, ...] = ()
    calls: tuple[CallReplay, ...] = ()
    thought_echo_sha256: str | None = None
    protected_echo: tuple[tuple[int, int, int], ...] | None = None


def encode_bundle(bundle: ReplayBundle) -> str:
    payload: JsonObject = {
        "response_id": bundle.response_id,
        "records": [encode_replay(record) for record in bundle.records],
        "calls": [asdict(call) for call in bundle.calls],
    }
    if bundle.thought_echo_sha256 is not None:
        payload["thought_echo_sha256"] = bundle.thought_echo_sha256
    if bundle.protected_echo is not None:
        payload["protected_echo"] = bundle.protected_echo
    raw = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    prefix = _PROTECTED_PREFIX if bundle.protected_echo is not None else _PREFIX
    return base64.b64encode(prefix + raw.encode()).decode("ascii")


def decode_bundle(signature: str) -> ReplayBundle | None:
    if not is_gemini_bundle(signature):
        return None
    try:
        raw = base64.b64decode(
            signature + "=" * (-len(signature) % 4), altchars=b"-_", validate=True
        )
        protected = raw.startswith(_PROTECTED_PREFIX)
        if not protected and not raw.startswith(_PREFIX):
            raise ValueError("Unsupported Gemini replay version")
        value = load_json_value(raw[len(_PROTECTED_PREFIX if protected else _PREFIX) :])
        allowed = (
            {"thought_echo_sha256", "protected_echo"}
            if protected
            else {"thought_echo_sha256"}
        )
        if not isinstance(value, dict) or set(value) - allowed != {
            "response_id",
            "records",
            "calls",
        }:
            raise ValueError("Invalid bundle fields")
        digest = value.get("thought_echo_sha256")
        if "thought_echo_sha256" in value and (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
        ):
            raise ValueError("Invalid thought echo digest")
        if not isinstance(value["response_id"], str) or not value["response_id"]:
            raise ValueError("Missing response identity")
        if not isinstance(value["records"], list) or not isinstance(
            value["calls"], list
        ):
            raise ValueError("Invalid replay collections")
        decoded: list[ReplayRecord] = []
        for record in value["records"]:
            if not isinstance(record, str):
                raise ValueError("Invalid reasoning record")
            decoded.append(decode_replay(record))
        records = tuple(decoded)
        echo = None
        if protected:
            if any(not protected_reasoning(record.native) for record in records):
                raise ValueError("Unsigned protected replay record")
            ranges = value.get("protected_echo")
            if not isinstance(ranges, list):
                raise ValueError("Missing protected echo ranges")
            echo = []
            previous_end = 0
            for span in ranges:
                if not isinstance(span, list) or len(span) != 3:
                    raise ValueError("Invalid protected echo range")
                record_index, start, end = span
                if (
                    type(record_index) is not int
                    or type(start) is not int
                    or type(end) is not int
                    or not 0 <= record_index < len(records)
                    or start < previous_end
                    or end <= start
                ):
                    raise ValueError("Invalid protected echo range")
                echo.append((record_index, start, end))
                previous_end = end
            if echo and digest is None:
                raise ValueError("Missing protected echo digest")
        calls = tuple(_call_record(item) for item in value["calls"])
        if len({call.call_id for call in calls}) != len(calls):
            raise ValueError("Duplicate call metadata")
        return ReplayBundle(
            value["response_id"],
            records,
            calls,
            digest if isinstance(digest, str) else None,
            tuple(echo) if echo is not None else None,
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
    ) as error:
        raise GeminiConversionError(
            "Malformed Gemini thoughtSignature replay"
        ) from error


def _call_record(value: object) -> CallReplay:
    if not isinstance(value, dict) or set(value) != {
        "origin",
        "call_id",
        "extra_content",
    }:
        raise ValueError("Invalid call replay")
    origin = value["origin"]
    if (
        not isinstance(origin, dict)
        or set(origin) != {"provider", "protocol", "endpoint", "connection", "model"}
        or not all(isinstance(item, str) for item in origin.values())
        or origin["protocol"] != "chat"
        or not origin["provider"]
        or not origin["model"]
        or not isinstance(value["call_id"], str)
        or not value["call_id"]
        or not isinstance(value["extra_content"], dict)
    ):
        raise ValueError("Invalid call replay provenance")
    return CallReplay(
        ReplayOrigin(
            origin["provider"],
            cast(HistoryProtocol, origin["protocol"]),
            origin["endpoint"],
            origin["connection"],
            origin["model"],
        ),
        value["call_id"],
        deepcopy(value["extra_content"]),
    )


def apply_call_replay(
    body: JsonObject, origin: ReplayOrigin, records: Iterable[CallReplay]
) -> JsonObject:
    """Restore metadata only after the actual Chat endpoint/account is known."""
    applicable = {
        record.call_id: record for record in records if origin.accepts(record.origin)
    }
    if not applicable:
        return body
    result = deepcopy(body)
    messages = result.get("messages")
    for message in messages if isinstance(messages, list) else ():
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        for call in calls if isinstance(calls, list) else ():
            if isinstance(call, dict) and isinstance(call.get("id"), str):
                record = applicable.get(call["id"])
                if record is not None:
                    call["extra_content"] = deepcopy(record.extra_content)
    return result
