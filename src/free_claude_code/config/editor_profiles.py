"""Validation and decoding for named FCC client model profiles."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from free_claude_code.config.reasoning import ReasoningPreference

_PROFILE_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_MODEL_REF = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./:+-]+$")
_PROFILE_LIMIT = 32


@dataclass(frozen=True, slots=True)
class EditorModelProfile:
    model: str
    reasoning_effort: ReasoningPreference


def decode_editor_model_profiles(value: object) -> dict[str, EditorModelProfile]:
    if isinstance(value, str):
        if len(value) > 65_536:
            raise ValueError("Editor model profiles exceed the 64 KiB limit.")
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("Editor model profiles must be valid JSON.") from error
    if not isinstance(value, Mapping):
        raise ValueError("Editor model profiles must be a JSON object.")
    if len(value) > _PROFILE_LIMIT:
        raise ValueError(f"At most {_PROFILE_LIMIT} editor profiles are supported.")

    profiles: dict[str, EditorModelProfile] = {}
    for name, raw_profile in value.items():
        if not isinstance(name, str) or not _PROFILE_NAME.fullmatch(name):
            raise ValueError("Editor profile names must be lowercase IDs.")
        if not isinstance(raw_profile, Mapping):
            raise ValueError(f"Editor profile {name!r} must be an object.")
        if set(raw_profile) - {"model", "reasoning_effort"}:
            raise ValueError(f"Editor profile {name!r} has unsupported fields.")
        model = raw_profile.get("model")
        if (
            not isinstance(model, str)
            or not model.strip()
            or not _MODEL_REF.fullmatch(model.strip())
        ):
            raise ValueError(
                f"Editor profile {name!r} model must use provider/model format."
            )
        raw_effort = raw_profile.get("reasoning_effort", "client")
        try:
            effort = ReasoningPreference(raw_effort)
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Editor profile {name!r} has an invalid reasoning_effort."
            ) from error
        if effort is ReasoningPreference.INHERIT:
            raise ValueError(
                f"Editor profile {name!r} reasoning_effort cannot be inherit."
            )
        profiles[name] = EditorModelProfile(model.strip(), effort)
    return profiles


def encode_editor_model_profiles(value: object) -> str:
    profiles = decode_editor_model_profiles(value)
    return json.dumps(
        {
            name: {
                "model": profile.model,
                "reasoning_effort": profile.reasoning_effort.value,
            }
            for name, profile in sorted(profiles.items())
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
