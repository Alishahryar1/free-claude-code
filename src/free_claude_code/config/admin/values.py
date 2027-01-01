"""Admin config value state and API response assembly."""

import json
from collections.abc import Mapping
from typing import cast

from free_claude_code.config.api_keys import encode_api_keys, normalize_api_keys
from free_claude_code.config.custom_providers import REASONING_FORMATS
from free_claude_code.config.loader import ConfigSource, ManagedConfigSnapshot
from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.settings import env_api_keys, env_setting
from free_claude_code.core.json_types import JsonObject, is_list_or_tuple
from free_claude_code.core.text import text_or

from .credentials import credential_projection
from .manifest import FIELDS, SECTIONS
from .specs import ConfigFieldSpec, ConfigOptionSpec
from .state import ConfigValueState, ValueState
from .status import provider_config_status

MASKED_SECRET = "********"
_CREDENTIAL_KEYS = frozenset(
    provider.credential_env
    for provider in PROVIDER_CATALOG.values()
    if provider.credential_env not in (None, "")
)


def normalize_for_env(value: object, *, key: str | None = None) -> str | None:
    """Normalize a submitted Admin value for sparse dotenv persistence."""

    if value is None:
        return None
    if key in _CREDENTIAL_KEYS and is_list_or_tuple(value):
        return encode_api_keys(normalize_api_keys(value))
    if key == "MODEL_FALLBACKS" and is_list_or_tuple(value):
        return (
            json.dumps(
                [
                    item.model_dump(mode="json")
                    if isinstance(item, ModelFallback)
                    else item
                    for item in value
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if len(value) > 0
            else None
        )
    if key == "MODEL_CONTEXT_OVERRIDES" and isinstance(value, Mapping):
        overrides = cast(Mapping[object, object], value)
        return (
            json.dumps(dict(overrides), ensure_ascii=False, separators=(",", ":"))
            if len(overrides) > 0
            else None
        )
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def display_value(field: ConfigFieldSpec, value: str | None) -> str | None:
    """Return the Admin UI display value for a canonical config value."""

    if field.secret and value is not None:
        return MASKED_SECRET
    return value


def is_locked_source(source: str | ConfigSource) -> bool:
    """Return whether process ownership makes an Admin field read-only."""

    return str(source) == ConfigSource.PROCESS.value


def load_value_state(snapshot: ManagedConfigSnapshot) -> ValueState:
    """Load effective Admin values from the canonical Settings resolver."""

    managed = snapshot.managed
    state: ValueState = {}
    for field in FIELDS:
        if field.settings_backed:
            setting = env_setting(snapshot.settings, field.key)
            value = normalize_for_env(setting, key=field.key)
            source = snapshot.sources[field.key].value
        elif field.key in snapshot.process:
            value = text_or(snapshot.process[field.key].strip(), None)
            source = ConfigSource.PROCESS.value
        elif field.key in managed:
            value = text_or(managed[field.key].strip(), None)
            source = ConfigSource.MANAGED.value
        else:
            value = field.resolved_default()
            source = ConfigSource.DEFAULT.value
        state[field.key] = ConfigValueState(value=value, source=source)
    return state


def load_config_response(
    snapshot: ManagedConfigSnapshot, *, revision_key: bytes
) -> JsonObject:
    """Return manifest and current config values for the Admin UI."""

    state = load_value_state(snapshot)
    fields: list[JsonObject] = []
    for field in FIELDS:
        entry = state[field.key]
        source = entry.source
        raw_value = entry.value
        value = display_value(field, raw_value)
        if field.field_type == "api_key_list":
            value = credential_projection(
                field.key,
                env_api_keys(snapshot.settings, field.key),
                source,
                revision_key,
            )
        fields.append(
            {
                "key": field.key,
                "label": field.label,
                "section": field.section_id,
                "type": field.field_type,
                "value": value,
                "configured": raw_value is not None,
                "source": source,
                "locked": is_locked_source(source),
                "nullable": field.nullable,
                "secret": field.secret,
                "advanced": field.advanced,
                "restart_required": field.restart_required,
                "session_sensitive": field.session_sensitive,
                "options": [
                    (
                        {"value": option.value, "label": option.label}
                        if isinstance(option, ConfigOptionSpec)
                        else {"value": option, "label": option}
                    )
                    for option in field.options
                ],
                "description": field.description,
            }
        )

    return {
        "sections": [
            {
                "id": section.section_id,
                "label": section.label,
                "description": section.description,
                "advanced": section.advanced,
            }
            for section in SECTIONS
        ],
        "fields": fields,
        "paths": {"managed": str(snapshot.path)},
        "provider_status": provider_config_status(state),
        "custom_providers": [
            item.model_dump(mode="json")
            | {
                "api_keys": credential_projection(
                    "custom:" + item.provider_id,
                    item.api_keys,
                    snapshot.sources["FCC_CUSTOM_PROVIDERS"].value,
                    revision_key,
                )
            }
            for item in snapshot.settings.custom_providers
        ],
        "custom_providers_locked": snapshot.sources["FCC_CUSTOM_PROVIDERS"]
        == ConfigSource.PROCESS,
        "custom_reasoning_formats": {
            key: list(values) for key, values in REASONING_FORMATS.items()
        },
    }
