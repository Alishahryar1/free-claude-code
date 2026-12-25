import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import pytest

from free_claude_code.config.admin.custom_providers import CustomProviderMutation
from free_claude_code.config.admin.persistence import (
    PreparedAdminUpdate,
    prepare_admin_update,
)
from free_claude_code.config.admin.values import load_config_response
from free_claude_code.config.custom_providers import CUSTOM_PROVIDERS_ENV
from free_claude_code.config.loader import (
    ManagedConfigSnapshot,
    compose_settings_snapshot,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.runtime.diagnostics import settings_report
from tests.config.credential_support import credential_edit
from tests.wire_payload import object_payload


def snapshot(
    values: Mapping[str, str] | None = None, process: dict[str, str] | None = None
) -> ManagedConfigSnapshot:
    values, process = (
        values if values is not None else {},
        process if process is not None else {},
    )
    result = compose_settings_snapshot(values, process)
    return ManagedConfigSnapshot(
        result.settings, result.sources, values, process, Path("unused.env")
    )


def mutate(
    state: ManagedConfigSnapshot,
    action: Literal["create", "delete", "update"],
    provider_id: str | None = None,
    values: JsonObject | None = None,
    routes: dict[str, str | None] | None = None,
) -> PreparedAdminUpdate:
    values = dict(values) if values is not None else {}
    if "api_key" in values:
        public = load_config_response(state, revision_key=b"test-revision-key")
        rows = public["custom_providers"]
        assert isinstance(rows, list)
        existing = next(
            (
                item
                for item in rows
                if isinstance(item, dict) and item["provider_id"] == provider_id
            ),
            None,
        )
        projection = (
            existing["api_keys"]
            if (existing is not None and len(existing) > 0)
            else {"revision": None, "entries": []}
        )
        values["api_keys"] = credential_edit(
            object_payload(projection), values.pop("api_key")
        )
    return prepare_admin_update(
        routes if routes is not None else {},
        state,
        state.settings,
        CustomProviderMutation(
            action=action,
            provider_id=provider_id,
            values=values if values is not None else {},
        ),
        revision_key=b"test-revision-key",
    )


def created() -> tuple[ManagedConfigSnapshot, str]:
    original = snapshot()
    result = mutate(
        original,
        "create",
        values={
            "display_name": "Gateway",
            "base_url": "https://example.org/private/path",
            "api_key": "private-api-key",
            "model_ids": ["one"],
        },
    )
    assert result.valid and result.custom_provider_id is not None
    return snapshot(result.target_values), result.custom_provider_id


def test_mutations_preserve_other_providers_secrets_and_routing_identity() -> None:
    state, first = created()
    second = mutate(
        state,
        "create",
        values={"display_name": "Second", "base_url": "http://localhost:9999/api"},
    )
    state = snapshot(second.target_values)
    edited = mutate(
        state, "update", first, {"display_name": "Renamed", "api_key": "********"}
    )
    assert edited.valid and edited.settings is not None
    assert len(edited.settings.custom_providers) == 2
    original = edited.settings.custom_provider(first)
    assert original is not None
    assert original.display_name == "Renamed"
    assert original.api_keys[0].get_secret_value() == "private-api-key"
    cleared = mutate(snapshot(edited.target_values), "update", first, {"api_key": None})
    assert cleared.settings is not None
    updated = cleared.settings.custom_provider(first)
    assert updated is not None
    assert updated.api_keys == ()


def test_deletion_requires_reassignment_and_is_idempotent() -> None:
    state, provider_id = created()
    selected = snapshot({**state.managed, "MODEL": f"{provider_id}/one"})
    rejected = mutate(selected, "delete", provider_id)
    assert not rejected.valid and "MODEL" in str(rejected.errors)
    removed = mutate(
        selected, "delete", provider_id, routes={"MODEL": state.settings.model}
    )
    assert removed.valid and removed.settings is not None
    assert removed.settings.custom_providers == ()
    assert mutate(snapshot(removed.target_values), "delete", provider_id).valid
    assert not mutate(
        snapshot(removed.target_values),
        "update",
        provider_id,
        {"display_name": "stale"},
    ).valid


@pytest.mark.parametrize("process_owned", [False, True])
def test_deletion_recognizes_structured_fallback_references(
    process_owned: bool,
) -> None:
    state, provider_id = created()
    entries = [{"model": f"{provider_id}/one", "reasoning": "low"}]
    value = json.dumps(entries)
    selected = snapshot(
        {**state.managed, **({} if process_owned else {"MODEL_FALLBACKS": value})},
        {"MODEL_FALLBACKS": value} if process_owned else {},
    )
    rejected = mutate(selected, "delete", provider_id)
    assert not rejected.valid and "MODEL_FALLBACKS" in str(rejected.errors)
    if not process_owned:
        reassigned = mutate(
            selected, "delete", provider_id, routes={"MODEL_FALLBACKS": None}
        )
        assert reassigned.valid and reassigned.settings is not None
        assert reassigned.settings.custom_providers == ()


def test_invalid_duplicate_or_locked_mutation_does_not_expose_keys() -> None:
    state, provider_id = created()
    duplicate = mutate(
        state,
        "create",
        values={"display_name": "GATEWAY", "base_url": "http://localhost"},
    )
    assert not duplicate.valid
    invalid = mutate(
        state,
        "update",
        provider_id,
        {"base_url": "https://user:private-api-key@example.org"},
    )
    assert not invalid.valid
    assert "private-api-key" not in json.dumps(invalid.applied_response())
    locked = snapshot(
        state.managed, {CUSTOM_PROVIDERS_ENV: state.managed[CUSTOM_PROVIDERS_ENV]}
    )
    assert not mutate(locked, "delete", provider_id).valid
    public = load_config_response(state, revision_key=b"test-revision-key")
    rows = public["custom_providers"]
    assert isinstance(rows, list) and isinstance(rows[0], dict)
    projection = rows[0]["api_keys"]
    assert isinstance(projection, dict)
    assert projection["entries"] == [{"reference": 0}]
    assert "private-api-key" not in json.dumps(public)
    doctor = json.dumps(settings_report(state.settings, {}))
    assert (
        "Gateway" in doctor
        and "private-api-key" not in doctor
        and "/private/path" not in doctor
    )
