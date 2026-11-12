"""Contracts for one-time managed-config consolidation."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Never

import pytest

from free_claude_code.config import env_migrations
from free_claude_code.config.env_files import dotenv_values_from_file
from free_claude_code.config.env_migrations import (
    CONFIG_SCHEMA_VERSION,
    HUGGINGFACE_TOKEN_MIGRATION,
    OPENCODE_ZEN_MODEL_REF_MIGRATIONS,
    consolidate_managed_config,
    migrate_env_setting_in_text,
)
from free_claude_code.config.loader import ManagedConfigSnapshot, ManagedConfigStore
from free_claude_code.config.model_refs import ModelFallback, decode_model_fallbacks


@pytest.mark.parametrize(
    "schema",
    [
        "",
        "FCC_CONFIG_SCHEMA=1\n",
        "FCC_CONFIG_SCHEMA=2\n",
        "FCC_CONFIG_SCHEMA=3\n",
    ],
)
@pytest.mark.parametrize(
    "old",
    [
        "nvidia_nim/nvidia/nemotron-3-super-120b-a12b",
        "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
    ],
)
def test_nvidia_migration_persists_once_preserving_other_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, schema: str, old: str
) -> None:
    managed, _ = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    new = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
    _ = managed.write_text(
        schema + f"MODEL={old}\nMODEL_OPUS={old}\nMODEL_SONNET=groq/other\n"
        f"MODEL_FALLBACKS={old},groq/backup\nREASONING_OPUS=off\n"
        "NVIDIA_NIM_API_KEY=keep-secret\nUNKNOWN_PRIVATE=keep-unknown\n",
        encoding="utf-8",
    )
    store = ManagedConfigStore()
    store.initialize({})
    values = dotenv_values_from_file(managed)
    assert values["MODEL"] == values["MODEL_OPUS"] == new
    assert values["MODEL_SONNET"] == "groq/other"
    assert values["REASONING_OPUS"] == "off"
    assert decode_model_fallbacks(values["MODEL_FALLBACKS"]) == (
        ModelFallback(model=new),
        ModelFallback(model="groq/backup"),
    )
    assert (
        store.read({}).settings.providers["nvidia_nim"].api_keys[0].get_secret_value()
        == "keep-secret"
    )
    assert values["UNKNOWN_PRIVATE"] == "keep-unknown"
    before = managed.read_bytes(), managed.stat().st_mtime_ns
    store.initialize({})
    assert (managed.read_bytes(), managed.stat().st_mtime_ns) == before


def test_super_migration_imports_legacy_selection_without_editing_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    original = "MODEL=nvidia_nim/nvidia/nemotron-3-super-120b-a12b\nNVIDIA_NIM_API_KEY=keep-secret\n"
    _ = legacy.write_text(original, encoding="utf-8")
    _ = consolidate_managed_config({})
    assert (
        dotenv_values_from_file(managed)["MODEL"]
        == "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
    )
    assert legacy.read_text(encoding="utf-8") == original


def test_super_migration_atomic_write_failure_preserves_managed_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _ = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    original = (
        b"FCC_CONFIG_SCHEMA=2\nMODEL=nvidia_nim/nvidia/nemotron-3-super-120b-a12b\n"
    )
    _ = managed.write_bytes(original)

    def fail_replace(*args: object) -> Never:
        raise OSError("injected replace failure")

    monkeypatch.setattr(env_migrations.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        _ = consolidate_managed_config({})
    assert managed.read_bytes() == original
    assert list(managed.parent.glob("*.tmp")) == []


@pytest.mark.parametrize("schema", ["", "FCC_CONFIG_SCHEMA=1\n"])
def test_retired_models_repair_managed_config_once_preserving_unknowns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, schema: str
) -> None:
    managed, _ = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text(
        schema + "MODEL=github_models/old\nMODEL_OPUS=github_models/opus\n"
        "REASONING_OPUS=off\nMODEL_FALLBACKS=groq/a,github_models/old,deepseek/b\n"
        "GITHUB_MODELS_TOKEN=retired-secret\nGITHUB_MODELS_PROXY=http://user:password@proxy.test\n"
        "UNKNOWN_PRIVATE=unknown-secret\nCUSTOM=\n",
        encoding="utf-8",
    )
    assert consolidate_managed_config({}).changed
    values = dotenv_values_from_file(managed)
    assert "MODEL" not in values and "MODEL_OPUS" not in values
    assert decode_model_fallbacks(values["MODEL_FALLBACKS"]) == (
        ModelFallback(model="groq/a"),
        ModelFallback(model="deepseek/b"),
    )
    assert values["REASONING_OPUS"] == "off"
    assert values["GITHUB_MODELS_TOKEN"] == "retired-secret"
    assert values["GITHUB_MODELS_PROXY"] == "http://user:password@proxy.test"
    assert values["CUSTOM"] == ""
    preview = env_migrations.render_managed_config(values, mask_secrets=True)
    for secret in ("retired-secret", "password", "unknown-secret"):
        assert secret not in preview
    assert "GITHUB_MODELS_TOKEN=********" in preview
    assert "UNKNOWN_PRIVATE=********" in preview
    before = managed.read_bytes(), managed.stat().st_mtime_ns
    assert not consolidate_managed_config({}).changed
    assert (managed.read_bytes(), managed.stat().st_mtime_ns) == before


def test_retired_legacy_import_repairs_refs_without_importing_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    original = "MODEL=github_models/old\nGITHUB_MODELS_TOKEN=old-secret\nGITHUB_MODELS_PROXY=http://secret@proxy.test\n"
    _ = legacy.write_text(original, encoding="utf-8")
    _ = consolidate_managed_config({})
    values = dotenv_values_from_file(managed)
    assert {"MODEL", "GITHUB_MODELS_TOKEN", "GITHUB_MODELS_PROXY"}.isdisjoint(values)
    assert legacy.read_text(encoding="utf-8") == original


def test_retirement_atomic_write_failure_preserves_managed_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _ = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    original = b"FCC_CONFIG_SCHEMA=1\nMODEL=github_models/old\n"
    _ = managed.write_bytes(original)

    def fail_replace(*args: object) -> Never:
        raise OSError("injected replace failure")

    monkeypatch.setattr(env_migrations.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        _ = consolidate_managed_config({})
    assert managed.read_bytes() == original
    assert list(managed.parent.glob("*.tmp")) == []


def _paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    managed = tmp_path / ".fcc" / ".env"
    legacy = tmp_path / "legacy" / ".env"
    monkeypatch.setattr(env_migrations, "managed_env_path", lambda: managed)
    monkeypatch.setattr(env_migrations, "legacy_env_paths", lambda: (legacy,))
    monkeypatch.setattr(env_migrations, "verified_checkout_env_path", lambda: None)
    return managed, legacy


def test_pure_key_and_value_migrations_remain_available() -> None:
    migrated, changed = migrate_env_setting_in_text(
        "HF_TOKEN=legacy\n",
        HUGGINGFACE_TOKEN_MIGRATION,
    )
    assert changed is True
    assert migrated == "HUGGINGFACE_API_KEY=legacy\n"

    migration = next(
        item for item in OPENCODE_ZEN_MODEL_REF_MIGRATIONS if item.old_key == "MODEL"
    )
    migrated, changed = migrate_env_setting_in_text(
        "MODEL=opencode/model\n",
        migration,
    )
    assert changed is True
    assert migrated == "MODEL=opencode_zen/model\n"


def test_fresh_install_writes_only_schema_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)

    result = consolidate_managed_config({})

    assert result.changed is True
    assert dotenv_values_from_file(managed) == {
        "FCC_CONFIG_SCHEMA": CONFIG_SCHEMA_VERSION
    }


def test_legacy_file_imports_only_recognized_values_and_is_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    original = "MODEL=deepseek/legacy\nUNRELATED_SECRET=leave-me\nHF_TOKEN=hf\n"
    _ = legacy.write_text(original, encoding="utf-8")

    result = consolidate_managed_config({})
    values = dotenv_values_from_file(managed)

    assert result.imported_from == (legacy.resolve(),)
    assert values["MODEL"] == "deepseek/legacy"
    assert values["HUGGINGFACE_API_KEY"] == '["hf"]'
    assert values["PROXY_AUTH_ENABLED"] == "false"
    assert "UNRELATED_SECRET" not in values
    assert legacy.read_text(encoding="utf-8") == original


def test_existing_managed_state_does_not_merge_legacy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text("MODEL=groq/managed\n", encoding="utf-8")
    legacy.parent.mkdir(parents=True)
    _ = legacy.write_text("MODEL=deepseek/legacy\nGROQ_API_KEY=legacy-key\n")

    _ = consolidate_managed_config({})
    values = dotenv_values_from_file(managed)

    assert values["MODEL"] == "groq/managed"
    assert "GROQ_API_KEY" not in values


def test_verified_checkout_imports_only_when_managed_and_legacy_are_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)
    checkout = tmp_path / "checkout.env"
    original = "MODEL=deepseek/checkout\n"
    _ = checkout.write_text(original, encoding="utf-8")
    monkeypatch.setattr(env_migrations, "legacy_env_paths", lambda: ())
    monkeypatch.setattr(
        env_migrations,
        "verified_checkout_env_path",
        lambda: checkout,
    )

    result = consolidate_managed_config({})

    assert result.imported_from == (checkout.resolve(),)
    assert dotenv_values_from_file(managed)["MODEL"] == "deepseek/checkout"
    assert checkout.read_text(encoding="utf-8") == original


def test_canonical_setting_wins_and_retired_key_is_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    _ = legacy.write_text(
        "HF_TOKEN=old-token\nHUGGINGFACE_API_KEY=current-token\n",
        encoding="utf-8",
    )

    _ = consolidate_managed_config({})
    values = dotenv_values_from_file(managed)

    assert values["HUGGINGFACE_API_KEY"] == '["current-token"]'
    assert "HF_TOKEN" not in values


def test_explicit_file_overlays_once_and_then_becomes_inert(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    _ = legacy.write_text("MODEL=deepseek/base\nGROQ_API_KEY=base-key\n")
    explicit = tmp_path / "explicit.env"
    original = "MODEL=open_router/override\nGROQ_API_KEY=\n"
    _ = explicit.write_text(original, encoding="utf-8")

    _ = consolidate_managed_config({"FCC_ENV_FILE": str(explicit)})
    first = dotenv_values_from_file(managed)
    assert explicit.read_text(encoding="utf-8") == original
    _ = explicit.write_text("MODEL=groq/later\n", encoding="utf-8")
    result = consolidate_managed_config({"FCC_ENV_FILE": str(explicit)})

    assert first["MODEL"] == "open_router/override"
    assert "GROQ_API_KEY" not in first
    assert result.changed is False
    assert dotenv_values_from_file(managed)["MODEL"] == "open_router/override"
    assert explicit.read_text(encoding="utf-8") == "MODEL=groq/later\n"


def test_post_schema_invalid_explicit_path_is_never_dereferenced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text("FCC_CONFIG_SCHEMA=3\n", encoding="utf-8")

    result = consolidate_managed_config({"FCC_ENV_FILE": str(tmp_path / "missing.env")})

    assert result.changed is False


def test_pre_schema_invalid_explicit_path_fails_without_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)

    with pytest.raises(FileNotFoundError, match=r"missing\.env"):
        _ = consolidate_managed_config({"FCC_ENV_FILE": str(tmp_path / "missing.env")})

    assert not managed.exists()


def test_pre_schema_malformed_explicit_file_fails_without_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)
    explicit = tmp_path / "malformed.env"
    original = 'MODEL="unterminated\n'
    _ = explicit.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match=r"malformed\.env.*line 1"):
        _ = consolidate_managed_config({"FCC_ENV_FILE": str(explicit)})

    assert not managed.exists()
    assert explicit.read_text(encoding="utf-8") == original


def test_explicit_managed_path_is_deduplicated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)

    result = consolidate_managed_config({"FCC_ENV_FILE": str(managed)})

    assert result.imported_from == ()
    assert dotenv_values_from_file(managed) == {
        "FCC_CONFIG_SCHEMA": CONFIG_SCHEMA_VERSION
    }


@pytest.mark.parametrize(
    ("dotenv", "process", "enabled", "token"),
    [
        ("ANTHROPIC_AUTH_TOKEN=secret\n", {}, "true", "secret"),
        ("ANTHROPIC_AUTH_TOKEN=\n", {}, "false", None),
        ("", {"ANTHROPIC_AUTH_TOKEN": "process-secret"}, "false", None),
        ("", {}, "false", None),
        (
            "PROXY_AUTH_ENABLED=false\nANTHROPIC_AUTH_TOKEN=secret\n",
            {},
            "false",
            "secret",
        ),
    ],
)
def test_auth_state_is_materialized_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dotenv: str,
    process: dict[str, str],
    enabled: str,
    token: str | None,
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    _ = legacy.write_text(dotenv, encoding="utf-8")

    _ = consolidate_managed_config(process)
    values = dotenv_values_from_file(managed)

    assert values["PROXY_AUTH_ENABLED"] == enabled
    assert values.get("ANTHROPIC_AUTH_TOKEN") == token


def test_process_auth_flag_is_not_persisted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)

    _ = consolidate_managed_config({"PROXY_AUTH_ENABLED": "true"})

    assert "PROXY_AUTH_ENABLED" not in dotenv_values_from_file(managed)


def test_fresh_install_ignores_process_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _ = _paths(monkeypatch, tmp_path)
    process = {"ANTHROPIC_AUTH_TOKEN": "process-secret"}
    _ = consolidate_managed_config(process)
    values = dotenv_values_from_file(managed)
    assert "ANTHROPIC_AUTH_TOKEN" not in values
    assert "PROXY_AUTH_ENABLED" not in values
    settings = ManagedConfigStore().read(process).settings
    assert settings.proxy_auth_token == "freecc"
    assert settings.proxy_auth_enabled is False


def test_only_managed_schema_marker_is_trusted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    _ = legacy.write_text("FCC_CONFIG_SCHEMA=99\nMODEL=deepseek/imported\n")

    _ = consolidate_managed_config({"FCC_CONFIG_SCHEMA": "99"})

    values = dotenv_values_from_file(managed)
    assert values["FCC_CONFIG_SCHEMA"] == "3"
    assert values["MODEL"] == "deepseek/imported"


def test_unknown_managed_assignments_survive_canonicalization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text("MODEL=deepseek/model\nCUSTOM=\n", encoding="utf-8")

    _ = consolidate_managed_config({})

    values = dotenv_values_from_file(managed)
    assert values["CUSTOM"] == ""
    assert values["MODEL"] == "deepseek/model"


def test_repeated_migration_is_byte_for_byte_idempotent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    _ = legacy.write_text("MODEL=opencode/model\n", encoding="utf-8")

    _ = consolidate_managed_config({})
    first = managed.read_bytes()
    result = consolidate_managed_config({})

    assert result.changed is False
    assert managed.read_bytes() == first


def test_duplicate_recognized_assignments_collapse_to_last_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text(
        "MODEL=deepseek/first\nMODEL=groq/last\n",
        encoding="utf-8",
    )

    _ = consolidate_managed_config({})

    assert dotenv_values_from_file(managed)["MODEL"] == "groq/last"
    assert managed.read_text(encoding="utf-8").count("MODEL=") == 1


def test_concurrent_loaders_produce_one_valid_managed_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, legacy = _paths(monkeypatch, tmp_path)
    legacy.parent.mkdir(parents=True)
    _ = legacy.write_text("MODEL=deepseek/concurrent\n", encoding="utf-8")

    def initialize_and_read(_index: int) -> ManagedConfigSnapshot:
        store = ManagedConfigStore()
        store.initialize({})
        return store.read({})

    with ThreadPoolExecutor(max_workers=8) as executor:
        snapshots = list(executor.map(initialize_and_read, range(8)))

    assert {snapshot.settings.model for snapshot in snapshots} == {
        "deepseek/concurrent"
    }
    assert dotenv_values_from_file(managed)["FCC_CONFIG_SCHEMA"] == "3"
    assert list(managed.parent.glob("*.tmp")) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_managed_config_is_owner_only_on_posix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)

    _ = consolidate_managed_config({})

    assert managed.stat().st_mode & 0o777 == 0o600


def test_atomic_replace_failure_preserves_original(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    original = "MODEL=deepseek/original\n"
    _ = managed.write_text(original, encoding="utf-8")

    def fail_replace(_source: Path, _target: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        _ = consolidate_managed_config({})

    assert managed.read_text(encoding="utf-8") == original
    assert list(managed.parent.glob("*.tmp")) == []


@pytest.mark.parametrize(
    "schema", ["", "FCC_CONFIG_SCHEMA=1\n", "FCC_CONFIG_SCHEMA=2\n"]
)
def test_saved_all_interfaces_default_is_removed_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, schema: str
) -> None:
    # Older Admin versions saved every default, so this was rarely a choice.
    managed, _ = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text(
        schema + "HOST=0.0.0.0\nPORT=9000\nUNKNOWN_PRIVATE=kept\n", encoding="utf-8"
    )

    assert consolidate_managed_config({}).changed
    values = dotenv_values_from_file(managed)
    assert "HOST" not in values
    assert values["PORT"] == "9000"
    assert values["UNKNOWN_PRIVATE"] == "kept"

    # Choosing it again after the migration is respected.
    _ = env_migrations.atomic_write_managed_config(
        {**values, "HOST": "0.0.0.0"}, path=managed
    )
    assert not consolidate_managed_config({}).changed
    assert dotenv_values_from_file(managed)["HOST"] == "0.0.0.0"


@pytest.mark.parametrize("host", ["127.0.0.1", "192.168.1.20", "::"])
def test_chosen_host_survives_migration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str
) -> None:
    managed, _ = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text(f"FCC_CONFIG_SCHEMA=2\nHOST={host}\n", encoding="utf-8")

    _ = consolidate_managed_config({})

    assert dotenv_values_from_file(managed)["HOST"] == host


def test_newer_managed_schema_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    managed, _legacy = _paths(monkeypatch, tmp_path)
    managed.parent.mkdir(parents=True)
    _ = managed.write_text("FCC_CONFIG_SCHEMA=4\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported schema"):
        _ = consolidate_managed_config({})


def test_quote_env_value_round_trips_leading_single_quote() -> None:
    from free_claude_code.config.env_files import dotenv_values_from_text
    from free_claude_code.config.env_migrations import quote_env_value

    for value in ("'abc", "'quoted'", "foo'bar", r"c:\temp", ""):
        parsed = dotenv_values_from_text(f"KEY={quote_env_value(value)}\n")
        assert parsed["KEY"] == value


def test_quote_env_value_leaves_plain_tokens_unquoted() -> None:
    from free_claude_code.config.env_migrations import quote_env_value

    assert quote_env_value("abc123") == "abc123"
    assert quote_env_value("'abc").startswith('"')
