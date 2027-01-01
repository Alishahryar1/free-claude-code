"""Contracts for pure Settings and canonical source composition."""

import json
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import SecretStr, ValidationError

from free_claude_code.application.routing import ModelRouter
from free_claude_code.config import loader
from free_claude_code.config.constants import (
    DEFAULT_MODEL,
)
from free_claude_code.config.env_files import dotenv_values_from_file
from free_claude_code.config.loader import (
    ConfigSource,
    ManagedConfigStore,
    clear_settings_cache,
    compose_settings_snapshot,
    get_settings,
    settings_from_env,
)
from free_claude_code.config.model_refs import (
    ModelFallback,
    configured_chat_model_refs,
    normalize_retired_model_settings,
    parse_model_name,
    parse_provider_type,
)
from free_claude_code.config.paths import (
    managed_env_path,
    messaging_state_dir_path,
    server_log_path,
)
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings, env_setting
from tests.assertions import assert_frozen_field

_SUPER_REF = "nvidia_nim/nvidia/nemotron-3-super-120b-a12b"
_ULTRA_REF = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
_REPLACEMENT_REF = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"


def test_default_claude_aliases_use_hosted_nvidia_model() -> None:
    settings = compose_settings_snapshot({}, {}).settings
    router = ModelRouter(settings)
    for tier in ("fable", "opus", "sonnet", "haiku"):
        assert (
            router.resolve(f"claude-{tier}-test").primary.provider_model_ref
            == _REPLACEMENT_REF
        )


@pytest.mark.parametrize("retired", [_SUPER_REF, _ULTRA_REF])
@pytest.mark.parametrize("source", [ConfigSource.MANAGED, ConfigSource.PROCESS])
@pytest.mark.parametrize(
    "key", ["MODEL", "MODEL_FABLE", "MODEL_OPUS", "MODEL_SONNET", "MODEL_HAIKU"]
)
def test_nvidia_migration_preserves_explicit_selection_and_source(
    source: ConfigSource, key: str, retired: str
) -> None:
    values = {
        key: f" {retired} ",
        "REASONING_POLICY": "high",
        "REASONING_OPUS": "off",
    }
    managed = {"MODEL": "groq/default", key: "groq/managed"}
    process = {}
    if source is ConfigSource.MANAGED:
        managed.update(values)
    else:
        process.update(values)
    before = managed.copy(), process.copy()
    snapshot = compose_settings_snapshot(managed, process)
    assert getattr(snapshot.settings, key.lower()) == _REPLACEMENT_REF
    assert snapshot.sources[key] is source
    assert snapshot.settings.reasoning_policy is ReasoningPreference.HIGH
    assert snapshot.settings.reasoning_opus is ReasoningPreference.OFF
    if key != "MODEL":
        assert snapshot.settings.model == "groq/default"
    assert (managed, process) == before


@pytest.mark.parametrize("source", [ConfigSource.MANAGED, ConfigSource.PROCESS])
@pytest.mark.parametrize("super_first", [True, False])
def test_super_fallback_migration_preserves_order_reasoning_and_distinct_keys(
    source: ConfigSource, super_first: bool
) -> None:
    first, second = (
        (_SUPER_REF, _REPLACEMENT_REF)
        if super_first
        else (_REPLACEMENT_REF, _SUPER_REF)
    )
    values = {
        "MODEL": _SUPER_REF,
        "NVIDIA_NIM_API_KEY": '["key-one", "key-two"]',
        "MODEL_FALLBACKS": json.dumps(
            [
                {"model": first, "reasoning": "low"},
                {"model": second, "reasoning": "high"},
                {"model": _SUPER_REF, "reasoning": "off", "api_key_number": 2},
                {"model": "groq/backup", "reasoning": "medium"},
            ]
        ),
    }
    snapshot = compose_settings_snapshot(
        values if source is ConfigSource.MANAGED else {},
        values if source is ConfigSource.PROCESS else {},
    )
    assert snapshot.settings.model_fallbacks == (
        ModelFallback(model=_REPLACEMENT_REF, reasoning=ReasoningPreference.LOW),
        ModelFallback(
            model=_REPLACEMENT_REF, reasoning=ReasoningPreference.OFF, api_key_number=2
        ),
        ModelFallback(model="groq/backup", reasoning=ReasoningPreference.MEDIUM),
    )
    assert snapshot.sources["MODEL_FALLBACKS"] is source
    route = ModelRouter(snapshot.settings).resolve("claude-opus-test")
    assert [
        (entry.target.provider_model_ref, entry.target.api_key_number)
        for entry in route.fallbacks
    ] == [
        (_REPLACEMENT_REF, 2),
        ("groq/backup", 1),
    ]


def test_super_and_ultra_fallbacks_merge_into_one_replacement() -> None:
    fallbacks = f"{_ULTRA_REF},{_SUPER_REF},groq/backup"
    settings = compose_settings_snapshot({"MODEL_FALLBACKS": fallbacks}, {}).settings
    assert settings.model_fallbacks == (
        ModelFallback(model=_REPLACEMENT_REF),
        ModelFallback(model="groq/backup"),
    )


@pytest.mark.parametrize(
    "refs",
    [
        [_SUPER_REF, _SUPER_REF, _REPLACEMENT_REF],
        [_SUPER_REF, _REPLACEMENT_REF, _REPLACEMENT_REF],
        [_SUPER_REF, "groq/backup", "groq/backup"],
    ],
)
def test_super_migration_does_not_hide_preexisting_fallback_duplicates(
    refs: list[str],
) -> None:
    with pytest.raises(ValidationError, match="duplicate model/key pairs"):
        _ = compose_settings_snapshot({"MODEL_FALLBACKS": json.dumps(refs)}, {})


@pytest.mark.parametrize(
    "fallbacks",
    [
        f"{_SUPER_REF},",
        "[invalid",
        '[{"model":"groq/a","api_key_number":0}]',
        '[{"model":"groq/a","reasoning":"invalid"}]',
    ],
)
def test_super_migration_keeps_invalid_settings_invalid(fallbacks: str) -> None:
    with pytest.raises(ValidationError):
        _ = compose_settings_snapshot(
            {"MODEL": _SUPER_REF, "MODEL_FALLBACKS": fallbacks}, {}
        )


def test_model_repairs_leave_unaffected_fallback_text_unchanged() -> None:
    values = {
        "MODEL_FALLBACKS": '[{"model":"groq/backup","reasoning":"inherit","api_key_number":1}]',
        "UNKNOWN": "keep",
    }
    assert (
        normalize_retired_model_settings(values, preserve_empty_overrides=False)
        == values
    )


@pytest.mark.parametrize(
    "model",
    [
        "open_router/nvidia/nemotron-3-super-120b-a12b",
        "custom_00000000000000000000000000000000/nvidia/nemotron-3-super-120b-a12b",
        _SUPER_REF + "-successor",
        "open_router/nvidia/nemotron-3-ultra-550b-a55b",
        _ULTRA_REF + "-successor",
    ],
)
def test_super_migration_leaves_other_endpoints_unchanged(model: str) -> None:
    values = {
        "MODEL": model,
        "MODEL_OPUS": model,
        "MODEL_FALLBACKS": json.dumps(
            [{"model": model, "reasoning": "inherit", "api_key_number": 1}],
            separators=(",", ":"),
        ),
    }
    assert (
        normalize_retired_model_settings(values, preserve_empty_overrides=False)
        == values
    )


def test_builtin_effort_is_from_client_with_inherited_tier_efforts() -> None:
    snapshot = compose_settings_snapshot({}, {})
    settings = snapshot.settings
    assert settings.reasoning_policy is ReasoningPreference.CLIENT
    assert snapshot.sources["REASONING_POLICY"] is ConfigSource.DEFAULT
    router = ModelRouter(settings)
    for tier in ("fable", "opus", "sonnet", "haiku"):
        assert getattr(settings, f"model_{tier}") is None
        assert getattr(settings, f"reasoning_{tier}") is ReasoningPreference.INHERIT
        route = router.resolve(f"claude-{tier}-test")
        assert route.primary.provider_model_ref == settings.model
        assert route.reasoning_preference is ReasoningPreference.CLIENT


@pytest.mark.parametrize("source", [ConfigSource.MANAGED, ConfigSource.PROCESS])
@pytest.mark.parametrize("effort", ["client", "off", "medium", "high"])
def test_explicit_default_effort_is_retained(source: ConfigSource, effort: str) -> None:
    values = {"REASONING_POLICY": effort}
    snapshot = compose_settings_snapshot(
        values if source is ConfigSource.MANAGED else {},
        values if source is ConfigSource.PROCESS else {},
    )
    assert snapshot.settings.reasoning_policy is ReasoningPreference(effort)
    assert snapshot.sources["REASONING_POLICY"] is source


@pytest.mark.parametrize("source", [ConfigSource.MANAGED, ConfigSource.PROCESS])
@pytest.mark.parametrize("tier", ["FABLE", "OPUS", "SONNET", "HAIKU"])
def test_retirement_normalizes_sources_without_resurrecting_overrides(
    source: ConfigSource, tier: str
) -> None:
    retired = {
        "MODEL": "github_models/openai/old",
        f"MODEL_{tier}": "github_models/vendor/opus",
        "MODEL_FALLBACKS": "github_models/old",
        f"REASONING_{tier}": "off",
    }
    managed = {
        "MODEL": "groq/managed",
        f"MODEL_{tier}": "groq/tier",
        "MODEL_FALLBACKS": "groq/backup",
    }
    snapshot = compose_settings_snapshot(
        retired if source is ConfigSource.MANAGED else managed,
        retired if source is ConfigSource.PROCESS else {},
    )
    assert snapshot.settings.model == DEFAULT_MODEL
    assert getattr(snapshot.settings, f"model_{tier.lower()}") is None
    assert (
        getattr(snapshot.settings, f"reasoning_{tier.lower()}")
        is ReasoningPreference.OFF
    )
    assert snapshot.settings.model_fallbacks is None
    expected = (
        ConfigSource.PROCESS if source is ConfigSource.PROCESS else ConfigSource.DEFAULT
    )
    assert snapshot.sources["MODEL"] is expected
    assert snapshot.sources[f"MODEL_{tier}"] is expected
    assert snapshot.sources["MODEL_FALLBACKS"] is expected
    assert retired["MODEL"] == "github_models/openai/old"


def test_retirement_preserves_effective_default_order_and_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setenv("MODEL_OPUS", "github_models/opus")
    snapshot = compose_settings_snapshot(
        {
            "MODEL": "groq/default",
            "MODEL_OPUS": "groq/managed-tier",
            "MODEL_FALLBACKS": "groq/first, github_models/old, deepseek/last",
        },
        dict(loader.os.environ),
    )
    assert snapshot.settings.model == "groq/default"
    assert snapshot.settings.model_opus is None
    assert snapshot.sources["MODEL_OPUS"] is ConfigSource.PROCESS
    assert snapshot.settings.model_fallbacks == (
        ModelFallback(model="groq/first"),
        ModelFallback(model="deepseek/last"),
    )
    assert loader.os.environ["MODEL_OPUS"] == "github_models/opus"


@pytest.mark.parametrize(
    "values",
    [
        {"MODEL": "github_models/"},
        {"MODEL": "other/unknown"},
        {"MODEL_FALLBACKS": "github_models/old,groq/a,groq/a"},
        {"MODEL_FALLBACKS": "github_models/old,,groq/a"},
        {"MODEL_FALLBACKS": "github_models/old,"},
        {"MODEL_FALLBACKS": ",github_models/old"},
        {"MODEL_FALLBACKS": "github_models/old, "},
        {"MODEL_FALLBACKS": "github_models/old,github_models/"},
    ],
)
def test_retirement_does_not_hide_invalid_configuration(
    values: Mapping[str, str],
) -> None:
    with pytest.raises(ValidationError):
        _ = compose_settings_snapshot(values, {})


def test_direct_settings_still_reject_retired_provider() -> None:
    with pytest.raises(ValidationError):
        _ = Settings(MODEL="github_models/openai/old")


@pytest.mark.parametrize("value", ["0.01", "0", "invalid"])
@pytest.mark.parametrize("source", ["managed", "process"])
def test_retired_progress_timeout_is_ignored(value: str, source: str) -> None:
    managed = {"HTTP_READ_TIMEOUT": "120"}
    process = {"HTTP_CONNECT_TIMEOUT": "30"}
    (managed if source == "managed" else process)["PROVIDER_PROGRESS_TIMEOUT"] = value
    snapshot = compose_settings_snapshot(managed, process)

    assert "provider_progress_timeout" not in snapshot.settings.model_dump()
    assert snapshot.settings.http_read_timeout == 120
    assert snapshot.settings.http_connect_timeout == 30
    assert snapshot.sources["HTTP_READ_TIMEOUT"] is ConfigSource.MANAGED
    assert snapshot.sources["HTTP_CONNECT_TIMEOUT"] is ConfigSource.PROCESS


def test_settings_defaults_are_valid_and_nonempty() -> None:
    settings = Settings()

    assert settings.host == "127.0.0.1"
    assert settings.provider_rate_limit == 1
    assert settings.provider_rate_window == 2
    assert settings.provider_max_concurrency == 2
    assert settings.provider_max_attempts == 5
    assert settings.http_read_timeout == 120.0
    assert settings.http_write_timeout == 30.0
    assert settings.http_connect_timeout == 30.0
    assert settings.voice_note_enabled is True
    assert settings.whisper_device == "cpu"
    assert settings.whisper_model == "base"
    assert settings.enable_web_server_tools is True
    assert settings.proxy_auth_enabled is False
    assert settings.proxy_auth_token == "freecc"
    fields: list[tuple[str, object]] = list(settings)
    assert [
        name for name, value in fields if isinstance(value, str) and value == ""
    ] == []
    assert [
        name
        for name, field in Settings.model_fields.items()
        if field.get_default(call_default_factory=True) == ""
    ] == []


def test_every_external_setting_has_one_explicit_alias() -> None:
    aliases = [
        field.validation_alias
        for name, field in Settings.model_fields.items()
        if name != "providers"
    ]
    assert all(isinstance(alias, str) for alias in aliases)
    assert len(aliases) == len(set(aliases))


def test_direct_settings_construction_performs_no_environment_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODEL", "deepseek/process-model")
    monkeypatch.setenv("PROVIDER_RATE_LIMIT", "99")

    settings = Settings()

    assert settings.model.startswith("nvidia_nim/")
    assert settings.provider_rate_limit == 1


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("MODEL", "deepseek/deepseek-chat", "deepseek/deepseek-chat"),
        ("PROVIDER_RATE_LIMIT", "20", 20),
        ("HTTP_READ_TIMEOUT", "600", 600.0),
        ("FCC_OPEN_BROWSER", "false", False),
        ("REASONING_POLICY", "off", ReasoningPreference.OFF),
        ("GROQ_API_KEY", " secret ", (SecretStr("secret"),)),
        ("OPENROUTER_PROXY", " http://proxy ", "http://proxy"),
    ],
)
def test_process_values_are_parsed_at_the_loader_boundary(
    key: str,
    value: str,
    expected: object,
) -> None:
    snapshot = compose_settings_snapshot({}, {key: value})

    assert env_setting(snapshot.settings, key) == expected
    assert snapshot.sources[key] is ConfigSource.PROCESS


@pytest.mark.parametrize(
    "key",
    [
        "GROQ_API_KEY",
        "OPENROUTER_PROXY",
        "MODEL_OPUS",
        "TELEGRAM_BOT_TOKEN",
        "ALLOWED_DIR",
    ],
)
def test_optional_blank_process_values_normalize_to_none(key: str) -> None:
    snapshot = compose_settings_snapshot({}, {key: "  "})

    assert env_setting(snapshot.settings, key) == (
        () if key == "GROQ_API_KEY" else None
    )


def test_blank_required_process_value_is_rejected() -> None:
    with pytest.raises(ValidationError, match="MODEL"):
        _ = compose_settings_snapshot({}, {"MODEL": " "})


@pytest.mark.parametrize("process_token", ["", "  ", "terminal-token"])
def test_process_auth_token_cannot_override_retained_default(
    process_token: str,
) -> None:
    snapshot = compose_settings_snapshot({}, {"ANTHROPIC_AUTH_TOKEN": process_token})

    assert snapshot.settings.proxy_auth_token == "freecc"
    assert snapshot.sources["ANTHROPIC_AUTH_TOKEN"] is ConfigSource.DEFAULT


@pytest.mark.parametrize("enabled", ["true", "false"])
def test_auth_checkbox_does_not_change_retained_token(enabled: str) -> None:
    snapshot = compose_settings_snapshot(
        {"PROXY_AUTH_ENABLED": enabled, "ANTHROPIC_AUTH_TOKEN": "managed-token"},
        {"ANTHROPIC_AUTH_TOKEN": "terminal-token"},
    )
    assert snapshot.settings.proxy_auth_enabled is (enabled == "true")
    assert snapshot.settings.proxy_auth_token == "managed-token"


def test_process_precedence_and_managed_token_exception() -> None:
    snapshot = compose_settings_snapshot(
        {
            "MODEL": "deepseek/managed",
            "ANTHROPIC_AUTH_TOKEN": "managed-token",
        },
        {
            "MODEL": "groq/process",
            "ANTHROPIC_AUTH_TOKEN": "stale-process-token",
        },
    )

    assert snapshot.settings.model == "groq/process"
    assert snapshot.sources["MODEL"] is ConfigSource.PROCESS
    assert snapshot.settings.proxy_auth_token == "managed-token"
    assert snapshot.sources["ANTHROPIC_AUTH_TOKEN"] is ConfigSource.MANAGED


def test_get_settings_is_cached_and_creates_managed_schema() -> None:
    clear_settings_cache()

    first = get_settings()
    second = get_settings()

    assert first is second


def _write_managed_config(text: str) -> Path:
    path = managed_env_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text, encoding="utf-8")
    return path


def test_repair_invalid_managed_provider_proxies_removes_all_eligible_values() -> None:
    invalid_openai = "invalid://user:leaked-secret@proxy.example:8080"
    managed = _write_managed_config(
        "\n".join(
            (
                "FCC_CONFIG_SCHEMA=3",
                "MODEL=nvidia_nim/test-model",
                "OPENROUTER_PROXY=http://proxy.example:notaport",
                "GROQ_PROXY=https://proxy.example:8443",
                f"OPENAI_PROXY={invalid_openai}",
                "PRESERVE_UNKNOWN=present",
                "",
            )
        )
    )

    removed = ManagedConfigStore().repair_invalid_provider_proxies({})

    values = dotenv_values_from_file(managed)
    assert removed == ("OPENROUTER_PROXY", "OPENAI_PROXY")
    assert "OPENROUTER_PROXY" not in values
    assert "OPENAI_PROXY" not in values
    assert values["GROQ_PROXY"] == "https://proxy.example:8443"
    assert values["MODEL"] == "nvidia_nim/test-model"
    assert values["PRESERVE_UNKNOWN"] == "present"
    assert list(managed.parent.glob(f".{managed.name}.*.tmp")) == []


def test_repair_valid_managed_provider_proxy_leaves_file_unchanged() -> None:
    managed = _write_managed_config(
        "# Keep this exact text on a no-op.\n"
        "FCC_CONFIG_SCHEMA=3\n"
        "OPENAI_PROXY=https://proxy.example:8443\n"
    )
    baseline = managed.read_bytes()

    assert ManagedConfigStore().repair_invalid_provider_proxies({}) == ()
    assert managed.read_bytes() == baseline


def test_repair_without_managed_file_is_a_noop() -> None:
    managed = managed_env_path()

    assert ManagedConfigStore().repair_invalid_provider_proxies({}) == ()
    assert not managed.exists()


@pytest.mark.parametrize("process_value", ("", "invalid://process-proxy"))
def test_repair_preserves_process_owned_managed_proxy(
    process_value: str,
) -> None:
    invalid_openai = "invalid://managed-proxy"
    managed = _write_managed_config(
        "FCC_CONFIG_SCHEMA=3\n"
        f"OPENAI_PROXY={invalid_openai}\n"
        "OPENROUTER_PROXY=invalid://unshadowed\n"
    )
    process = {"OPENAI_PROXY": process_value, "KEEP_PROCESS": "unchanged"}
    baseline_process = dict(process)

    assert ManagedConfigStore().repair_invalid_provider_proxies(process) == (
        "OPENROUTER_PROXY",
    )

    values = dotenv_values_from_file(managed)
    assert values["OPENAI_PROXY"] == invalid_openai
    assert "OPENROUTER_PROXY" not in values
    assert process == baseline_process


def test_repair_propagates_atomic_write_failure_without_changing_source() -> None:
    managed = _write_managed_config(
        "FCC_CONFIG_SCHEMA=3\nOPENAI_PROXY=invalid://managed-proxy\n"
    )
    baseline = managed.read_bytes()

    with (
        patch.object(
            loader,
            "atomic_write_managed_config",
            side_effect=OSError("disk full"),
        ),
        pytest.raises(OSError, match="disk full"),
    ):
        _ = ManagedConfigStore().repair_invalid_provider_proxies({})

    assert managed.read_bytes() == baseline


def test_repair_is_idempotent_and_writes_only_once() -> None:
    managed = _write_managed_config(
        "FCC_CONFIG_SCHEMA=3\nOPENAI_PROXY=invalid://managed-proxy\n"
    )

    with patch.object(
        loader,
        "atomic_write_managed_config",
        wraps=loader.atomic_write_managed_config,
    ) as writer:
        assert ManagedConfigStore().repair_invalid_provider_proxies({}) == (
            "OPENAI_PROXY",
        )
        repaired = managed.read_bytes()
        assert ManagedConfigStore().repair_invalid_provider_proxies({}) == ()

    assert writer.call_count == 1
    assert managed.read_bytes() == repaired


def test_repair_propagates_malformed_managed_config() -> None:
    managed = _write_managed_config('FCC_CONFIG_SCHEMA=3\nOPENAI_PROXY="unterminated\n')
    baseline = managed.read_bytes()

    with pytest.raises(ValueError, match="Could not parse configuration file"):
        _ = ManagedConfigStore().repair_invalid_provider_proxies({})

    assert managed.read_bytes() == baseline


def test_repair_propagates_config_lock_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    managed = _write_managed_config(
        "FCC_CONFIG_SCHEMA=3\nOPENAI_PROXY=invalid://managed-proxy\n"
    )
    baseline = managed.read_bytes()

    class UnavailableLock:
        def __init__(self, _path: Path) -> None:
            pass

        def acquire(self, *, wait: bool, timeout: float) -> bool:
            assert wait is True
            assert timeout == 10.0
            return False

    monkeypatch.setattr(loader, "InterprocessFileLock", UnavailableLock)

    with pytest.raises(TimeoutError, match="Could not acquire managed-config lock"):
        _ = ManagedConfigStore().repair_invalid_provider_proxies({})

    assert managed.read_bytes() == baseline


def test_optional_strings_share_one_normalization_rule() -> None:
    settings = settings_from_env(
        {
            "GROQ_API_KEY": "  key  ",
            "OPENROUTER_PROXY": " ",
            "MODEL_OPUS": "",
            "ALLOWED_DIR": None,
        }
    )

    assert settings.providers["groq"].api_keys == (SecretStr("key"),)
    assert settings.providers["open_router"].proxy is None
    assert settings.model_opus is None
    assert settings.allowed_dir is None


@pytest.mark.parametrize("value", [None, "", "   ", (), []])
def test_model_fallbacks_empty_values_disable_fallback(value: object) -> None:
    settings = Settings.model_validate({"MODEL_FALLBACKS": value})

    assert settings.model_fallbacks is None


@pytest.mark.parametrize(
    "value",
    [
        "open_router/vendor/model-a, groq/vendor/model-b ",
        ("open_router/vendor/model-a", " groq/vendor/model-b "),
        ["open_router/vendor/model-a", "groq/vendor/model-b"],
    ],
)
def test_model_fallbacks_preserve_order_and_trim_members(value: object) -> None:
    settings = Settings.model_validate({"MODEL_FALLBACKS": value})

    assert settings.model_fallbacks == (
        ModelFallback(model="open_router/vendor/model-a"),
        ModelFallback(model="groq/vendor/model-b"),
    )


@pytest.mark.parametrize(
    "value",
    [
        "open_router/vendor/model-a,,groq/vendor/model-b",
        "open_router/vendor/model-a,open_router/vendor/model-a",
    ],
)
def test_model_fallbacks_reject_blank_and_duplicate_members(value: str) -> None:
    with pytest.raises(ValidationError):
        _ = Settings.model_validate({"MODEL_FALLBACKS": value})


@pytest.mark.parametrize(
    "field",
    ["MODEL", "HOST", "WHISPER_MODEL", "LOG_LEVEL", "ANTHROPIC_AUTH_TOKEN"],
)
def test_required_strings_reject_blank(field: str) -> None:
    with pytest.raises(ValidationError):
        _ = Settings.model_validate({field: "   "})


def test_model_validation_and_routing() -> None:
    settings = Settings(
        model="deepseek/fallback",
        model_opus="open_router/anthropic/claude-opus",
    )

    router = ModelRouter(settings)
    assert router.resolve("claude-opus-4").primary.provider_model_ref == (
        "open_router/anthropic/claude-opus"
    )
    assert router.resolve("unknown").primary.provider_model_ref == "deepseek/fallback"
    with pytest.raises(ValidationError, match="Invalid provider"):
        _ = Settings(model="unknown/model")


@pytest.mark.parametrize(
    "field",
    ["MODEL", "MODEL_FABLE", "MODEL_OPUS", "MODEL_SONNET", "MODEL_HAIKU"],
)
def test_model_settings_reject_empty_model_suffix(field: str) -> None:
    with pytest.raises(ValidationError, match="model suffix"):
        _ = Settings.model_validate({field: "open_router/"})


def test_configured_chat_model_refs_are_unique() -> None:
    settings = Settings(
        model="deepseek/fallback",
        model_fable="open_router/anthropic/claude-fable",
        model_sonnet="deepseek/fallback",
        model_fallbacks=(
            ModelFallback(model="groq/vendor/model-a"),
            ModelFallback(model="open_router/anthropic/claude-fable"),
            ModelFallback(model="lmstudio/vendor/model-b"),
        ),
    )

    refs = configured_chat_model_refs(settings)

    assert [ref.model_ref for ref in refs] == [
        "deepseek/fallback",
        "open_router/anthropic/claude-fable",
        "groq/vendor/model-a",
        "lmstudio/vendor/model-b",
    ]


@pytest.mark.parametrize(
    ("model_ref", "provider", "model"),
    [
        ("nvidia_nim/meta/llama", "nvidia_nim", "meta/llama"),
        ("open_router/deepseek/r1", "open_router", "deepseek/r1"),
        ("xkiro/qwen/qwen3.7-flash:free", "xkiro", "qwen/qwen3.7-flash:free"),
        ("ollama_cloud/qwen3-coder:480b", "ollama_cloud", "qwen3-coder:480b"),
    ],
)
def test_model_ref_parsing(model_ref: str, provider: str, model: str) -> None:
    assert parse_provider_type(model_ref) == provider
    assert parse_model_name(model_ref) == model


def test_paths_are_owned_by_fcc_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    assert messaging_state_dir_path() == tmp_path / ".fcc" / "agent_workspace"
    assert server_log_path() == tmp_path / ".fcc" / "logs" / "server.log"


def test_settings_reject_normal_mutation() -> None:
    assert_frozen_field(Settings(), "model", "nvidia_nim/changed")


@pytest.mark.parametrize(
    "dependent_settings",
    [
        {},
        {"MODEL_FALLBACKS": '[{"model":"groq/backup","api_key_number":2}]'},
        {"WHISPER_DEVICE": "nvidia_nim"},
    ],
)
def test_settings_validated_replacement_preserves_original(
    dependent_settings: dict[str, str],
) -> None:
    original = compose_settings_snapshot(
        {
            "GROQ_API_KEY": '["first","second"]',
            "NVIDIA_NIM_API_KEY": "voice-key",
            "LM_STUDIO_BASE_URL": "http://studio.test/v1",
            "VERTEX_LOCATION": "us-central1",
            **dependent_settings,
        },
        {"GROQ_PROXY": "http://proxy.test:8080"},
    ).settings
    replacement = Settings.model_validate(original.model_dump() | {"port": 8281})

    assert original.port == 8082
    assert replacement.port == 8281
    assert replacement.providers == original.providers
    assert replacement.model_fallbacks == original.model_fallbacks
    with pytest.raises(ValidationError):
        _ = Settings.model_validate(original.model_dump() | {"model": "unknown/model"})


def test_settings_defaults_do_not_contain_empty_enum_strings() -> None:
    fields: list[tuple[str, object]] = list(Settings())
    for _name, value in fields:
        if isinstance(value, StrEnum):
            assert value != ""


def test_model_context_overrides_parse_json_object_and_normalize_empty() -> None:
    ref = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
    snapshot = compose_settings_snapshot(
        {}, {"MODEL_CONTEXT_OVERRIDES": json.dumps({ref: 1048576})}
    )

    assert snapshot.settings.model_context_overrides == {ref: 1048576}
    assert snapshot.sources["MODEL_CONTEXT_OVERRIDES"] is ConfigSource.PROCESS
    empty_values: tuple[object, ...] = (None, "", "   ", "{}", {})
    for value in empty_values:
        settings = Settings.model_validate({"MODEL_CONTEXT_OVERRIDES": value})
        assert settings.model_context_overrides is None


@pytest.mark.parametrize(
    "value",
    [
        "{not json",
        '["nvidia_nim/nvidia/model"]',
        '{"nvidia_nim/nvidia/model": 0}',
        '{"nvidia_nim/nvidia/model": -1}',
        '{"nvidia_nim/nvidia/model": 1.5}',
        '{"nvidia_nim/nvidia/model": "1024"}',
        '{"nvidia_nim/nvidia/model": true}',
        '{"missing-provider": 1024}',
        '{"unknown_provider/model": 1024}',
    ],
)
def test_model_context_overrides_reject_invalid_values(value: str) -> None:
    with pytest.raises(ValidationError, match="MODEL_CONTEXT_OVERRIDES"):
        _ = Settings.model_validate({"MODEL_CONTEXT_OVERRIDES": value})


def test_model_context_overrides_reject_json_null_text() -> None:
    with pytest.raises(ValidationError, match="MODEL_CONTEXT_OVERRIDES"):
        _ = Settings.model_validate({"MODEL_CONTEXT_OVERRIDES": "null"})


def test_model_context_overrides_strip_provider_whitespace_and_migrate_retired_refs() -> (
    None
):
    retired = "nvidia_nim/nvidia/nemotron-3-super-120b-a12b"
    replacement = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
    settings = Settings.model_validate(
        {
            "MODEL_CONTEXT_OVERRIDES": json.dumps(
                {" deepseek/deepseek-chat ": 8192, retired: 1048576}
            )
        }
    )

    assert settings.model_context_overrides == {
        "deepseek/deepseek-chat ": 8192,
        replacement: 1048576,
    }


def test_model_context_overrides_keep_the_explicit_replacement_over_a_retired_key() -> (
    None
):
    retired = "nvidia_nim/nvidia/nemotron-3-super-120b-a12b"
    replacement = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
    settings = Settings.model_validate(
        {"MODEL_CONTEXT_OVERRIDES": json.dumps({retired: 1048576, replacement: 262144})}
    )

    assert settings.model_context_overrides == {replacement: 262144}


def test_model_context_overrides_reject_colliding_normalized_keys() -> None:
    with pytest.raises(ValidationError, match="MODEL_CONTEXT_OVERRIDES"):
        _ = Settings.model_validate(
            {
                "MODEL_CONTEXT_OVERRIDES": json.dumps(
                    {"deepseek/deepseek-chat": 8192, " deepseek/deepseek-chat": 4096}
                )
            }
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"deepseek/deepseek-chat ": 8192, "deepseek/deepseek-chat  ": 4096},
        {" deepseek/deepseek-chat ": 8192, "deepseek/deepseek-chat  ": 4096},
    ],
)
def test_model_context_overrides_reject_keys_colliding_after_stripping(
    overrides: dict[str, int],
) -> None:
    with pytest.raises(ValidationError, match="MODEL_CONTEXT_OVERRIDES"):
        _ = Settings.model_validate({"MODEL_CONTEXT_OVERRIDES": json.dumps(overrides)})


def test_model_context_overrides_keep_exact_and_padded_sibling_ids() -> None:
    settings = Settings.model_validate(
        {
            "MODEL_CONTEXT_OVERRIDES": json.dumps(
                {
                    "open_router/vendor/vision": 8192,
                    "open_router/vendor/vision ": 4096,
                }
            )
        }
    )

    assert settings.model_context_overrides == {
        "open_router/vendor/vision": 8192,
        "open_router/vendor/vision ": 4096,
    }


def test_model_context_overrides_reject_conflicting_retired_limits() -> None:
    with pytest.raises(ValidationError, match="MODEL_CONTEXT_OVERRIDES"):
        _ = Settings.model_validate(
            {
                "MODEL_CONTEXT_OVERRIDES": json.dumps(
                    {_SUPER_REF: 1048576, _ULTRA_REF: 262144}
                )
            }
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {_SUPER_REF: 1048576, _ULTRA_REF: 262144, _REPLACEMENT_REF: 131072},
        {_REPLACEMENT_REF: 131072, _SUPER_REF: 1048576, _ULTRA_REF: 262144},
    ],
)
def test_model_context_overrides_explicit_replacement_wins_over_conflicting_retired(
    overrides: dict[str, int],
) -> None:
    settings = Settings.model_validate(
        {"MODEL_CONTEXT_OVERRIDES": json.dumps(overrides)}
    )

    assert settings.model_context_overrides == {_REPLACEMENT_REF: 131072}


@pytest.mark.parametrize(
    "overrides",
    [
        {_SUPER_REF: None, _ULTRA_REF: 262144},
        {_ULTRA_REF: 262144, _SUPER_REF: None},
        {_SUPER_REF: None},
    ],
)
def test_model_context_overrides_reject_null_values_on_retired_keys(
    overrides: dict[str, int | None],
) -> None:
    with pytest.raises(ValidationError, match="MODEL_CONTEXT_OVERRIDES"):
        _ = Settings.model_validate({"MODEL_CONTEXT_OVERRIDES": json.dumps(overrides)})


@pytest.mark.parametrize(
    "overrides",
    [
        {_SUPER_REF: 0, _ULTRA_REF: 262144, _REPLACEMENT_REF: 131072},
        {_ULTRA_REF: 262144, _SUPER_REF: 0, _REPLACEMENT_REF: 131072},
        {_SUPER_REF: 0, _REPLACEMENT_REF: 131072},
        {_SUPER_REF: None, _REPLACEMENT_REF: 131072},
        {_SUPER_REF: True, _REPLACEMENT_REF: 131072},
    ],
)
def test_model_context_overrides_reject_invalid_retired_values_despite_replacement(
    overrides: dict[str, int | bool | None],
) -> None:
    with pytest.raises(ValidationError, match="MODEL_CONTEXT_OVERRIDES"):
        _ = Settings.model_validate({"MODEL_CONTEXT_OVERRIDES": json.dumps(overrides)})


def test_model_context_overrides_agreeing_retired_limits_migrate_once() -> None:
    settings = Settings.model_validate(
        {
            "MODEL_CONTEXT_OVERRIDES": json.dumps(
                {_SUPER_REF: 262144, _ULTRA_REF: 262144}
            )
        }
    )

    assert settings.model_context_overrides == {_REPLACEMENT_REF: 262144}


def test_model_context_overrides_padded_replacement_wins_over_retired_key() -> None:
    settings = Settings.model_validate(
        {
            "MODEL_CONTEXT_OVERRIDES": json.dumps(
                {_SUPER_REF: 1048576, f"{_REPLACEMENT_REF} ": 262144}
            )
        }
    )

    assert settings.model_context_overrides == {f"{_REPLACEMENT_REF} ": 262144}
