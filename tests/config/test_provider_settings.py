"""Provider settings are keyed by provider and addressed by env key."""

from collections.abc import MutableMapping

import pytest
from pydantic import AliasChoices, SecretStr, ValidationError

from free_claude_code.config.admin.manifest import FIELDS
from free_claude_code.config.loader import (
    ConfigSource,
    InvalidConfigurationError,
    ManagedConfigStore,
    compose_settings_snapshot,
    format_validation_errors,
    settings_from_env,
)
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.settings import Settings


def _keys(settings: Settings, provider_id: str) -> list[str]:
    return [key.get_secret_value() for key in settings.providers[provider_id].api_keys]


def test_every_catalog_provider_has_settings_even_when_unset() -> None:
    settings = Settings.model_validate({})

    assert set(settings.providers) == set(PROVIDER_CATALOG)
    assert settings.providers["groq"].api_keys == ()
    assert settings.providers["groq"].base_url is None
    assert settings.providers["groq"].proxy is None


@pytest.mark.parametrize("settings", [Settings(), Settings.model_construct()])
def test_default_provider_mappings_are_read_only(settings: Settings) -> None:
    assert not isinstance(settings.providers, MutableMapping)
    assert not isinstance(settings.providers["groq"].options, MutableMapping)


def test_provider_snapshots_own_their_data_and_serialize_as_mappings() -> None:
    original = compose_settings_snapshot(
        {"GROQ_API_KEY": "key-canary", "VERTEX_LOCATION": "us-central1"}, {}
    ).settings
    data = original.model_dump(warnings="error")
    restored = Settings.model_validate(data)
    assert restored == original.model_copy() == original.model_copy(deep=True)
    assert original.model_dump(
        include={"providers": {"groq": {"api_keys"}}}, warnings="error"
    ) == {"providers": {"groq": {"api_keys": (SecretStr("key-canary"),)}}}
    assert "key-canary" not in original.model_dump_json(warnings="error")
    data["providers"]["vertex"]["options"]["location"] = "changed"
    del data["providers"]["groq"]
    for settings in (original, restored):
        assert settings.providers["vertex"].options["location"] == "us-central1"
        assert _keys(settings, "groq") == ["key-canary"]


def test_settings_revalidate_existing_provider_instances() -> None:
    original = Settings().providers
    options = {"location": "us-central1"}
    providers = {
        **original,
        "vertex": original["vertex"].model_copy(update={"options": options}),
        "groq": original["groq"].model_copy(update={"api_keys": ["key"]}),
    }
    settings = Settings(providers=providers)
    options.clear()
    assert settings.providers["vertex"].options == {"location": "us-central1"}
    assert settings.providers["groq"].api_keys == (SecretStr("key"),)


def test_structured_settings_reject_incomplete_or_mixed_provider_data() -> None:
    data = Settings().model_dump()
    with pytest.raises(ValidationError, match="GROQ_API_KEY"):
        _ = Settings.model_validate(data | {"GROQ_API_KEY": "wrong-boundary"})
    with pytest.raises(ValidationError, match="providers"):
        _ = Settings(providers={})
    del data["providers"]["vertex"]["options"]["location"]
    with pytest.raises(ValidationError, match="location"):
        _ = Settings.model_validate(data)


@pytest.mark.parametrize(
    ("provider_id", "field", "value"),
    [
        ("groq", "base_url", "https://override.invalid"),
        ("vertex", "api_keys", ["unexpected"]),
        ("ollama", "proxy", "http://proxy.test"),
        ("groq", "options", {"location": "unexpected"}),
    ],
)
def test_structured_settings_reject_undeclared_provider_fields(
    provider_id: str, field: str, value: object
) -> None:
    data = Settings().model_dump()
    data["providers"][provider_id][field] = value
    with pytest.raises(ValidationError, match=provider_id):
        _ = Settings.model_validate(data)


def test_env_keys_fill_only_the_providers_that_declare_them() -> None:
    settings = settings_from_env(
        {
            "GROQ_API_KEY": "groq-key",
            "GROQ_PROXY": "http://proxy.test:8080",
            "ZAI_API_KEY": "zai-key",
            "LM_STUDIO_BASE_URL": "http://studio.test/v1",
        }
    )

    assert _keys(settings, "groq") == ["groq-key"]
    assert settings.providers["groq"].proxy == "http://proxy.test:8080"
    assert _keys(settings, "cline_pass") == []
    assert _keys(settings, "zai") == _keys(settings, "zai_api") == ["zai-key"]
    assert settings.providers["lmstudio"].base_url == "http://studio.test/v1"
    assert settings.providers["llamacpp"].base_url is None


def test_provider_keys_are_nested_while_setting_aliases_stay_at_root() -> None:
    settings = settings_from_env(
        {
            "NVIDIA_NIM_API_KEY": "nim-key",
            "AUTO_PROMPTER": "true",
            "AUTO_RESTARTER": "false",
            "AUTO_PLAN_EVALUATOR": "true",
        }
    )

    assert _keys(settings, "nvidia_nim") == ["nim-key"]
    assert settings.auto_restarter_enabled is False
    assert settings.auto_prompter_enabled is True


def test_setting_aliases_have_unique_canonical_names() -> None:
    aliases = [
        (
            field.validation_alias.choices[0]
            if isinstance(field.validation_alias, AliasChoices)
            else field.validation_alias
        )
        for name, field in Settings.model_fields.items()
        if name != "providers"
    ]

    assert all(isinstance(alias, str) and alias for alias in aliases)
    assert len(aliases) == len(set(aliases))


def test_blank_values_are_unset_and_options_take_their_defaults() -> None:
    settings = settings_from_env(
        {
            "GROQ_PROXY": "  ",
            "AZURE_OPENAI_BASE_URL": "",
            "CLOUDFLARE_ACCOUNT_ID": " acct ",
            "VERTEX_LOCATION": " ",
        }
    )

    assert settings.providers["groq"].proxy is None
    assert settings.providers["azure_openai"].base_url is None
    assert settings.providers["cloudflare"].options == {"account_id": "acct"}
    assert settings.providers["vertex"].options == {"location": "global"}
    assert settings.providers["anthropic"].options == {}


@pytest.mark.parametrize(
    ("provider_id", "expected"),
    [
        ("azure_openai", ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_BASE_URL")),
        ("cloudflare", ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID")),
        ("vertex", ("VERTEX_PROJECT_ID",)),
        ("lmstudio", ("LM_STUDIO_BASE_URL",)),
        ("llamacpp", ("LLAMACPP_BASE_URL",)),
        ("ollama", ("OLLAMA_BASE_URL",)),
        ("alibaba_cloud", ("ALIBABA_CLOUD_API_KEY",)),
        ("bedrock", ("AWS_BEARER_TOKEN_BEDROCK",)),
        ("groq", ("GROQ_API_KEY",)),
        ("openai", ()),
        ("github_copilot", ()),
    ],
)
def test_configuration_envs_are_derived_from_declared_keys(
    provider_id: str, expected: tuple[str, ...]
) -> None:
    assert PROVIDER_CATALOG[provider_id].configuration_envs() == expected


def test_provider_validation_errors_name_the_env_key() -> None:
    with pytest.raises(ValidationError) as caught:
        _ = settings_from_env({"GROQ_API_KEY": '["same", "same"]'})

    assert format_validation_errors(caught.value) == [
        "GROQ_API_KEY: Value error, Key 2 duplicates Key 1"
    ]


def test_shared_key_errors_are_reported_once() -> None:
    with pytest.raises(ValidationError) as caught:
        _ = settings_from_env({"ZAI_API_KEY": '["same", "same"]'})

    assert format_validation_errors(caught.value) == [
        "ZAI_API_KEY: Value error, Key 2 duplicates Key 1"
    ]


def test_startup_config_errors_name_each_env_key_once() -> None:
    store = ManagedConfigStore()
    store.initialize({})

    with pytest.raises(InvalidConfigurationError) as caught:
        _ = store.read({"ZAI_API_KEY": '["same", "same"]'})

    message = str(caught.value)
    assert message.count("ZAI_API_KEY: Value error, Key 2 duplicates Key 1") == 1
    assert "providers." not in message
    assert "same" not in message


def test_provenance_is_keyed_by_env_key() -> None:
    snapshot = compose_settings_snapshot(
        {"GROQ_API_KEY": "managed-key"},
        {"GROQ_PROXY": "http://proxy.test:8080"},
    )

    assert snapshot.sources["GROQ_API_KEY"] is ConfigSource.MANAGED
    assert snapshot.sources["GROQ_PROXY"] is ConfigSource.PROCESS
    assert snapshot.sources["MODEL"] is ConfigSource.DEFAULT


def test_admin_option_fields_sit_between_credentials_and_base_urls() -> None:
    keys = [field.key for field in FIELDS]
    options = [
        option.env
        for descriptor in PROVIDER_CATALOG.values()
        for option in descriptor.options
    ]

    assert options == [
        "ANTHROPIC_WORKSPACE_ID",
        "VERTEX_PROJECT_ID",
        "VERTEX_LOCATION",
        "CLOUDFLARE_ACCOUNT_ID",
    ]
    positions = [keys.index(key) for key in options]
    assert positions == sorted(positions)
    assert keys.index("SCW_SECRET_KEY") < positions[0]
    assert positions[-1] < keys.index("ALIBABA_CLOUD_BASE_URL")
