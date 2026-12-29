from free_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    ProviderAuthKind,
    ProviderDescriptor,
)
from free_claude_code.config.settings import Settings
from free_claude_code.providers.runtime.config import has_provider_configuration
from tests.assertions import assert_frozen_field


def test_provider_descriptors_are_immutable_values() -> None:
    descriptor = ProviderDescriptor(
        provider_id="local",
        display_name="Local",
        website_url="https://example.test/",
        logo_filename="local.svg",
        local=True,
    )

    assert not hasattr(descriptor, "__dict__")
    assert_frozen_field(descriptor, "local", False)


def test_catalog_has_no_transport_metadata() -> None:
    assert "transport_type" not in ProviderDescriptor.__slots__
    assert "capabilities" not in ProviderDescriptor.__slots__


def test_catalog_local_assignments_are_exact() -> None:
    assert {
        provider_id
        for provider_id, descriptor in PROVIDER_CATALOG.items()
        if descriptor.local
    } == {"lmstudio", "llamacpp", "ollama"}


def test_each_local_provider_has_a_configurable_base_url() -> None:
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.local:
            assert descriptor.base_url_env not in (None, "")


def test_ollama_cloud_is_remote_and_distinct_from_local_ollama() -> None:
    cloud = PROVIDER_CATALOG["ollama_cloud"]
    local = PROVIDER_CATALOG["ollama"]

    assert cloud.local is False
    assert cloud.credential_env == "OLLAMA_API_KEY"
    assert local.local is True
    assert local.credential_env is None


def test_provider_configuration_envs_cover_multi_field_and_adc_providers() -> None:
    assert PROVIDER_CATALOG["azure_openai"].configuration_envs() == (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_BASE_URL",
    )
    assert PROVIDER_CATALOG["cloudflare"].configuration_envs() == (
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_ACCOUNT_ID",
    )
    assert PROVIDER_CATALOG["vertex"].configuration_envs() == ("VERTEX_PROJECT_ID",)


def test_every_provider_declares_its_configuration_boundary() -> None:
    assert all(
        len(descriptor.configuration_envs()) > 0
        or descriptor.static_credential is not None
        or descriptor.auth_kind is ProviderAuthKind.CONNECTED_ACCOUNT
        for descriptor in PROVIDER_CATALOG.values()
    )


def test_openai_is_a_connected_account_without_api_key_configuration() -> None:
    descriptor = PROVIDER_CATALOG["openai"]

    assert descriptor.auth_kind is ProviderAuthKind.CONNECTED_ACCOUNT
    assert descriptor.credential_env is None
    assert descriptor.configuration_envs() == ()
    assert descriptor.default_base_url == "https://chatgpt.com/backend-api/codex"


def test_openai_api_is_a_separate_key_configured_provider() -> None:
    api = PROVIDER_CATALOG["openai_api"]
    subscription = PROVIDER_CATALOG["openai"]

    assert api.auth_kind is ProviderAuthKind.CONFIGURATION
    assert api.credential_env == "OPENAI_API_KEY"
    assert api.configuration_envs() == ("OPENAI_API_KEY",)
    assert api.proxy_env == "OPENAI_API_PROXY"
    assert api.default_base_url == "https://api.openai.com/v1"
    assert subscription.auth_kind is ProviderAuthKind.CONNECTED_ACCOUNT
    assert subscription.credential_env is None


def test_copilot_is_connected_without_credential_configuration() -> None:
    descriptor = PROVIDER_CATALOG["github_copilot"]
    assert descriptor.auth_kind is ProviderAuthKind.CONNECTED_ACCOUNT
    assert descriptor.credential_env is None
    assert descriptor.configuration_envs() == ()
    assert descriptor.default_base_url == "https://api.githubcopilot.com"


def test_codebuddy_is_connected_without_credential_configuration() -> None:
    descriptor = PROVIDER_CATALOG["codebuddy"]
    assert descriptor.auth_kind is ProviderAuthKind.CONNECTED_ACCOUNT
    assert descriptor.credential_env is None
    assert descriptor.configuration_envs() == ()
    assert descriptor.default_base_url == "https://www.codebuddy.ai"


def test_connected_account_base_url_is_an_override_not_configuration() -> None:
    descriptor = PROVIDER_CATALOG["codebuddy"]
    assert descriptor.base_url_env == "CODEBUDDY_BASE_URL"
    assert descriptor.configuration_envs() == ()
    assert not has_provider_configuration(descriptor, Settings())
