"""Ensure admin UI manifest exposes every catalog credential/proxy binding."""

from free_claude_code.config.admin.manifest import FIELD_BY_KEY, FIELDS
from free_claude_code.config.admin.state import ConfigValueState
from free_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    ProviderAuthKind,
)
from free_claude_code.core.json_types import JsonObject


def _test_value(value: str) -> ConfigValueState:
    return ConfigValueState(value=value, source="test")


def test_every_catalog_env_key_has_an_admin_field_for_its_provider() -> None:
    missing: list[str] = []

    for provider_id, desc in PROVIDER_CATALOG.items():
        for key in (
            desc.credential_env,
            desc.base_url_env,
            desc.proxy_env,
            *(option.env for option in desc.options),
        ):
            if key is None:
                continue
            entry = FIELD_BY_KEY.get(key)
            if entry is None or provider_id not in entry.provider_ids:
                missing.append(f"{provider_id}: {key}")

    assert missing == [], "\n".join(missing)


def test_openai_proxy_override_applies_to_catalog_proxy_field() -> None:
    entry = FIELD_BY_KEY["OPENAI_PROXY"]

    assert entry.restart_required is True
    assert "restarts FCC" in entry.description


def test_provider_catalog_display_names_are_admin_status_source() -> None:
    from free_claude_code.config.admin.status import provider_config_status
    from free_claude_code.config.admin.values import load_value_state
    from free_claude_code.config.loader import ManagedConfigStore

    store = ManagedConfigStore()
    store.initialize()
    status_by_provider = {
        entry["provider_id"]: entry
        for entry in provider_config_status(load_value_state(store.read()))
    }

    assert set(status_by_provider) == set(PROVIDER_CATALOG)
    for provider_id, desc in PROVIDER_CATALOG.items():
        assert status_by_provider[provider_id]["display_name"] == desc.display_name
        expected_kind = (
            "connected_account"
            if desc.auth_kind is ProviderAuthKind.CONNECTED_ACCOUNT
            else "local"
            if desc.local
            else "remote"
        )
        assert status_by_provider[provider_id]["kind"] == expected_kind


def test_cloudflare_account_id_is_admin_provider_field() -> None:
    entry = FIELD_BY_KEY["CLOUDFLARE_ACCOUNT_ID"]

    assert entry.section_id == "providers"
    assert entry.secret is False


def test_vertex_project_and_location_are_admin_provider_fields() -> None:
    project = FIELD_BY_KEY["VERTEX_PROJECT_ID"]
    location = FIELD_BY_KEY["VERTEX_LOCATION"]

    assert project.section_id == "providers"
    assert project.secret is False
    assert location.resolved_default() == "global"


def test_qwencloud_coding_key_is_a_distinct_admin_provider_field() -> None:
    entry = FIELD_BY_KEY["QWENCLOUD_CODING_API_KEY"]

    assert entry.label == "QwenCloud Coding Plan API Keys"
    assert entry.section_id == "providers"
    assert entry.secret is True
    assert "separate endpoints" in entry.description


def test_cline_pass_admin_fields_use_programmatic_key_and_fixed_endpoint() -> None:
    from free_claude_code.config.admin.status import provider_config_status

    key = FIELD_BY_KEY["CLINE_API_KEY"]
    proxy = FIELD_BY_KEY["CLINE_PASS_PROXY"]
    status = next(
        item
        for item in provider_config_status(
            {"CLINE_API_KEY": _test_value("cline-programmatic-key")}
        )
        if item["provider_id"] == "cline_pass"
    )

    assert key.label == "Cline API Keys"
    assert key.section_id == "providers"
    assert key.secret is True
    assert "Subscribe to ClinePass" in key.description
    assert "Settings > API Keys" in key.description
    assert "not the Cline CLI's managed account token" in key.description
    assert proxy.secret is True
    assert "CLINE_BASE_URL" not in FIELD_BY_KEY
    assert status["display_name"] == "ClinePass"
    assert status["status"] == "configured"


def test_zai_shared_key_configures_both_distinct_provider_surfaces() -> None:
    from free_claude_code.config.admin.status import provider_config_status

    entry = FIELD_BY_KEY["ZAI_API_KEY"]
    statuses = {
        status["provider_id"]: status
        for status in provider_config_status(
            {"ZAI_API_KEY": _test_value("shared-zai-key")}
        )
    }

    assert sum(field.key == "ZAI_API_KEY" for field in FIELDS) == 1
    assert "Coding Plan" in entry.description
    assert "pay-as-you-go" in entry.description
    assert statuses["zai"]["display_name"] == "Z.ai Coding Plan"
    assert statuses["zai"]["status"] == "configured"
    assert statuses["zai_api"]["display_name"] == "Z.ai API"
    assert statuses["zai_api"]["status"] == "configured"


def test_vertex_admin_status_uses_project_configuration_not_an_api_key() -> None:
    from free_claude_code.config.admin.status import provider_config_status

    def vertex_status(project_id: str) -> JsonObject:
        statuses = provider_config_status(
            {
                "VERTEX_PROJECT_ID": _test_value(project_id),
                "VERTEX_LOCATION": _test_value("global"),
            }
        )
        return next(status for status in statuses if status["provider_id"] == "vertex")

    assert vertex_status("")["status"] == "missing_config"
    assert vertex_status("")["label"] == "Missing configuration"
    assert vertex_status("")["configuration_keys"] == ["VERTEX_PROJECT_ID"]
    assert vertex_status("")["missing_configuration_keys"] == ["VERTEX_PROJECT_ID"]
    assert vertex_status("vertex-project")["status"] == "configured"


def test_azure_openai_admin_status_distinguishes_key_and_url() -> None:
    from free_claude_code.config.admin.status import provider_config_status

    def azure_status(api_key: str, base_url: str) -> JsonObject:
        statuses = provider_config_status(
            {
                "AZURE_OPENAI_API_KEY": _test_value(api_key),
                "AZURE_OPENAI_BASE_URL": _test_value(base_url),
            }
        )
        return next(
            status for status in statuses if status["provider_id"] == "azure_openai"
        )

    missing_key = azure_status(
        "",
        "https://resource.openai.azure.com/openai/v1/",
    )
    assert missing_key["status"] == "missing_key"
    assert missing_key["label"] == "Missing key"

    missing_url = azure_status("azure-key", "")
    assert missing_url["status"] == "missing_config"
    assert missing_url["label"] == "Missing configuration"
    assert missing_url["configuration_keys"] == [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_BASE_URL",
    ]
    assert missing_url["missing_configuration_keys"] == ["AZURE_OPENAI_BASE_URL"]

    assert (
        azure_status(
            "azure-key",
            "https://resource.openai.azure.com/openai/v1/",
        )["status"]
        == "configured"
    )


def test_provider_credential_fields_carry_credential_url() -> None:
    expected_by_env: dict[str, str] = {}
    for desc in PROVIDER_CATALOG.values():
        if desc.credential_env is None or desc.credential_url is None:
            continue
        expected_by_env.setdefault(desc.credential_env, desc.credential_url)

    assert expected_by_env, "catalog should define at least one credential URL"
    for env_key, expected_url in expected_by_env.items():
        entry = FIELD_BY_KEY[env_key]
        assert entry.credential_url == expected_url, env_key
        assert entry.credential_url is not None
        assert entry.credential_url.startswith("https://"), env_key


def test_config_response_includes_credential_url_for_key_fields() -> None:
    from free_claude_code.config.admin.values import load_config_response
    from free_claude_code.config.loader import ManagedConfigStore

    store = ManagedConfigStore()
    store.initialize()
    raw_fields = load_config_response(store.read(), revision_key=b"test")["fields"]
    assert isinstance(raw_fields, list)
    fields: dict[str, JsonObject] = {}
    for field in raw_fields:
        assert isinstance(field, dict)
        fields[str(field["key"])] = field

    assert fields["GROQ_API_KEY"]["credential_url"] == ("https://console.groq.com/keys")
    assert fields["HOST"]["credential_url"] is None
