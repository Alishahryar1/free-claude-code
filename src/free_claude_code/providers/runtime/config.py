"""Provider configuration construction from neutral catalog metadata."""

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.config.api_keys import selected_api_key
from free_claude_code.config.custom_providers import CustomProviderDefinition
from free_claude_code.config.provider_catalog import ProviderDescriptor
from free_claude_code.config.settings import Settings
from free_claude_code.core.text import text_or
from free_claude_code.providers.base import ProviderConfig


def provider_credential(
    descriptor: ProviderDescriptor, settings: Settings, api_key_number: int = 1
) -> str | None:
    """Return the configured credential for a provider descriptor."""
    if descriptor.credential_env not in (None, ""):
        keys = settings.providers[descriptor.provider_id].api_keys
        credential = selected_api_key(keys, api_key_number)
        if api_key_number != 1 and credential is None:
            raise ApplicationUnavailableError(
                f"{descriptor.display_name} Key {api_key_number} is not configured. "
                "Update the fallback key selection in the Admin UI."
            )
        return credential
    if api_key_number != 1:
        raise ApplicationUnavailableError(
            f"{descriptor.display_name} has no selectable API key list."
        )
    return descriptor.static_credential


def _resolves(descriptor: ProviderDescriptor, settings: Settings, env: str) -> bool:
    provider = settings.providers[descriptor.provider_id]
    if env == descriptor.credential_env:
        return bool(provider_credential(descriptor, settings))
    if env == descriptor.base_url_env:
        return bool(text_or(provider.base_url, descriptor.default_base_url))
    return any(
        option.name in provider.options
        for option in descriptor.options
        if option.env == env
    )


def has_provider_configuration(
    descriptor: ProviderDescriptor, settings: Settings
) -> bool:
    """Return whether all provider-defining settings are present."""
    envs = descriptor.configuration_envs()
    if len(envs) > 0:
        return all(_resolves(descriptor, settings, env) for env in envs)
    return descriptor.static_credential is not None


def require_provider_credential(
    descriptor: ProviderDescriptor, credential: str | None
) -> None:
    """Raise a user-facing configuration error when a required key is missing."""
    if descriptor.credential_env is None:
        return
    if credential not in (None, ""):
        return
    message = f"{descriptor.credential_env} is not set. Add it in the Admin UI."
    if descriptor.credential_url not in (None, ""):
        message = f"{message} Get a key at {descriptor.credential_url}"
    raise ApplicationUnavailableError(message)


def build_provider_config(
    descriptor: ProviderDescriptor, settings: Settings, *, api_key_number: int = 1
) -> ProviderConfig:
    """Build shared provider configuration for one provider descriptor."""
    credential = provider_credential(descriptor, settings, api_key_number)
    require_provider_credential(descriptor, credential)
    provider = settings.providers[descriptor.provider_id]
    base_url = text_or(provider.base_url, descriptor.default_base_url)
    if base_url in (None, ""):
        if descriptor.base_url_env is None:
            raise AssertionError(
                f"Provider {descriptor.provider_id!r} has no base URL owner."
            )
        raise ApplicationUnavailableError(
            f"{descriptor.base_url_env} is not set. Add it in the Admin UI."
        )
    for option in descriptor.options:
        if option.required and option.name not in provider.options:
            raise ApplicationUnavailableError(
                f"{option.env} is not set. Add it in the Admin UI."
            )
    return ProviderConfig(
        api_key=credential,
        base_url=base_url,
        http_read_timeout=settings.http_read_timeout,
        http_write_timeout=settings.http_write_timeout,
        http_connect_timeout=settings.http_connect_timeout,
        proxy=provider.proxy,
        log_raw_sse_events=settings.log_raw_sse_events,
        log_api_error_tracebacks=settings.log_api_error_tracebacks,
        local=descriptor.local,
    )


def build_custom_provider_config(
    definition: CustomProviderDefinition, settings: Settings, *, api_key_number: int = 1
) -> ProviderConfig:
    credential = selected_api_key(definition.api_keys, api_key_number)
    if api_key_number != 1 and credential is None:
        raise ApplicationUnavailableError(
            f"{definition.display_name} Key {api_key_number} is not configured. "
            "Update the fallback key selection in the Admin UI."
        )
    return ProviderConfig(
        api_key=credential,
        base_url=definition.base_url,
        proxy=None,
        http_read_timeout=settings.http_read_timeout,
        http_write_timeout=settings.http_write_timeout,
        http_connect_timeout=settings.http_connect_timeout,
        log_raw_sse_events=settings.log_raw_sse_events,
        log_api_error_tracebacks=settings.log_api_error_tracebacks,
    )
