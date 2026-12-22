"""SDK client construction for Chat provider resource owners."""

from collections.abc import Awaitable, Callable, Mapping

import httpx2
from openai import AsyncOpenAI, DefaultAsyncHttpx2Client

from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.connection_telemetry import attach_httpcore_trace

OpenAIAsyncCredentialProvider = Callable[[], Awaitable[str]]


def create_chat_client(
    config: ProviderConfig,
    *,
    base_url: str,
    provider_name: str,
    default_headers: Mapping[str, str] | None = None,
    api_key_provider: OpenAIAsyncCredentialProvider | None = None,
    track_connections: bool = False,
) -> AsyncOpenAI:
    """Create a provider-owned SDK client with FCC's existing HTTP policy."""
    if config.api_key is None and api_key_provider is None:
        raise ValueError(f"{provider_name} requires an API key or credential provider")
    timeout = httpx2.Timeout(
        config.http_read_timeout,
        connect=config.http_connect_timeout,
        read=config.http_read_timeout,
        write=config.http_write_timeout,
    )
    http_client = None
    if config.proxy not in (None, "") or track_connections:
        http_client = DefaultAsyncHttpx2Client(
            proxy=config.proxy,
            timeout=timeout,
            event_hooks=(
                {"request": [attach_httpcore_trace]} if track_connections else None
            ),
        )
    return AsyncOpenAI(
        api_key=api_key_provider if api_key_provider is not None else config.api_key,
        base_url=base_url,
        max_retries=0,
        default_headers=default_headers,
        timeout=timeout,
        http_client=http_client,
    )
