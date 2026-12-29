"""A generation owns distinct, coalesced clients for numbered credentials."""

import asyncio
from collections.abc import Generator
from unittest.mock import patch

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.config.custom_providers import CustomProviderDefinition
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.settings import Settings
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.groq import GroqProvider
from free_claude_code.providers.openai_chat.client import create_chat_client
from free_claude_code.providers.runtime import ProviderRuntime
from free_claude_code.providers.runtime.config import (
    build_custom_provider_config,
    build_provider_config,
)
from tests.api.support import ApiTestRuntime
from tests.factories import capture_instances
from tests.providers.admission_support import capture_bindings, trace_events

KEYS = ["synthetic-first", "synthetic-second", "synthetic-third"]


@pytest.mark.parametrize("provider", ["groq", "gemini", "anthropic", "openai_api"])
def test_builtin_provider_configuration_selects_the_numbered_key(provider: str) -> None:
    settings = settings_from_env(
        {
            "GROQ_API_KEY": KEYS,
            "GEMINI_API_KEY": KEYS,
            "ANTHROPIC_API_KEY": KEYS,
            "OPENAI_API_KEY": KEYS,
        }
    )
    config = build_provider_config(
        PROVIDER_CATALOG[provider], settings, api_key_number=3
    )
    assert config.api_key == "synthetic-third"


def test_custom_provider_configuration_selects_the_numbered_key() -> None:
    definition = CustomProviderDefinition(
        provider_id="custom_" + "b" * 32,
        display_name="Gateway",
        base_url="https://gateway.example/v1",
        api_keys=KEYS,
    )
    config = build_custom_provider_config(definition, Settings(), api_key_number=2)
    assert config.api_key == "synthetic-second"


def test_missing_selected_key_never_falls_back_to_first() -> None:
    settings = settings_from_env({"GROQ_API_KEY": KEYS[:1]})
    with pytest.raises(ApplicationUnavailableError, match="Key 2"):
        _ = build_provider_config(PROVIDER_CATALOG["groq"], settings, api_key_number=2)


@pytest.fixture
def clients() -> Generator[list[AsyncOpenAI]]:
    with capture_instances(
        "free_claude_code.providers.openai_chat.provider.create_chat_client",
        create_chat_client,
    ) as created:
        yield created


@pytest.mark.asyncio
async def test_concurrent_resolutions_coalesce_by_provider_and_key(
    clients: list[AsyncOpenAI],
    traces: list[TraceFields],
) -> None:
    settings = settings_from_env({"GROQ_API_KEY": KEYS})
    runtime = ProviderRuntime(
        settings,
        ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
    )
    try:
        with capture_bindings("groq") as bindings:
            first, second, second_again, third = await asyncio.gather(
                runtime.resolve_provider("groq", 1),
                runtime.resolve_provider("groq", 2),
                runtime.resolve_provider("groq", 2),
                runtime.resolve_provider("groq", 3),
            )
        assert isinstance(first, GroqProvider)
        assert isinstance(second, GroqProvider)
        assert isinstance(third, GroqProvider)
        assert second is second_again
        assert await runtime.resolve_provider("groq") is first
        assert first is not second and second is not third
        assert len(clients) == 3
        authorizations: list[str] = []

        def reply(request: httpx2.Request) -> httpx2.Response:
            authorizations.append(request.headers["Authorization"])
            return httpx2.Response(200, json={"data": [{"id": "test-model"}]})

        transport = httpx2.MockTransport(reply)
        with patch.object(
            httpx2.AsyncHTTPTransport,
            "handle_async_request",
            transport.handle_async_request,
        ):
            for provider in (first, second, third):
                _ = await provider.list_model_infos()
        assert authorizations == [f"Bearer {key}" for key in KEYS]
        assert runtime.is_cached("groq") and runtime.is_cached("groq", 2)
        assert [
            event["api_key_number"]
            for event in trace_events(traces, "provider.attempt.started")
        ] == [1, 2, 3]
        assert len(bindings) == 3
        assert len({binding.controller for binding in bindings}) == 3
    finally:
        await runtime.cleanup()
    assert not runtime.is_cached("groq")
    assert not runtime.is_cached("groq", 2)
    assert not runtime.is_cached("groq", 3)
    assert all(client.is_closed() for client in clients)


@pytest.mark.asyncio
async def test_retained_generation_keeps_its_selected_key_after_a_key_edit(
    clients: list[AsyncOpenAI],
) -> None:
    old_settings = settings_from_env({"MODEL": "groq/one", "GROQ_API_KEY": KEYS})
    new_settings = settings_from_env(
        {"MODEL": "groq/one", "GROQ_API_KEY": ["synthetic-first", "replacement-second"]}
    )
    manager = ApiTestRuntime(old_settings)
    old_lease = await manager.acquire()
    new_lease = None
    try:
        old_provider = await old_lease.resolve_provider("groq", 2)
        assert isinstance(old_provider, GroqProvider)

        async def commit() -> None:
            return None

        await manager.replace(new_settings, commit=commit)
        new_lease = await manager.acquire()
        new_provider = await new_lease.resolve_provider("groq", 2)
        assert isinstance(new_provider, GroqProvider)
        old_client, new_client = clients
        assert old_client.api_key == "synthetic-second"
        assert new_client.api_key == "replacement-second"
        assert not old_client.is_closed()
        assert await old_lease.resolve_provider("groq", 2) is old_provider
        await old_lease.release()
        assert old_client.is_closed()
        assert not new_client.is_closed()
    finally:
        await old_lease.release()
        if new_lease is not None:
            await new_lease.release()
        await manager.close()
    assert new_client.is_closed()
