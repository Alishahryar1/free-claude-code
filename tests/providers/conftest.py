"""Real provider instances with per-client Chat responses controlled by the test."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from free_claude_code.config.provider_catalog import MISTRAL_DEFAULT_BASE
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.mistral import MistralProvider
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
    scripted_chat,
)


@pytest.fixture
def mistral_config() -> ProviderConfig:
    return make_provider_config(
        api_key="test_mistral_key",
        base_url=MISTRAL_DEFAULT_BASE,
    )


@pytest_asyncio.fixture
async def nim_chat(
    provider_config: ProviderConfig,
) -> AsyncIterator[tuple[NvidiaNimProvider, AsyncMock]]:
    async with scripted_chat(
        lambda: NvidiaNimProvider(provider_config, admission=immediate_admission())
    ) as chat:
        yield chat


@pytest_asyncio.fixture
async def mistral_chat(
    mistral_config: ProviderConfig,
) -> AsyncIterator[tuple[MistralProvider, AsyncMock]]:
    async with scripted_chat(
        lambda: MistralProvider(mistral_config, admission=immediate_admission())
    ) as chat:
        yield chat
