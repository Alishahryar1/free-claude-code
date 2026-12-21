"""Real provider instances with per-client Chat responses controlled by the test."""

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from free_claude_code.config.provider_catalog import MISTRAL_DEFAULT_BASE
from free_claude_code.providers import admission, admission_capacity, failure_reporting
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.mistral import MistralProvider
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from tests.providers.admission_support import RecoveryClock
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
    scripted_chat,
)


@pytest_asyncio.fixture
async def recovery_clock(monkeypatch: pytest.MonkeyPatch) -> RecoveryClock:
    clock = RecoveryClock()
    for module in (admission, admission_capacity, failure_reporting):
        monkeypatch.setattr(module, "time", clock)
    # Advance asyncio deadlines with the policy clock while keeping real timeouts live.
    loop = asyncio.get_running_loop()
    real_time = loop.time
    start = clock.now
    monkeypatch.setattr(loop, "time", lambda: real_time() + (clock.now - start))
    return clock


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
        NvidiaNimProvider, provider_config, admission=immediate_admission()
    ) as chat:
        yield chat


@pytest_asyncio.fixture
async def mistral_chat(
    mistral_config: ProviderConfig,
) -> AsyncIterator[tuple[MistralProvider, AsyncMock]]:
    async with scripted_chat(
        MistralProvider, mistral_config, admission=immediate_admission()
    ) as chat:
        yield chat
