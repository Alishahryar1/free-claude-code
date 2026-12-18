import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from free_claude_code.application.model_catalog import read_model_catalog
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.config.loader import compose_settings_snapshot, settings_from_env
from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.provider_catalog import (
    DEEPSEEK_DEFAULT_BASE,
    NVIDIA_NIM_DEFAULT_BASE,
    OPENROUTER_DEFAULT_BASE,
    WAFER_DEFAULT_BASE,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.base import BaseProvider
from free_claude_code.providers.deepseek import DeepSeekProvider
from free_claude_code.providers.model_listing import (
    ModelListResponseError,
    extract_openai_model_infos,
    extract_tool_capable_model_infos,
)
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.providers.open_router import OpenRouterProvider
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from free_claude_code.providers.runtime import ProviderRuntime
from free_claude_code.providers.runtime.model_cache import ProviderModelCache
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from tests.mock_calls import positional_arguments
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
    profiled_provider,
)


def _settings(
    *,
    model: str = "nvidia_nim/nim-model",
    model_fable: str | None = None,
    model_opus: str | None = None,
    model_sonnet: str | None = None,
    model_haiku: str | None = None,
    model_fallbacks: tuple[ModelFallback, ...] | None = None,
    **provider_env: str,
) -> Settings:
    return Settings.model_construct(
        model=model,
        model_fable=model_fable,
        model_opus=model_opus,
        model_sonnet=model_sonnet,
        model_haiku=model_haiku,
        model_fallbacks=model_fallbacks,
        providers=settings_from_env(provider_env).providers,
        log_api_error_tracebacks=False,
    )


def _manager(
    settings: Settings,
    providers: dict[str, BaseProvider] | None = None,
) -> ProviderRuntimeManager:
    providers = {
        **{
            provider_id: FakeProvider(error=ConnectionError("Local fixture is offline"))
            for provider_id in ("lmstudio", "llamacpp", "ollama")
        },
        **(providers or {}),
    }
    return ProviderRuntimeManager(
        settings,
        runtime_factory=lambda snapshot, admission_registry, history_cache=None: (
            ProviderRuntime(
                snapshot,
                admission_registry,
                None,
                {
                    (provider_id, 1): provider
                    for provider_id, provider in providers.items()
                },
            )
        ),
    )


def _infos(*model_ids: str) -> frozenset[ProviderModelInfo]:
    return frozenset(ProviderModelInfo(model_id) for model_id in model_ids)


def test_provider_catalog_contract_is_metadata_only() -> None:
    assert not hasattr(BaseProvider, "list_model_ids")
    assert getattr(BaseProvider.list_model_infos, "__isabstractmethod__", False)


@pytest.mark.asyncio
async def test_nim_lists_openai_compatible_model_infos() -> None:
    config = make_provider_config(api_key="test-key", base_url=NVIDIA_NIM_DEFAULT_BASE)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = NvidiaNimProvider(config, admission=immediate_admission())

    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(data=[SimpleNamespace(id="nvidia/model")]),
    ):
        assert await provider.list_model_infos() == _infos("nvidia/model")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_id,provider_base_url,filtered",
    [
        ("nvidia_nim", NVIDIA_NIM_DEFAULT_BASE, True),
        ("nvidia_nim", NVIDIA_NIM_DEFAULT_BASE + "/", True),
        ("nvidia_nim", "https://private-nim.example/v1", False),
        ("deepseek", NVIDIA_NIM_DEFAULT_BASE, False),
    ],
)
async def test_nim_exclusions_apply_only_to_hosted_nim_discovery(
    provider_id: str, provider_base_url: str, filtered: bool
) -> None:
    config = make_provider_config(api_key="test-key", base_url=provider_base_url)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = (
            NvidiaNimProvider(config, admission=immediate_admission())
            if provider_id == "nvidia_nim"
            else DeepSeekProvider(config, admission=immediate_admission())
        )
    excluded = (
        "01-ai/yi-large",  # Observed model-specific 404.
        "meta/muse-glimmer-30b",
        "nvidia/cosmos-reason2-8b",
        "nvidia/nemotron-3-super-120b-a12b",  # Deprecated hosted endpoint.
        "nvidia/ising-calibration-1-35b-a3b",  # Explicit retirement 410.
        "nvidia/llama-nemotron-embed-vl-1b-v2",  # Working embedding service.
        "nvidia/ai-synthetic-video-detector",
    )
    retained = (
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/future-chat-model",
        "01-ai/yi-large-successor",  # Exact IDs, not substring matching.
        "deepseek-ai/deepseek-v4.1-flash",  # Timeouts are not exclusions.
        "meta/llama-3.2-90b-vision-instruct",
        "meta/llama-guard-4-12b",
        "nvidia/llama-3.1-nemoguard-8b-content-safety",
        "nvidia/llama-3.1-nemoguard-8b-topic-control",  # Upstream 500.
    )
    ids = (*excluded, *retained)
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(data=[SimpleNamespace(id=id_) for id_ in ids]),
    ) as mock_list:
        assert await provider.list_model_infos() == _infos(
            *(retained if filtered else ids)
        )
    mock_list.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_super_migration_and_hosted_discovery_publish_ultra_catalog() -> None:
    old = "nvidia/nemotron-3-super-120b-a12b"
    new = "nvidia/nemotron-3-ultra-550b-a55b"
    config = make_provider_config(api_key="test-key", base_url=NVIDIA_NIM_DEFAULT_BASE)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = NvidiaNimProvider(config, admission=immediate_admission())
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            data=[SimpleNamespace(id=old), SimpleNamespace(id=new)]
        ),
    ):
        infos = await provider.list_model_infos()
    settings = compose_settings_snapshot({"MODEL": "nvidia_nim/" + old}, {}).settings
    manager = _manager(settings)
    manager.cache_model_infos("nvidia_nim", infos)
    catalog = read_model_catalog(manager)
    assert catalog.default_model_id == "nvidia_nim/" + new
    assert [model.provider_model_ref for model in catalog.models] == [
        "nvidia_nim/" + new
    ]


@pytest.mark.asyncio
async def test_nim_exclusions_preserve_retained_metadata() -> None:
    config = make_provider_config(api_key="test-key", base_url=NVIDIA_NIM_DEFAULT_BASE)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = NvidiaNimProvider(config, admission=immediate_admission())
    retained = ProviderModelInfo(
        "nvidia/future-chat-model",
        supports_thinking=True,
        context_window_tokens=131072,
        max_output_tokens=8192,
    )
    with patch.object(
        OpenAIChatProvider,
        "list_model_infos",
        return_value=frozenset({ProviderModelInfo("01-ai/yi-large"), retained}),
    ):
        infos = await provider.list_model_infos()
    assert len(infos) == 1
    assert next(iter(infos)) is retained


@pytest.mark.asyncio
async def test_nim_exclusions_preserve_discovery_errors() -> None:
    config = make_provider_config(api_key="test-key", base_url=NVIDIA_NIM_DEFAULT_BASE)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = NvidiaNimProvider(config, admission=immediate_admission())
    with (
        patch.object(
            provider._client.models,
            "list",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(data=[SimpleNamespace(id=None)]),
        ) as mock_list,
        pytest.raises(ModelListResponseError),
    ):
        await provider.list_model_infos()
    mock_list.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider",
    [
        profiled_provider(
            "llamacpp",
            make_provider_config(
                api_key="llamacpp", base_url="http://localhost:8080/v1"
            ),
            admission=immediate_admission(),
        ),
        profiled_provider(
            "ollama",
            make_provider_config(api_key="ollama", base_url="http://localhost:11434"),
            admission=immediate_admission(),
        ),
    ],
)
async def test_local_openai_chat_providers_list_model_infos(
    provider: OpenAIChatProvider,
) -> None:
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(data=[SimpleNamespace(id="local/model")]),
    ) as mock_list:
        assert await provider.list_model_infos() == _infos("local/model")

    mock_list.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_deepseek_lists_models_from_root_endpoint() -> None:
    provider = DeepSeekProvider(
        make_provider_config(api_key="deepseek-key", base_url=DEEPSEEK_DEFAULT_BASE),
        admission=immediate_admission(),
    )
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(data=[SimpleNamespace(id="deepseek-chat")]),
    ) as mock_list:
        assert await provider.list_model_infos() == _infos("deepseek-chat")

    mock_list.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_wafer_lists_models_from_default_models_endpoint() -> None:
    provider = profiled_provider(
        "wafer",
        make_provider_config(api_key="wafer-key", base_url=WAFER_DEFAULT_BASE),
        admission=immediate_admission(),
    )
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(data=[SimpleNamespace(id="DeepSeek-V4-Pro")]),
    ) as mock_list:
        assert await provider.list_model_infos() == _infos("DeepSeek-V4-Pro")

    mock_list.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_openrouter_lists_only_tool_capable_models() -> None:
    provider = OpenRouterProvider(
        make_provider_config(
            api_key="open-router-key", base_url=OPENROUTER_DEFAULT_BASE
        ),
        admission=immediate_admission(),
    )
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(
                    id="tool-model",
                    supported_parameters=["tools", "max_tokens"],
                ),
                SimpleNamespace(
                    id="tool-choice-model",
                    supported_parameters=["tool_choice"],
                ),
                SimpleNamespace(
                    id="chat-only",
                    supported_parameters=["max_tokens", "temperature"],
                ),
                SimpleNamespace(id="missing-metadata", supported_parameters=None),
            ]
        ),
    ) as mock_list:
        assert await provider.list_model_infos() == frozenset(
            {
                ProviderModelInfo("tool-model", supports_thinking=False),
                ProviderModelInfo("tool-choice-model", supports_thinking=False),
            }
        )

    mock_list.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_openrouter_lists_tool_metadata_with_thinking_support() -> None:
    provider = OpenRouterProvider(
        make_provider_config(
            api_key="open-router-key", base_url=OPENROUTER_DEFAULT_BASE
        ),
        admission=immediate_admission(),
    )
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(
                    id="reasoning-tool-model",
                    supported_parameters=[
                        "tools",
                        "reasoning",
                        "include_reasoning",
                    ],
                ),
                SimpleNamespace(
                    id="plain-tool-model",
                    supported_parameters=["tool_choice", "include_reasoning"],
                ),
                SimpleNamespace(
                    id="chat-only",
                    supported_parameters=["reasoning", "max_tokens"],
                ),
            ]
        ),
    ):
        infos = await provider.list_model_infos()

    assert infos == frozenset(
        {
            ProviderModelInfo(
                "reasoning-tool-model",
                supports_thinking=True,
                capabilities=("chat", "thinking"),
            ),
            ProviderModelInfo("plain-tool-model", supports_thinking=False),
        }
    )


@pytest.mark.asyncio
async def test_openrouter_lists_empty_set_when_no_tool_capable_models() -> None:
    provider = OpenRouterProvider(
        make_provider_config(
            api_key="open-router-key", base_url=OPENROUTER_DEFAULT_BASE
        ),
        admission=immediate_admission(),
    )
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(id="chat-only", supported_parameters=["max_tokens"]),
                SimpleNamespace(id="missing-metadata", supported_parameters=None),
            ]
        ),
    ):
        assert await provider.list_model_infos() == frozenset()


@pytest.mark.asyncio
async def test_openrouter_model_metadata_rejects_malformed_ids() -> None:
    provider = OpenRouterProvider(
        make_provider_config(
            api_key="open-router-key", base_url=OPENROUTER_DEFAULT_BASE
        ),
        admission=immediate_admission(),
    )
    with (
        patch.object(
            provider._client.models,
            "list",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(
                data=[SimpleNamespace(supported_parameters=["tools", "reasoning"])]
            ),
        ),
        pytest.raises(ModelListResponseError, match="malformed"),
    ):
        await provider.list_model_infos()


@pytest.mark.asyncio
async def test_model_listing_rejects_malformed_payload() -> None:
    provider = profiled_provider(
        "llamacpp",
        make_provider_config(api_key="llamacpp", base_url="http://localhost:8080/v1"),
        admission=immediate_admission(),
    )
    with (
        patch.object(
            provider._client.models,
            "list",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(data=[SimpleNamespace()]),
        ),
        pytest.raises(ModelListResponseError, match="malformed"),
    ):
        await provider.list_model_infos()


@pytest.mark.asyncio
async def test_model_listing_propagates_upstream_errors() -> None:
    provider = profiled_provider(
        "llamacpp",
        make_provider_config(api_key="llamacpp", base_url="http://localhost:8080/v1"),
        admission=immediate_admission(),
    )
    with (
        patch.object(
            provider._client.models,
            "list",
            new_callable=AsyncMock,
            side_effect=RuntimeError("upstream unavailable"),
        ),
        pytest.raises(RuntimeError, match="upstream unavailable"),
    ):
        await provider.list_model_infos()


@pytest.mark.asyncio
async def test_model_listing_captures_optional_upstream_metadata() -> None:
    """Upstream context/pricing/capability fields are surfaced when present."""
    provider = profiled_provider(
        "llamacpp",
        make_provider_config(api_key="llamacpp", base_url="http://localhost:8080/v1"),
        admission=immediate_admission(),
    )
    with patch.object(
        provider._client.models,
        "list",
        new_callable=AsyncMock,
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(
                    id="rich/model",
                    context_window=128000,
                    max_output_tokens=8192,
                    vision=True,
                    tools=True,
                    pricing={"input": 0.0001, "output": 0.0002},
                ),
                SimpleNamespace(id="plain/model"),
                SimpleNamespace(
                    id="free/model",
                    pricing={"input": 0, "output": 0},
                ),
                SimpleNamespace(
                    id="negative/model",
                    pricing={"input": -0.5, "output": 0.0002},
                ),
                SimpleNamespace(
                    id="nonfinite/model",
                    pricing={"input": float("nan"), "output": float("inf")},
                ),
            ]
        ),
    ):
        infos = await provider.list_model_infos()

    rich = next(info for info in infos if info.model_id == "rich/model")
    assert rich.capabilities == ("chat", "vision", "tools")
    assert rich.pricing is not None
    assert rich.pricing.input == 0.0001
    assert rich.pricing.output == 0.0002

    # A bare id-only item keeps all optional metadata unset (backward compat).
    plain = next(info for info in infos if info.model_id == "plain/model")
    assert plain.capabilities == ()
    assert plain.pricing is None

    # Zero is a valid (free-tier) price and must be preserved per side.
    free = next(info for info in infos if info.model_id == "free/model")
    assert free.pricing is not None
    assert free.pricing.input == 0.0
    assert free.pricing.output == 0.0

    # Invalid prices are dropped per side, never published.
    negative = next(info for info in infos if info.model_id == "negative/model")
    assert negative.pricing is not None
    assert negative.pricing.input is None
    assert negative.pricing.output == 0.0002

    nonfinite = next(info for info in infos if info.model_id == "nonfinite/model")
    assert nonfinite.pricing is None


def test_capabilities_include_reasoning_inferred_from_supported_parameters() -> None:
    """OpenRouter-style ``supported_parameters`` reasoning advertises thinking."""
    infos = extract_openai_model_infos(
        {"data": [{"id": "reasoner", "supported_parameters": ["reasoning", "tools"]}]},
        provider_name="open_router",
    )
    reasoner = next(info for info in infos if info.model_id == "reasoner")
    assert reasoner.capabilities == ("chat", "thinking")


def test_pricing_ignores_overflowing_values() -> None:
    """Values too large for a float are dropped instead of raising."""
    infos = extract_openai_model_infos(
        {"data": [{"id": "huge", "pricing": {"input": 10**400, "output": 0.5}}]},
        provider_name="test",
    )
    huge = next(info for info in infos if info.model_id == "huge")
    assert huge.pricing is not None
    assert huge.pricing.input is None
    assert huge.pricing.output == 0.5


def test_tool_capable_extractor_surfaces_pricing_and_capabilities() -> None:
    """OpenRouter's tool-capable extractor keeps pricing/capability metadata."""
    infos = extract_tool_capable_model_infos(
        {
            "data": [
                {
                    "id": "openai/gpt-x",
                    "supported_parameters": ["tools", "reasoning"],
                    "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                },
                {
                    "id": "openai/gpt-free",
                    "supported_parameters": ["tools"],
                    "pricing": {"prompt": "0", "completion": "free"},
                },
            ]
        },
        provider_name="open_router",
    )
    by_id = {info.model_id: info for info in infos}

    info = by_id["openai/gpt-x"]
    assert info.capabilities == ("chat", "thinking")
    assert info.pricing is not None
    # OpenRouter advertises USD per token; PCM publishes USD per 1K tokens.
    assert info.pricing.input == pytest.approx(0.001)
    assert info.pricing.output == pytest.approx(0.002)

    # Malformed sides are dropped individually; zero remains a valid price.
    free = by_id["openai/gpt-free"]
    assert free.pricing is not None
    assert free.pricing.input == 0.0
    assert free.pricing.output is None


def test_pricing_accepts_decimal_strings_without_scaling_generic_models() -> None:
    """Generic extractors parse decimal-string prices in their published units."""
    infos = extract_openai_model_infos(
        {
            "data": [
                {"id": "stringy", "pricing": {"input": "0.0001", "output": "0.0002"}}
            ]
        },
        provider_name="test",
    )
    stringy = next(info for info in infos if info.model_id == "stringy")
    assert stringy.pricing is not None
    assert stringy.pricing.input == pytest.approx(0.0001)
    assert stringy.pricing.output == pytest.approx(0.0002)


def test_pricing_rejects_malformed_and_overflowing_strings() -> None:
    """Non-numeric and non-finite string prices are dropped, never raising."""
    infos = extract_openai_model_infos(
        {
            "data": [
                {"id": "malformed", "pricing": {"input": "free", "output": ""}},
                {"id": "overflow", "pricing": {"input": "1e400", "output": "0.5"}},
            ]
        },
        provider_name="test",
    )
    by_id = {info.model_id: info for info in infos}
    assert by_id["malformed"].pricing is None
    overflow = by_id["overflow"]
    assert overflow.pricing is not None
    assert overflow.pricing.input is None
    assert overflow.pricing.output == 0.5


class FakeProvider(BaseProvider):
    def __init__(
        self,
        model_infos: frozenset[ProviderModelInfo] = frozenset(),
        *,
        error: BaseException | None = None,
        started: asyncio.Event | None = None,
        peer_started: asyncio.Event | None = None,
    ):
        super().__init__(
            make_provider_config(api_key="test", base_url="https://test.invalid")
        )
        self._model_infos = model_infos
        self._error = error
        self._started = started
        self._peer_started = peer_started
        self.cleaned = False
        self.model_list_calls = 0

    async def cleanup(self) -> None:
        self.cleaned = True

    async def _before_model_list(self) -> None:
        self.model_list_calls += 1
        if self._started is not None:
            self._started.set()
        if self._peer_started is not None:
            await self._peer_started.wait()
        if self._error is not None:
            raise self._error

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        await self._before_model_list()
        return self._model_infos

    async def stream_messages(
        self, request: Any, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        if False:
            yield StreamOutput(("",))

    async def stream_responses(
        self, request: Any, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        if False:
            yield StreamOutput(("",))


@pytest.mark.asyncio
async def test_runtime_warm_caches_all_referenced_provider_models() -> None:
    settings = _settings(
        model_fallbacks=(ModelFallback(model="open_router/anthropic/claude-opus"),),
        NVIDIA_NIM_API_KEY="nim-key",
        OPENROUTER_API_KEY="open-router-key",
    )
    nim = FakeProvider(_infos("nim-model"))
    router = FakeProvider(_infos("anthropic/claude-opus"))
    runtime = _manager(
        settings,
        {
            "nvidia_nim": nim,
            "open_router": router,
        },
    )

    result = await runtime.refresh_model_list_cache()

    assert result.refreshed_provider_ids == ("nvidia_nim", "open_router")
    assert result.failed_provider_ids == ()
    assert runtime.cached_model_ids() == {
        "nvidia_nim": frozenset({"nim-model"}),
        "open_router": frozenset({"anthropic/claude-opus"}),
    }
    assert nim.model_list_calls == 1
    assert router.model_list_calls == 1


@pytest.mark.asyncio
async def test_runtime_warm_treats_model_lists_as_discovery_metadata() -> None:
    settings = _settings(
        model_sonnet="nvidia_nim/nim-model",
        NVIDIA_NIM_API_KEY="nim-key",
    )
    runtime = _manager(
        settings,
        {"nvidia_nim": FakeProvider(_infos("different-model"))},
    )

    result = await runtime.refresh_model_list_cache()

    assert result.refreshed_provider_ids == ("nvidia_nim",)
    assert result.failed_provider_ids == ()
    assert runtime.cached_model_ids() == {"nvidia_nim": frozenset({"different-model"})}


@pytest.mark.asyncio
async def test_runtime_warm_reports_query_failures_without_blocking() -> None:
    settings = _settings(
        model_opus="open_router/anthropic/claude-opus",
        NVIDIA_NIM_API_KEY="nim-key",
        OPENROUTER_API_KEY="open-router-key",
    )
    runtime = _manager(
        settings,
        {
            "nvidia_nim": FakeProvider(_infos("nim-model")),
            "open_router": FakeProvider(
                error=ModelListResponseError("bad model-list shape")
            ),
        },
    )

    with patch("free_claude_code.runtime.provider_manager.logger.warning") as warning:
        result = await runtime.refresh_model_list_cache()

    assert result.refreshed_provider_ids == ("nvidia_nim",)
    assert result.failed_provider_ids == ("open_router",)
    assert runtime.cached_model_ids() == {"nvidia_nim": frozenset({"nim-model"})}
    logged = " ".join(
        str(arg)
        for call in warning.call_args_list
        for arg in positional_arguments(call)
    )
    assert "open_router" in logged
    assert "The provider returned an invalid model list." in logged
    assert "bad model-list shape" not in logged


@pytest.mark.asyncio
async def test_runtime_warm_queries_referenced_providers_concurrently() -> None:
    nim_started = asyncio.Event()
    router_started = asyncio.Event()
    settings = _settings(model_opus="open_router/anthropic/claude-opus")
    runtime = _manager(
        settings,
        {
            "nvidia_nim": FakeProvider(
                _infos("nim-model"),
                started=nim_started,
                peer_started=router_started,
            ),
            "open_router": FakeProvider(
                _infos("anthropic/claude-opus"),
                started=router_started,
                peer_started=nim_started,
            ),
        },
    )

    await asyncio.wait_for(runtime.refresh_model_list_cache(), timeout=1.0)


@pytest.mark.asyncio
async def test_startup_discovery_queries_each_successful_provider_once() -> None:
    settings = _settings(
        NVIDIA_NIM_API_KEY="nim-key",
        OPENROUTER_API_KEY="open-router-key",
    )
    nim = FakeProvider(_infos("nim-model"))
    router = FakeProvider(_infos("anthropic/claude-sonnet"))
    runtime = _manager(
        settings,
        {"nvidia_nim": nim, "open_router": router},
    )

    await runtime.refresh_model_list_cache()
    runtime.start_model_list_refresh()
    refresh_task = runtime._current.refresh_task
    assert refresh_task is not None
    await refresh_task

    assert nim.model_list_calls == 1
    assert router.model_list_calls == 1
    assert runtime.cached_model_ids() == {
        "nvidia_nim": frozenset({"nim-model"}),
        "open_router": frozenset({"anthropic/claude-sonnet"}),
    }


@pytest.mark.asyncio
async def test_failed_startup_discovery_remains_eligible_for_explicit_refresh() -> None:
    settings = _settings(NVIDIA_NIM_API_KEY="nim-key")
    nim = FakeProvider(error=RuntimeError("upstream unavailable"))
    runtime = _manager(settings, {"nvidia_nim": nim})

    warm_result = await runtime.refresh_model_list_cache()
    await runtime.refresh_model_list_cache()

    assert warm_result.failed_provider_ids == ("nvidia_nim",)
    assert nim.model_list_calls == 2
    assert runtime.cached_model_ids() == {}


@pytest.mark.asyncio
async def test_runtime_refresh_model_list_cache_uses_configured_remote_keys_and_all_locals() -> (
    None
):
    settings = _settings(
        model="lmstudio/local-qwen",
        OPENROUTER_API_KEY="open-router-key",
    )
    runtime = _manager(
        settings,
        {
            "open_router": FakeProvider(_infos("anthropic/claude-sonnet")),
            "lmstudio": FakeProvider(_infos("local-qwen")),
            "ollama": FakeProvider(_infos("llama3.1")),
        },
    )

    result = await runtime.refresh_model_list_cache()

    assert runtime.cached_model_ids() == {
        "open_router": frozenset({"anthropic/claude-sonnet"}),
        "lmstudio": frozenset({"local-qwen"}),
        "ollama": frozenset({"llama3.1"}),
    }
    assert result.refreshed_provider_ids == ("lmstudio", "open_router", "ollama")
    assert result.failed_provider_ids == ()


@pytest.mark.asyncio
async def test_runtime_refresh_model_list_cache_treats_vertex_project_as_configuration() -> (
    None
):
    settings = _settings(
        model="nvidia_nim/nim-model",
        VERTEX_PROJECT_ID="vertex-project",
    )
    runtime = _manager(
        settings,
        {"vertex": FakeProvider(_infos("google/gemini-3.5-flash"))},
    )

    result = await runtime.refresh_model_list_cache()

    assert runtime.cached_model_ids() == {
        "vertex": frozenset({"google/gemini-3.5-flash"})
    }
    assert result.refreshed_provider_ids == ("vertex",)
    assert result.failed_provider_ids == ("nvidia_nim",)


@pytest.mark.asyncio
async def test_runtime_refresh_model_list_cache_keeps_prior_cache_on_failure() -> None:
    settings = _settings(
        model="nvidia_nim/cached-model",
        NVIDIA_NIM_API_KEY="nim-key",
    )
    runtime = _manager(
        settings,
        {"nvidia_nim": FakeProvider(error=RuntimeError("upstream down"))},
    )
    runtime.cache_model_infos(
        "nvidia_nim",
        {ProviderModelInfo("cached-model")},
    )

    result = await runtime.refresh_model_list_cache()

    assert runtime.cached_model_ids() == {"nvidia_nim": frozenset({"cached-model"})}
    assert result.refreshed_provider_ids == ()
    assert result.failed_provider_ids == ("nvidia_nim",)


def test_runtime_metadata_cache_exposes_ids_and_prefixed_infos() -> None:
    cache = ProviderModelCache()
    cache.cache_model_infos(
        "open_router",
        {
            ProviderModelInfo("reasoning-model", supports_thinking=True),
            ProviderModelInfo("plain-model", supports_thinking=False),
        },
    )

    assert cache.cached_model_ids() == {
        "open_router": frozenset({"reasoning-model", "plain-model"})
    }
    assert cache.cached_model_info(
        "open_router", "reasoning-model"
    ) == ProviderModelInfo("reasoning-model", supports_thinking=True)
    assert cache.cached_model_info("open_router", "plain-model") == ProviderModelInfo(
        "plain-model", supports_thinking=False
    )
    assert cache.cached_prefixed_model_infos() == (
        ProviderModelInfo("open_router/plain-model", supports_thinking=False),
        ProviderModelInfo("open_router/reasoning-model", supports_thinking=True),
    )


def test_runtime_metadata_cache_enforces_replaced_provider_scope() -> None:
    cache = ProviderModelCache({"open_router", "lmstudio"})
    cache.cache_model_infos("open_router", _infos("old-model"))
    cache.cache_model_infos("lmstudio", _infos("local-model"))

    cache.set_available_providers({"deepseek", "lmstudio"})
    cache.cache_model_infos("open_router", _infos("late-old-model"))
    cache.cache_model_infos("deepseek", _infos("new-model"))

    assert cache.cached_model_ids() == {
        "deepseek": frozenset({"new-model"}),
        "lmstudio": frozenset({"local-model"}),
    }


def test_runtime_metadata_cache_keeps_unknown_thinking_support() -> None:
    cache = ProviderModelCache()
    cache.cache_model_infos("open_router", _infos("plain-model"))

    assert cache.cached_model_ids() == {"open_router": frozenset({"plain-model"})}
    assert cache.cached_model_info("open_router", "plain-model") == ProviderModelInfo(
        "plain-model"
    )
    assert cache.cached_prefixed_model_infos() == (
        ProviderModelInfo("open_router/plain-model", supports_thinking=None),
    )


def test_runtime_cached_prefixed_model_infos_are_deterministic() -> None:
    cache = ProviderModelCache()
    cache.cache_model_infos("deepseek", _infos("deepseek-chat"))
    cache.cache_model_infos("open_router", _infos("z-model", "a-model"))

    assert cache.cached_prefixed_model_infos() == (
        ProviderModelInfo("open_router/a-model"),
        ProviderModelInfo("open_router/z-model"),
        ProviderModelInfo("deepseek/deepseek-chat"),
    )
