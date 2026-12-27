import asyncio
import gc
import subprocess
import sys
from typing import Never
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from openai import AsyncOpenAI

from free_claude_code.application.errors import (
    ApplicationUnavailableError,
    UnknownProviderError,
)
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import (
    AGNES_DEFAULT_BASE,
    ATLASCLOUD_DEFAULT_BASE,
    BEDROCK_DEFAULT_BASE,
    CHEAPERINFERENCE_DEFAULT_BASE,
    CHUTES_DEFAULT_BASE,
    CLINE_DEFAULT_BASE,
    COHERE_DEFAULT_BASE,
    DEEPINFRA_DEFAULT_BASE,
    EXPERIENTIAL_DEFAULT_BASE,
    FEATHERLESS_DEFAULT_BASE,
    HUGGINGFACE_DEFAULT_BASE,
    KIMI_CODE_DEFAULT_BASE,
    LLM7_DEFAULT_BASE,
    MINIMAX_DEFAULT_BASE,
    NEBIUS_DEFAULT_BASE,
    OLLAMA_CLOUD_DEFAULT_BASE,
    OPPER_DEFAULT_BASE,
    ORCAROUTER_DEFAULT_BASE,
    POOLSIDE_DEFAULT_BASE,
    PROVIDER_CATALOG,
    QWENCLOUD_CODING_DEFAULT_BASE,
    QWENCLOUD_DEFAULT_BASE,
    SCALEWAY_DEFAULT_BASE,
    SILICONFLOW_DEFAULT_BASE,
    SUPPORTED_PROVIDER_IDS,
    TOGETHER_DEFAULT_BASE,
    VERCEL_AI_GATEWAY_DEFAULT_BASE,
    WANDB_INFERENCE_DEFAULT_BASE,
    XAI_DEFAULT_BASE,
    XKIRO_DEFAULT_BASE,
    ZAI_API_DEFAULT_BASE,
    ZAI_CODING_DEFAULT_BASE,
    ZENMUX_DEFAULT_BASE,
)
from free_claude_code.config.settings import Settings
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderAdmissionController,
)
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.alibaba_cloud import AlibabaCloudProvider
from free_claude_code.providers.anthropic import AnthropicProvider
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.cloudflare import CloudflareProvider
from free_claude_code.providers.deepseek import DeepSeekProvider
from free_claude_code.providers.gemini import GeminiProvider
from free_claude_code.providers.github_copilot.provider import GitHubCopilotProvider
from free_claude_code.providers.groq import GroqProvider
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.kilo import KiloProvider
from free_claude_code.providers.lmstudio import LMStudioProvider
from free_claude_code.providers.mistral import MistralProvider
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.providers.open_router import OpenRouterProvider
from free_claude_code.providers.openai_api import OpenAIAPIProvider
from free_claude_code.providers.openai_chat import (
    OPENAI_CHAT_PROFILES,
    OpenAIChatBehavior,
    OpenAIChatProvider,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_chat.client import create_chat_client
from free_claude_code.providers.openai_codex.provider import OpenAICodexProvider
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport
from free_claude_code.providers.opencode import OpenCodeProvider
from free_claude_code.providers.runtime import (
    ProviderRuntime,
    build_provider_config,
    create_provider,
)
from free_claude_code.providers.vertex import VertexProvider
from tests.assertions import cancel_and_assert_cancelled
from tests.local_http_support import loopback_http_server, set_environment_proxy
from tests.providers.admission_support import capture_bindings
from tests.providers.support import make_provider_config

_BASE_ENV: dict[str, object] = {
    "MODEL": "nvidia_nim/meta/llama3",
    "OPENAI_API_KEY": "test_openai_api_key",
    "AZURE_OPENAI_API_KEY": "test_azure_openai_key",
    "AZURE_OPENAI_BASE_URL": "https://test-resource.openai.azure.com/openai/v1/",
    "NVIDIA_NIM_API_KEY": "test_key",
    "OPENROUTER_API_KEY": "test_openrouter_key",
    "XAI_API_KEY": "test_xai_key",
    "ANTHROPIC_API_KEY": "test_anthropic_key",
    "ANTHROPIC_WORKSPACE_ID": "workspace",
    "ALIBABA_CLOUD_API_KEY": "test_alibaba_key",
    "QWENCLOUD_API_KEY": "test_qwencloud_key",
    "QWENCLOUD_CODING_API_KEY": "test_qwencloud_coding_key",
    "TOGETHER_API_KEY": "test_together_key",
    "DEEPINFRA_API_KEY": "test_deepinfra_key",
    "SILICONFLOW_API_KEY": "test_siliconflow_key",
    "NEBIUS_API_KEY": "test_nebius_key",
    "SCW_SECRET_KEY": "test_scw_key",
    "OPPER_API_KEY": "test_opper_key",
    "CHUTES_API_KEY": "test_chutes_key",
    "FEATHERLESS_API_KEY": "test_featherless_key",
    "MISTRAL_API_KEY": "test_mistral_key",
    "CODESTRAL_API_KEY": "test_codestral_key",
    "DEEPSEEK_API_KEY": "test_deepseek_key",
    "WAFER_API_KEY": "test_wafer_key",
    "MINIMAX_API_KEY": "test_minimax_key",
    "OPENCODE_API_KEY": "test_opencode_key",
    "AI_GATEWAY_API_KEY": "test_vercel_key",
    "AWS_BEARER_TOKEN_BEDROCK": "test_bedrock_key",
    "BEDROCK_BASE_URL": BEDROCK_DEFAULT_BASE,
    "HUGGINGFACE_API_KEY": "test_huggingface_key",
    "COHERE_API_KEY": "test_cohere_key",
    "ZAI_API_KEY": "test_zai_key",
    "TOKENROUTER_API_KEY": "test_tokenrouter_key",
    "NARAROUTE_API_KEY": "test_nararoute_key",
    "AGNES_API_KEY": "test_agnes_key",
    "ZENMUX_API_KEY": "test_zenmux_key",
    "WANDB_API_KEY": "test_wandb_key",
    "LM_STUDIO_BASE_URL": "http://localhost:1234/v1",
    "LLAMACPP_BASE_URL": "http://localhost:8080/v1",
    "OLLAMA_BASE_URL": "http://localhost:11434",
    "OLLAMA_API_KEY": "test_ollama_cloud_key",
    "POOLSIDE_API_KEY": "test_poolside_key",
    "LLM7_API_KEY": "test_llm7_key",
    "LIGHTNING_API_KEY": "test_lightning_key",
    "EXPLABS_API_KEY": "test_experiential_key",
    "CHEAPER_INFERENCE_API_KEY": "test_cheaperinference_key",
    "ORCAROUTER_API_KEY": "test_orcarouter_key",
    "ATLASCLOUD_API_KEY": "test_atlascloud_key",
    "XKIRO_API_KEY": "test_xkiro_key",
    "KIMI_API_KEY": "test_kimi_key",
    "KIMI_CODE_API_KEY": "test_kimi_code_key",
    "FIREWORKS_API_KEY": "test_fireworks_key",
    "NOVITA_API_KEY": "test_novita_key",
    "CLOUDFLARE_API_TOKEN": "test_cloudflare_token",
    "CLOUDFLARE_ACCOUNT_ID": "test_cloudflare_account",
    "VERTEX_PROJECT_ID": "test-vertex-project",
    "VERTEX_LOCATION": "global",
    "KILO_API_KEY": "test_kilo_key",
    "PROVIDER_RATE_LIMIT": 40,
    "PROVIDER_RATE_WINDOW": 60,
    "PROVIDER_MAX_CONCURRENCY": 5,
    "PROVIDER_MAX_ATTEMPTS": 5,
    "HTTP_READ_TIMEOUT": 300.0,
    "HTTP_WRITE_TIMEOUT": 10.0,
    "HTTP_CONNECT_TIMEOUT": 10.0,
    "LOG_RAW_SSE_EVENTS": False,
    "LOG_API_ERROR_TRACEBACKS": False,
}


def _make_settings(**overrides: object) -> Settings:
    return settings_from_env(_BASE_ENV | overrides)


def test_importing_runtime_does_not_eager_load_other_adapters() -> None:
    """Runtime metadata must not import every provider adapter up front."""
    code = (
        "import sys\n"
        "import free_claude_code.providers.runtime\n"
        "assert 'free_claude_code.providers.open_router' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr if proc.stderr != "" else proc.stdout


def test_provider_catalog_covers_advertised_provider_ids() -> None:
    assert set(PROVIDER_CATALOG) == set(SUPPORTED_PROVIDER_IDS)
    assert set(OPENAI_CHAT_PROFILES) < set(PROVIDER_CATALOG)
    for descriptor in PROVIDER_CATALOG.values():
        assert descriptor.provider_id != ""


def test_ollama_descriptor_uses_local_openai_endpoint_semantics() -> None:
    descriptor = PROVIDER_CATALOG["ollama"]

    assert descriptor.default_base_url == "http://localhost:11434"
    assert descriptor.local is True


@pytest.mark.parametrize("provider_id", ["lmstudio", "llamacpp", "ollama"])
def test_local_provider_config_marks_local(provider_id: str) -> None:
    config = build_provider_config(PROVIDER_CATALOG[provider_id], _make_settings())

    assert config.local is True


def test_remote_provider_config_is_not_local() -> None:
    config = build_provider_config(PROVIDER_CATALOG["ollama_cloud"], _make_settings())

    assert config.local is False


@pytest.mark.asyncio
async def test_local_provider_discovery_bypasses_environment_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        loopback_http_server(payload={"data": [{"id": "local-model"}]}) as (
            local_url,
            local_hits,
        ),
        loopback_http_server(status_code=502) as (proxy_url, proxy_hits),
    ):
        set_environment_proxy(monkeypatch, proxy_url)
        settings = _make_settings(OLLAMA_BASE_URL=local_url)
        provider = await create_provider(
            "ollama",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )
        try:
            infos = await provider.list_model_infos()
        finally:
            await provider.cleanup()

    assert {info.model_id for info in infos} == {"local-model"}
    assert local_hits == ["/v1/models"]
    assert proxy_hits == []


@pytest.mark.asyncio
async def test_nonlocal_chat_client_uses_environment_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with loopback_http_server(payload={"data": [{"id": "remote-model"}]}) as (
        proxy_url,
        proxy_hits,
    ):
        set_environment_proxy(monkeypatch, proxy_url)
        config = make_provider_config(
            api_key="test-key", base_url="http://provider.invalid/v1"
        )
        client = create_chat_client(
            config, base_url=config.base_url, provider_name="REMOTE"
        )
        try:
            models = await client.models.list()
        finally:
            await client.close()

    assert [model.id for model in models.data] == ["remote-model"]
    assert proxy_hits == ["http://provider.invalid/v1/models"]


def test_ollama_cloud_descriptor_uses_direct_authenticated_endpoint() -> None:
    descriptor = PROVIDER_CATALOG["ollama_cloud"]

    assert descriptor.default_base_url == OLLAMA_CLOUD_DEFAULT_BASE
    assert descriptor.credential_env == "OLLAMA_API_KEY"
    assert descriptor.base_url_env is None
    assert descriptor.local is False


def test_ollama_cloud_provider_config_uses_key_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["ollama_cloud"]
    settings = _make_settings(
        OLLAMA_API_KEY="ollama-cloud-token",
        OLLAMA_CLOUD_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)

    assert config.api_key == "ollama-cloud-token"
    assert config.base_url == OLLAMA_CLOUD_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"


@pytest.mark.asyncio
async def test_poolside_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["poolside"]
    settings = _make_settings(
        POOLSIDE_API_KEY="poolside-token",
        POOLSIDE_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "poolside",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Poolside AI"
    assert descriptor.credential_env == "POOLSIDE_API_KEY"
    assert descriptor.credential_url == "https://platform.poolside.ai/"
    assert descriptor.default_base_url == POOLSIDE_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "POOLSIDE_PROXY"
    assert config.api_key == "poolside-token"
    assert config.base_url == POOLSIDE_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_llm7_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["llm7"]
    settings = _make_settings(
        LLM7_API_KEY="llm7-token",
        LLM7_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "llm7",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "LLM7.io"
    assert descriptor.credential_env == "LLM7_API_KEY"
    assert descriptor.credential_url == "https://dash.llm7.io/"
    assert descriptor.default_base_url == LLM7_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "LLM7_PROXY"
    assert config.api_key == "llm7-token"
    assert config.base_url == LLM7_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_experiential_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["experiential"]
    settings = _make_settings(
        EXPLABS_API_KEY="experiential-token",
        EXPLABS_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "experiential",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Experiential Labs"
    assert descriptor.credential_env == "EXPLABS_API_KEY"
    assert (
        descriptor.credential_url
        == "https://platform.experientiallabs.ai/settings/api-keys"
    )
    assert descriptor.default_base_url == EXPERIENTIAL_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "EXPLABS_PROXY"
    assert config.api_key == "experiential-token"
    assert config.base_url == EXPERIENTIAL_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_cheaperinference_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["cheaperinference"]
    settings = _make_settings(
        CHEAPER_INFERENCE_API_KEY="ci_live_token",
        CHEAPER_INFERENCE_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "cheaperinference",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Cheaper Inference"
    assert descriptor.credential_env == "CHEAPER_INFERENCE_API_KEY"
    assert descriptor.credential_url == "https://cheaperinference.com/signup"
    assert descriptor.default_base_url == CHEAPERINFERENCE_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "CHEAPER_INFERENCE_PROXY"
    assert config.api_key == "ci_live_token"
    assert config.base_url == "https://api.cheaperinference.com/v1"
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_orcarouter_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["orcarouter"]
    settings = _make_settings(
        ORCAROUTER_API_KEY="orcarouter-token",
        ORCAROUTER_BASE_URL="https://unused.example/v1",
        ORCAROUTER_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "orcarouter",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "OrcaRouter"
    assert descriptor.credential_env == "ORCAROUTER_API_KEY"
    assert descriptor.credential_url == "https://www.orcarouter.ai/console"
    assert descriptor.default_base_url == ORCAROUTER_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "ORCAROUTER_PROXY"
    assert config.api_key == "orcarouter-token"
    assert config.base_url == ORCAROUTER_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_atlascloud_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["atlascloud"]
    settings = _make_settings(
        ATLASCLOUD_API_KEY="atlascloud-token",
        ATLASCLOUD_BASE_URL="https://unused.example/v1",
        ATLASCLOUD_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "atlascloud",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Atlas Cloud"
    assert descriptor.credential_env == "ATLASCLOUD_API_KEY"
    assert descriptor.credential_url == "https://console.atlascloud.ai/api-keys"
    assert descriptor.default_base_url == ATLASCLOUD_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "ATLASCLOUD_PROXY"
    assert config.api_key == "atlascloud-token"
    assert config.base_url == ATLASCLOUD_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_xai_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["xai"]
    settings = _make_settings(
        XAI_API_KEY="xai-token",
        XAI_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "xai",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "xAI (Grok)"
    assert descriptor.credential_env == "XAI_API_KEY"
    assert config.api_key == "xai-token"
    assert config.base_url == XAI_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_qwencloud_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["qwencloud"]
    settings = _make_settings(
        QWENCLOUD_API_KEY="qwencloud-token",
        QWENCLOUD_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "qwencloud",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "QwenCloud Token Plan"
    assert descriptor.credential_env == "QWENCLOUD_API_KEY"
    assert config.api_key == "qwencloud-token"
    assert config.base_url == QWENCLOUD_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_cline_pass_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["cline_pass"]
    settings = _make_settings(
        CLINE_API_KEY="cline-programmatic-token",
        CLINE_PASS_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "cline_pass",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "ClinePass"
    assert descriptor.credential_env == "CLINE_API_KEY"
    assert descriptor.credential_url == "https://app.cline.bot"
    assert descriptor.base_url_env is None
    assert config.api_key == "cline-programmatic-token"
    assert config.base_url == CLINE_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)
    assert provider.profile.provider_name == "CLINE_PASS"


@pytest.mark.asyncio
async def test_qwencloud_coding_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["qwencloud_coding"]
    settings = _make_settings(
        QWENCLOUD_CODING_API_KEY="qwencloud-coding-token",
        QWENCLOUD_CODING_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "qwencloud_coding",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "QwenCloud Coding Plan"
    assert descriptor.credential_env == "QWENCLOUD_CODING_API_KEY"
    assert config.api_key == "qwencloud-coding-token"
    assert config.base_url == QWENCLOUD_CODING_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_together_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["together"]
    settings = _make_settings(
        TOGETHER_API_KEY="together-token",
        TOGETHER_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "together",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Together AI"
    assert descriptor.credential_env == "TOGETHER_API_KEY"
    assert config.api_key == "together-token"
    assert config.base_url == TOGETHER_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_deepinfra_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["deepinfra"]
    settings = _make_settings(
        DEEPINFRA_API_KEY="deepinfra-token",
        DEEPINFRA_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "deepinfra",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "DeepInfra"
    assert descriptor.credential_env == "DEEPINFRA_API_KEY"
    assert config.api_key == "deepinfra-token"
    assert config.base_url == DEEPINFRA_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_siliconflow_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["siliconflow"]
    settings = _make_settings(
        SILICONFLOW_API_KEY="siliconflow-token",
        SILICONFLOW_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "siliconflow",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "SiliconFlow"
    assert descriptor.credential_env == "SILICONFLOW_API_KEY"
    assert descriptor.base_url_env is None
    assert config.api_key == "siliconflow-token"
    assert config.base_url == SILICONFLOW_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_nebius_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["nebius"]
    settings = _make_settings(
        NEBIUS_API_KEY="nebius-token",
        NEBIUS_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "nebius",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Nebius Token Factory"
    assert descriptor.credential_env == "NEBIUS_API_KEY"
    assert descriptor.credential_url == (
        "https://tokenfactory.nebius.com/project/api-keys"
    )
    assert descriptor.base_url_env is None
    assert config.api_key == "nebius-token"
    assert config.base_url == NEBIUS_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_scaleway_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["scaleway"]
    settings = _make_settings(
        SCW_SECRET_KEY="scw-token",
        SCW_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "scaleway",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Scaleway"
    assert descriptor.credential_env == "SCW_SECRET_KEY"
    assert descriptor.credential_url == "https://console.scaleway.com/iam/api-keys"
    assert descriptor.base_url_env is None
    assert config.api_key == "scw-token"
    assert config.base_url == SCALEWAY_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_opper_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["opper"]
    settings = _make_settings(
        OPPER_API_KEY="opper-token",
        OPPER_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "opper",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Opper"
    assert descriptor.credential_env == "OPPER_API_KEY"
    assert descriptor.credential_url == "https://platform.opper.ai/"
    assert descriptor.base_url_env is None
    assert config.api_key == "opper-token"
    assert config.base_url == OPPER_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_chutes_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["chutes"]
    settings = _make_settings(
        CHUTES_API_KEY="chutes-token",
        CHUTES_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "chutes",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Chutes"
    assert descriptor.credential_env == "CHUTES_API_KEY"
    assert descriptor.credential_url == (
        "https://chutes.ai/docs/getting-started/authentication"
    )
    assert descriptor.base_url_env is None
    assert config.api_key == "chutes-token"
    assert config.base_url == CHUTES_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_featherless_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["featherless"]
    settings = _make_settings(
        FEATHERLESS_API_KEY="featherless-token",
        FEATHERLESS_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "featherless",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Featherless AI"
    assert descriptor.credential_env == "FEATHERLESS_API_KEY"
    assert descriptor.credential_url == "https://featherless.ai/account/api-keys"
    assert descriptor.base_url_env is None
    assert config.api_key == "featherless-token"
    assert config.base_url == FEATHERLESS_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_agnes_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["agnes"]
    settings = _make_settings(
        AGNES_API_KEY="agnes-token",
        AGNES_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "agnes",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Agnes AI"
    assert descriptor.credential_env == "AGNES_API_KEY"
    assert descriptor.base_url_env is None
    assert config.api_key == "agnes-token"
    assert config.base_url == AGNES_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_zenmux_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["zenmux"]
    settings = _make_settings(
        ZENMUX_API_KEY="zenmux-token",
        ZENMUX_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "zenmux",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "ZenMux"
    assert descriptor.credential_env == "ZENMUX_API_KEY"
    assert descriptor.base_url_env is None
    assert config.api_key == "zenmux-token"
    assert config.base_url == ZENMUX_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


@pytest.mark.asyncio
async def test_wandb_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["wandb"]
    settings = _make_settings(
        WANDB_API_KEY="wandb-token",
        WANDB_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "wandb",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "W&B Inference"
    assert descriptor.credential_env == "WANDB_API_KEY"
    assert descriptor.credential_url == "https://wandb.ai/settings"
    assert descriptor.base_url_env is None
    assert config.api_key == "wandb-token"
    assert config.base_url == WANDB_INFERENCE_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


def test_bedrock_provider_config_uses_regional_base_key_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["bedrock"]
    settings = _make_settings(
        AWS_BEARER_TOKEN_BEDROCK="bedrock-token",
        BEDROCK_BASE_URL="https://bedrock-mantle.eu-west-1.api.aws/v1",
        BEDROCK_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)

    assert descriptor.credential_env == "AWS_BEARER_TOKEN_BEDROCK"
    assert descriptor.default_base_url == BEDROCK_DEFAULT_BASE
    assert config.api_key == "bedrock-token"
    assert config.base_url == "https://bedrock-mantle.eu-west-1.api.aws/v1"
    assert config.proxy == "http://proxy.test:8080"


def test_azure_openai_provider_config_uses_resource_base_key_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["azure_openai"]
    settings = _make_settings(
        AZURE_OPENAI_API_KEY="azure-token",
        AZURE_OPENAI_BASE_URL=("https://resource.openai.azure.com/openai/v1/"),
        AZURE_OPENAI_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)

    assert descriptor.default_base_url is None
    assert descriptor.configuration_envs() == (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_BASE_URL",
    )
    assert config.api_key == "azure-token"
    assert config.base_url == "https://resource.openai.azure.com/openai/v1/"
    assert config.proxy == "http://proxy.test:8080"


def test_azure_openai_provider_config_reports_missing_resource_url() -> None:
    descriptor = PROVIDER_CATALOG["azure_openai"]

    with pytest.raises(
        ApplicationUnavailableError,
        match="AZURE_OPENAI_BASE_URL is not set",
    ):
        _ = build_provider_config(
            descriptor,
            _make_settings(
                AZURE_OPENAI_API_KEY="azure-token",
                AZURE_OPENAI_BASE_URL="",
            ),
        )


@pytest.mark.parametrize(
    ("provider_id", "expected_api_key"),
    [
        ("lmstudio", "lm-studio"),
        ("llamacpp", "llamacpp"),
        ("ollama", "ollama"),
    ],
)
@pytest.mark.asyncio
async def test_local_provider_factory_resolves_catalog_static_credential(
    provider_id: str,
    expected_api_key: str,
) -> None:
    descriptor = PROVIDER_CATALOG[provider_id]
    settings = _make_settings()

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI") as sdk:
        provider = await create_provider(
            provider_id,
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert config.api_key == expected_api_key
    assert isinstance(provider, OpenAIChatProvider)
    assert sdk.call_args.kwargs["api_key"] == expected_api_key


def test_zai_coding_descriptor_uses_fixed_cloud_base_url() -> None:
    descriptor = PROVIDER_CATALOG["zai"]

    assert descriptor.display_name == "Z.ai Coding Plan"
    assert descriptor.default_base_url == ZAI_CODING_DEFAULT_BASE
    assert descriptor.base_url_env is None


def test_zai_provider_config_ignores_stale_base_url_setting() -> None:
    descriptor = PROVIDER_CATALOG["zai"]

    config = build_provider_config(
        descriptor,
        _make_settings(ZAI_BASE_URL="https://custom.zai.invalid/v1"),
    )

    assert config.base_url == ZAI_CODING_DEFAULT_BASE


@pytest.mark.asyncio
async def test_zai_api_provider_config_uses_shared_key_general_base_and_own_proxy() -> (
    None
):
    descriptor = PROVIDER_CATALOG["zai_api"]
    settings = _make_settings(
        ZAI_API_KEY="shared-zai-key",
        ZAI_API_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "zai_api",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "Z.ai API"
    assert descriptor.credential_env == "ZAI_API_KEY"
    assert descriptor.default_base_url == ZAI_API_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "ZAI_API_PROXY"
    assert config.api_key == "shared-zai-key"
    assert config.base_url == ZAI_API_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)
    assert provider.profile.provider_name == "ZAI_API"


def test_minimax_descriptor_uses_expected_endpoint_and_credential() -> None:
    descriptor = PROVIDER_CATALOG["minimax"]

    assert descriptor.default_base_url == MINIMAX_DEFAULT_BASE
    assert descriptor.credential_env == "MINIMAX_API_KEY"


def test_kimi_code_provider_config_uses_subscription_key_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["kimi_code"]
    settings = _make_settings(
        KIMI_CODE_API_KEY="subscription-token",
        KIMI_CODE_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)

    assert descriptor.credential_env == "KIMI_CODE_API_KEY"
    assert config.api_key == "subscription-token"
    assert config.base_url == KIMI_CODE_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"


def test_cloudflare_descriptor_uses_api_root_not_account_url() -> None:
    descriptor = PROVIDER_CATALOG["cloudflare"]

    assert descriptor.default_base_url == "https://api.cloudflare.com/client/v4"
    assert descriptor.base_url_env is None


@pytest.mark.asyncio
async def test_create_cloudflare_provider_uses_account_scoped_base_url() -> None:
    settings = _make_settings(
        CLOUDFLARE_API_TOKEN="test_cloudflare_token",
        CLOUDFLARE_ACCOUNT_ID="test-account",
    )

    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI") as sdk:
        provider = await create_provider(
            "cloudflare",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert isinstance(provider, CloudflareProvider)
    assert sdk.call_args.kwargs["base_url"] == (
        "https://api.cloudflare.com/client/v4/accounts/test-account/ai/v1"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "base_url"),
    [
        ("opencode_zen", "https://opencode.ai/zen/v1"),
        ("opencode_go", "https://opencode.ai/zen/go/v1"),
    ],
)
async def test_opencode_provider_configures_both_transports(
    provider_id: str, base_url: str
) -> None:
    settings = _make_settings()
    with (
        patch(
            "free_claude_code.providers.opencode.provider.OpenAIChatTransport",
            wraps=OpenAIChatTransport,
        ) as chat,
        patch(
            "free_claude_code.providers.opencode.provider.OpenAIResponsesTransport",
            wraps=OpenAIResponsesTransport,
        ) as responses,
    ):
        provider = await create_provider(
            provider_id,
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert isinstance(provider, OpenCodeProvider)
    chat_args = chat.call_args.kwargs
    responses_args = responses.call_args.kwargs
    try:
        assert isinstance(client := chat_args["client"], AsyncOpenAI)
        assert isinstance(behavior := chat_args["behavior"], OpenAIChatBehavior)
        assert str(client.base_url).rstrip("/") == base_url
        assert client.api_key == "test_opencode_key"
        assert behavior.profile.provider_name == provider_id.upper()
        assert responses_args["provider_name"] == provider_id.upper()
        assert responses_args["client"] is client
        assert responses_args["admission"] is chat_args["admission"]
    finally:
        await provider.cleanup()


def test_opencode_go_catalog_uses_opencode_api_key() -> None:
    desc = PROVIDER_CATALOG["opencode_go"]

    assert desc.credential_env == "OPENCODE_API_KEY"


def test_build_provider_config_opencode_go_uses_opencode_api_key() -> None:
    descriptor = PROVIDER_CATALOG["opencode_go"]
    settings = _make_settings(OPENCODE_API_KEY="shared-opencode-token")

    config = build_provider_config(descriptor, settings)

    assert config.api_key == "shared-opencode-token"


def test_vercel_descriptor_uses_openai_chat_gateway() -> None:
    descriptor = PROVIDER_CATALOG["vercel"]

    assert descriptor.default_base_url == VERCEL_AI_GATEWAY_DEFAULT_BASE
    assert descriptor.credential_env == "AI_GATEWAY_API_KEY"
    assert descriptor.proxy_env == "VERCEL_AI_GATEWAY_PROXY"


def test_huggingface_descriptor_uses_openai_chat_router() -> None:
    descriptor = PROVIDER_CATALOG["huggingface"]

    assert descriptor.default_base_url == HUGGINGFACE_DEFAULT_BASE
    assert descriptor.credential_env == "HUGGINGFACE_API_KEY"
    assert descriptor.proxy_env == "HUGGINGFACE_PROXY"


def test_cohere_descriptor_uses_openai_chat_compatibility_api() -> None:
    descriptor = PROVIDER_CATALOG["cohere"]

    assert descriptor.default_base_url == COHERE_DEFAULT_BASE
    assert descriptor.credential_env == "COHERE_API_KEY"
    assert descriptor.proxy_env == "COHERE_PROXY"


def test_build_provider_config_vercel_uses_gateway_key_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["vercel"]
    settings = _make_settings(
        AI_GATEWAY_API_KEY="vercel-token",
        VERCEL_AI_GATEWAY_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)

    assert config.api_key == "vercel-token"
    assert config.proxy == "http://proxy.test:8080"


def test_build_provider_config_huggingface_uses_api_key_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["huggingface"]
    settings = _make_settings(
        HUGGINGFACE_API_KEY="hf-token",
        HUGGINGFACE_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)

    assert config.api_key == "hf-token"
    assert config.proxy == "http://proxy.test:8080"


def test_build_provider_config_cohere_uses_api_key_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["cohere"]
    settings = _make_settings(
        COHERE_API_KEY="cohere-token",
        COHERE_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)

    assert config.api_key == "cohere-token"
    assert config.proxy == "http://proxy.test:8080"


@pytest.mark.asyncio
async def test_create_provider_uses_openai_chat_openrouter_by_default() -> None:
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "open_router",
            _make_settings(),
            ProviderAdmissionRegistry(
                ProviderAdmissionLimits.from_settings(_make_settings())
            ),
        )

    assert isinstance(provider, OpenRouterProvider)


@pytest.mark.asyncio
async def test_create_provider_instantiates_each_builtin() -> None:
    settings = _make_settings(
        GEMINI_API_KEY="test_gemini_key",
        VERTEX_PROJECT_ID="test-vertex-project",
        GROQ_API_KEY="test_groq_key",
        CLINE_API_KEY="test_cline_key",
        CEREBRAS_API_KEY="test_cerebras_key",
        FIREWORKS_API_KEY="test_fireworks_key",
        NOVITA_API_KEY="test_novita_key",
        CLOUDFLARE_API_TOKEN="test_cloudflare_token",
        CLOUDFLARE_ACCOUNT_ID="test_cloudflare_account",
        AI_GATEWAY_API_KEY="test_vercel_key",
        AWS_BEARER_TOKEN_BEDROCK="test_bedrock_key",
        HUGGINGFACE_API_KEY="test_huggingface_key",
        COHERE_API_KEY="test_cohere_key",
        KIMI_API_KEY="test_kimi_key",
        KIMI_CODE_API_KEY="test_kimi_code_key",
        PROVIDER_RATE_LIMIT=7,
        PROVIDER_RATE_WINDOW=11,
        PROVIDER_MAX_CONCURRENCY=3,
        PROVIDER_MAX_ATTEMPTS=4,
        SAMBANOVA_API_KEY="test_sambanova_key",
    )
    cases = {
        "nvidia_nim": NvidiaNimProvider,
        "openai": OpenAICodexProvider,
        "openai_api": OpenAIAPIProvider,
        "github_copilot": GitHubCopilotProvider,
        "cline_pass": OpenAIChatProvider,
        "xai": OpenAIChatProvider,
        "anthropic": AnthropicProvider,
        "alibaba_cloud": AlibabaCloudProvider,
        "qwencloud": OpenAIChatProvider,
        "qwencloud_coding": OpenAIChatProvider,
        "together": OpenAIChatProvider,
        "deepinfra": OpenAIChatProvider,
        "siliconflow": OpenAIChatProvider,
        "nebius": OpenAIChatProvider,
        "scaleway": OpenAIChatProvider,
        "opper": OpenAIChatProvider,
        "chutes": OpenAIChatProvider,
        "featherless": OpenAIChatProvider,
        "azure_openai": OpenAIChatProvider,
        "open_router": OpenRouterProvider,
        "mistral": MistralProvider,
        "mistral_codestral": OpenAIChatProvider,
        "deepseek": DeepSeekProvider,
        "kimi": OpenAIChatProvider,
        "kimi_code": OpenAIChatProvider,
        "minimax": OpenAIChatProvider,
        "fireworks": OpenAIChatProvider,
        "novita": OpenAIChatProvider,
        "cloudflare": CloudflareProvider,
        "lmstudio": LMStudioProvider,
        "llamacpp": OpenAIChatProvider,
        "ollama": OpenAIChatProvider,
        "ollama_cloud": OpenAIChatProvider,
        "wafer": OpenAIChatProvider,
        "opencode_zen": OpenCodeProvider,
        "poolside": OpenAIChatProvider,
        "llm7": OpenAIChatProvider,
        "lightning": OpenAIChatProvider,
        "experiential": OpenAIChatProvider,
        "cheaperinference": OpenAIChatProvider,
        "orcarouter": OpenAIChatProvider,
        "atlascloud": OpenAIChatProvider,
        "xkiro": OpenAIChatProvider,
        "opencode_go": OpenCodeProvider,
        "vercel": OpenAIChatProvider,
        "bedrock": OpenAIChatProvider,
        "huggingface": OpenAIChatProvider,
        "cohere": OpenAIChatProvider,
        "zai": OpenAIChatProvider,
        "zai_api": OpenAIChatProvider,
        "tokenrouter": OpenAIChatProvider,
        "nararoute": OpenAIChatProvider,
        "agnes": OpenAIChatProvider,
        "zenmux": OpenAIChatProvider,
        "wandb": OpenAIChatProvider,
        "gemini": GeminiProvider,
        "vertex": VertexProvider,
        "groq": GroqProvider,
        "sambanova": OpenAIChatProvider,
        "kilo": KiloProvider,
        "cerebras": OpenAIChatProvider,
    }
    sentinel_admission = MagicMock(spec_set=ProviderAdmissionController)
    binding = MagicMock(spec_set=ProviderAdmission)
    sentinel_admission.for_key = MagicMock(return_value=binding)
    auth = MagicMock()

    def callback(
        config: ProviderConfig,
        _settings: object,
        admission: MagicMock,
        history_cache: object = None,
    ) -> OpenAICodexProvider:
        return OpenAICodexProvider(config, auth=auth, admission=admission)

    def callback_2(
        config: ProviderConfig,
        _settings: object,
        admission: MagicMock,
        history_cache: object = None,
    ) -> GitHubCopilotProvider:
        return GitHubCopilotProvider(config, auth=auth, admission=admission)

    injected_factories = {
        "openai": callback,
        "github_copilot": callback_2,
    }

    with (
        patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"),
        patch("free_claude_code.providers.github_copilot.provider.AsyncOpenAI"),
        patch("free_claude_code.providers.openai_codex.provider.AsyncOpenAI"),
        patch("free_claude_code.providers.openai_api.provider.AsyncOpenAI"),
        patch("httpx.AsyncClient"),
        patch(
            "free_claude_code.providers.admission.ProviderAdmissionController",
            return_value=sentinel_admission,
        ) as admission_factory,
    ):
        for provider_id, provider_cls in cases.items():
            provider = await create_provider(
                provider_id,
                settings,
                ProviderAdmissionRegistry(
                    ProviderAdmissionLimits.from_settings(settings)
                ),
                provider_loaders={
                    key: lambda factory=factory: factory
                    for key, factory in injected_factories.items()
                },
            )

            assert isinstance(provider, provider_cls)
            sentinel_admission.for_key.assert_called_once_with(1)
            if isinstance(provider, OpenCodeProvider):
                assert provider._chat._admission is binding
                assert provider._responses._admission is binding
            else:
                assert provider._admission is binding
            admission_factory.assert_called_once_with(
                provider_name=provider_id,
                rate_limit=7,
                rate_window=11,
                max_concurrency=3,
                max_attempts=4,
                capacity=ANY,
            )
            admission_factory.reset_mock()

    assert set(cases) == set(PROVIDER_CATALOG)


@pytest.mark.asyncio
async def test_provider_runtime_caches_by_provider_id() -> None:
    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
    )

    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        first = await runtime.resolve_provider("nvidia_nim")
        second = await runtime.resolve_provider("nvidia_nim")

    assert first is second


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_provider_creation_retries_after_shared_failure(cancelled: bool) -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    provider = MagicMock(spec_set=BaseProvider)
    provider.cleanup = AsyncMock()
    attempts = 0

    async def construct(
        _id: str,
        _settings: Settings,
        _admission_registry: ProviderAdmissionRegistry,
        _api_key_number: int,
        _history_cache: HistoryModeCache,
    ) -> MagicMock:
        nonlocal attempts
        attempts += 1
        attempt = attempts
        entered.set()
        await release.wait()
        if attempt == 1:
            if cancelled:
                raise asyncio.CancelledError()
            raise RuntimeError("construction failed")
        return provider

    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        provider_constructor=construct,
    )
    waiting: list[asyncio.Task[BaseProvider]] = []
    try:
        for attempt in (1, 2):
            entered.clear()
            release.clear()
            waiting = [
                asyncio.create_task(runtime.resolve_provider("nvidia_nim"))
                for _ in range(3)
            ]
            # Give the whole group a chance to join the held constructor.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert attempts == attempt
            assert entered.is_set()
            release.set()
            results = await asyncio.gather(*waiting, return_exceptions=True)
            if attempt == 1:
                error = asyncio.CancelledError if cancelled else RuntimeError
                assert all(isinstance(result, error) for result in results)
            else:
                assert all(result is provider for result in results)
        assert await runtime.resolve_provider("nvidia_nim") is provider
        assert attempts == 2
    finally:
        release.set()
        await asyncio.gather(*waiting, return_exceptions=True)
        await runtime.cleanup()
    provider.cleanup.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_finished_creation_callback_cannot_forget_a_new_retry() -> None:
    retry_entered, release = asyncio.Event(), asyncio.Event()
    provider = MagicMock(spec_set=BaseProvider)
    provider.cleanup = AsyncMock()
    attempts = 0
    retry = None

    async def construct(
        _id: str,
        _settings: Settings,
        _admission_registry: ProviderAdmissionRegistry,
        _api_key_number: int,
        _history_cache: HistoryModeCache,
    ) -> MagicMock:
        nonlocal attempts, retry
        attempts += 1
        if attempts == 1:
            # Queue a real acquisition ahead of the failed task's callbacks.
            retry = asyncio.create_task(runtime.resolve_provider("nvidia_nim"))
            raise RuntimeError("construction failed")
        retry_entered.set()
        await release.wait()
        return provider

    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        provider_constructor=construct,
    )
    later = None
    try:
        with pytest.raises(RuntimeError, match="construction failed"):
            await runtime.resolve_provider("nvidia_nim")
        await asyncio.wait_for(retry_entered.wait(), 1)
        later = asyncio.create_task(runtime.resolve_provider("nvidia_nim"))
        await asyncio.sleep(0)
        release.set()
        assert retry is not None
        assert await retry is provider
        assert await later is provider
        assert attempts == 2
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (retry, later) if task is not None),
            return_exceptions=True,
        )
        await runtime.cleanup()


@pytest.mark.asyncio
async def test_cancelled_acquisition_keeps_construction_available_to_next_caller() -> (
    None
):
    entered, release = asyncio.Event(), asyncio.Event()
    provider = MagicMock(spec_set=BaseProvider)
    provider.cleanup = AsyncMock()
    attempts = 0

    async def construct(
        _id: str,
        _settings: Settings,
        _admission_registry: ProviderAdmissionRegistry,
        _api_key_number: int,
        _history_cache: HistoryModeCache,
    ) -> MagicMock:
        nonlocal attempts
        attempts += 1
        entered.set()
        await release.wait()
        return provider

    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        provider_constructor=construct,
    )
    first = asyncio.create_task(runtime.resolve_provider("nvidia_nim"))
    second = None
    try:
        await entered.wait()
        await cancel_and_assert_cancelled(first)
        second = asyncio.create_task(runtime.resolve_provider("nvidia_nim"))
        await asyncio.sleep(0)
        release.set()
        assert await second is provider
        assert attempts == 1
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (first, second) if task is not None),
            return_exceptions=True,
        )
        await runtime.cleanup()


@pytest.mark.asyncio
async def test_abandoned_creation_failure_has_no_unretrieved_exception() -> None:
    entered, release, failed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    errors = []

    async def construct(
        _id: str,
        _settings: Settings,
        _admission_registry: ProviderAdmissionRegistry,
        _api_key_number: int,
        _history_cache: HistoryModeCache,
    ) -> Never:
        entered.set()
        await release.wait()
        failed.set()
        raise RuntimeError("abandoned construction failed")

    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        provider_constructor=construct,
    )
    waiting = asyncio.create_task(runtime.resolve_provider("nvidia_nim"))
    loop.set_exception_handler(lambda _loop, context: errors.append(context))
    try:
        await entered.wait()
        await cancel_and_assert_cancelled(waiting)
        del waiting
        release.set()
        await failed.wait()
        await asyncio.sleep(0)
        del runtime
        _ = gc.collect()
        # Python 3.14's shield explicitly logs abandoned failures even if observed.
        # It must not also report a task exception that FCC failed to retrieve.
        assert all(
            error["message"] == "RuntimeError exception in shielded future"
            for error in errors
        )
    finally:
        release.set()
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_shutdown_drains_construction_that_finishes_during_cancellation() -> None:
    entered = asyncio.Event()
    provider = MagicMock(spec_set=BaseProvider)
    provider.cleanup = AsyncMock()

    async def construct(
        _id: str,
        _settings: Settings,
        _admission_registry: ProviderAdmissionRegistry,
        _api_key_number: int,
        _history_cache: HistoryModeCache,
    ) -> MagicMock:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return provider
        raise AssertionError("Construction finished without cancellation")

    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        provider_constructor=construct,
    )
    waiting = asyncio.create_task(runtime.resolve_provider("nvidia_nim"))
    try:
        await entered.wait()
        await runtime.cleanup()
        assert await waiting is provider
        provider.cleanup.assert_awaited_once_with()
        with pytest.raises(ApplicationUnavailableError, match="shutting down"):
            await runtime.resolve_provider("nvidia_nim")
        await runtime.cleanup()
        provider.cleanup.assert_awaited_once_with()
    finally:
        await runtime.cleanup()
        await asyncio.gather(waiting, return_exceptions=True)


@pytest.mark.asyncio
async def test_provider_runtime_provider_owns_one_admission_controller() -> None:
    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
    )

    with (
        patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"),
        capture_bindings() as bindings,
    ):
        first = await runtime.resolve_provider("nvidia_nim")
        second = await runtime.resolve_provider("nvidia_nim")

    assert isinstance(first, NvidiaNimProvider)
    assert isinstance(second, NvidiaNimProvider)
    assert first is second
    assert len(bindings) == 1


@pytest.mark.asyncio
async def test_separate_provider_runtimes_never_share_admission_controllers() -> None:
    first_runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
    )
    second_runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
    )

    with (
        patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"),
        capture_bindings() as bindings,
    ):
        first = await first_runtime.resolve_provider("nvidia_nim")
        second = await second_runtime.resolve_provider("nvidia_nim")

    assert isinstance(first, NvidiaNimProvider)
    assert isinstance(second, NvidiaNimProvider)
    assert first is not second
    first_binding, second_binding = bindings
    assert first_binding.controller is not second_binding.controller


@pytest.mark.asyncio
async def test_different_providers_have_independent_admission_controllers() -> None:
    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
    )

    with (
        patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"),
        capture_bindings() as bindings,
    ):
        nim = await runtime.resolve_provider("nvidia_nim")
        open_router = await runtime.resolve_provider("open_router")

    assert isinstance(nim, NvidiaNimProvider)
    assert isinstance(open_router, OpenRouterProvider)
    nim_binding, router_binding = bindings
    assert nim_binding.controller is not router_binding.controller


@pytest.mark.asyncio
async def test_unknown_provider_raises_unknown_provider_type_error() -> None:
    with pytest.raises(UnknownProviderError, match="Unknown provider_type"):
        (
            await create_provider(
                "unknown",
                _make_settings(),
                ProviderAdmissionRegistry(
                    ProviderAdmissionLimits.from_settings(_make_settings())
                ),
            )
        )


@pytest.mark.asyncio
async def test_provider_runtime_cleanup_runs_all_even_if_one_fails() -> None:
    """Successful providers leave the cache while failed providers remain retryable."""
    p1 = MagicMock()
    p1.cleanup = AsyncMock(side_effect=RuntimeError("first"))
    p2 = MagicMock()
    p2.cleanup = AsyncMock()
    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        None,
        {("a", 1): p1, ("b", 1): p2},
    )

    with pytest.raises(RuntimeError, match="first"):
        await runtime.cleanup()

    p1.cleanup.assert_awaited_once()
    p2.cleanup.assert_awaited_once()
    assert runtime.is_cached("a")
    assert not runtime.is_cached("b")

    p1.cleanup = AsyncMock()
    await runtime.cleanup()

    p1.cleanup.assert_awaited_once()
    assert not runtime.is_cached("a")


@pytest.mark.asyncio
async def test_cancelled_cleanup_retains_current_and_unvisited_providers() -> None:
    first = MagicMock()
    second = MagicMock()
    third = MagicMock()
    second_started = asyncio.Event()
    second_attempts = 0

    async def cleanup_second() -> None:
        nonlocal second_attempts
        second_attempts += 1
        if second_attempts == 1:
            second_started.set()
            await asyncio.Event().wait()

    first.cleanup = AsyncMock()
    second.cleanup = AsyncMock(side_effect=cleanup_second)
    third.cleanup = AsyncMock()
    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        None,
        {("first", 1): first, ("second", 1): second, ("third", 1): third},
    )
    cleanup_task = asyncio.create_task(runtime.cleanup())
    await second_started.wait()

    await cancel_and_assert_cancelled(cleanup_task)

    assert runtime.is_cached("first") is False
    assert runtime.is_cached("second") is True
    assert runtime.is_cached("third") is True
    first.cleanup.assert_awaited_once_with()
    third.cleanup.assert_not_awaited()

    await runtime.cleanup()

    first.cleanup.assert_awaited_once_with()
    assert second.cleanup.await_count == 2
    third.cleanup.assert_awaited_once_with()
    assert runtime.is_cached("first") is False
    assert runtime.is_cached("second") is False
    assert runtime.is_cached("third") is False


@pytest.mark.asyncio
async def test_provider_runtime_cleanup_exceptiongroup_on_multiple_failures() -> None:
    p1 = MagicMock()
    p1.cleanup = AsyncMock(side_effect=RuntimeError("a"))
    p2 = MagicMock()
    p2.cleanup = AsyncMock(side_effect=RuntimeError("b"))
    runtime = ProviderRuntime(
        _make_settings(),
        ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(_make_settings())
        ),
        None,
        {("x", 1): p1, ("y", 1): p2},
    )

    with pytest.raises(ExceptionGroup) as exc_info:
        await runtime.cleanup()

    assert len(exc_info.value.exceptions) == 2
    assert runtime.is_cached("x")
    assert runtime.is_cached("y")

    p1.cleanup = AsyncMock()
    p2.cleanup = AsyncMock()
    await runtime.cleanup()

    assert not runtime.is_cached("x")
    assert not runtime.is_cached("y")


@pytest.mark.asyncio
async def test_xkiro_provider_config_uses_key_base_and_proxy() -> None:
    descriptor = PROVIDER_CATALOG["xkiro"]
    settings = _make_settings(
        XKIRO_API_KEY="xkiro-token",
        XKIRO_BASE_URL="https://unused.example/v1",
        XKIRO_PROXY="http://proxy.test:8080",
    )

    config = build_provider_config(descriptor, settings)
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI"):
        provider = await create_provider(
            "xkiro",
            settings,
            ProviderAdmissionRegistry(ProviderAdmissionLimits.from_settings(settings)),
        )

    assert descriptor.display_name == "xKiro"
    assert descriptor.credential_env == "XKIRO_API_KEY"
    assert descriptor.credential_url == "https://xkiro.com/dashboard/api/keys"
    assert descriptor.default_base_url == XKIRO_DEFAULT_BASE
    assert descriptor.base_url_env is None
    assert descriptor.proxy_env == "XKIRO_PROXY"
    assert config.api_key == "xkiro-token"
    assert config.base_url == XKIRO_DEFAULT_BASE
    assert config.proxy == "http://proxy.test:8080"
    assert isinstance(provider, OpenAIChatProvider)


def test_xkiro_requires_key_despite_public_catalog() -> None:
    with pytest.raises(ApplicationUnavailableError, match="XKIRO_API_KEY is not set"):
        _ = build_provider_config(
            PROVIDER_CATALOG["xkiro"], _make_settings(XKIRO_API_KEY=None)
        )
