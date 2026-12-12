import pytest

from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.providers.runtime.config import build_provider_config
from smoke.lib.config import SmokeConfig
from smoke.lib.e2e import ConversationDriver, SmokeServerDriver, assert_product_stream
from smoke.lib.local_providers import first_local_provider_model_id

pytestmark = [pytest.mark.live]


@pytest.mark.smoke_target("lmstudio")
def test_lmstudio_messages_e2e(smoke_config: SmokeConfig) -> None:
    _local_provider_messages_e2e(
        smoke_config,
        provider="lmstudio",
        base_url=build_provider_config(
            PROVIDER_CATALOG["lmstudio"], smoke_config.settings
        ).base_url,
    )


@pytest.mark.smoke_target("llamacpp")
def test_llamacpp_openai_chat_e2e(smoke_config: SmokeConfig) -> None:
    _local_provider_messages_e2e(
        smoke_config,
        provider="llamacpp",
        base_url=build_provider_config(
            PROVIDER_CATALOG["llamacpp"], smoke_config.settings
        ).base_url,
    )


@pytest.mark.smoke_target("ollama")
def test_ollama_openai_chat_e2e(smoke_config: SmokeConfig) -> None:
    _local_provider_messages_e2e(
        smoke_config,
        provider="ollama",
        base_url=build_provider_config(
            PROVIDER_CATALOG["ollama"], smoke_config.settings
        ).base_url,
    )


@pytest.mark.smoke_target("rapid_mlx")
def test_rapid_mlx_openai_chat_e2e(smoke_config: SmokeConfig) -> None:
    _local_provider_messages_e2e(
        smoke_config,
        provider="rapid_mlx",
        base_url=build_provider_config(
            PROVIDER_CATALOG["rapid_mlx"], smoke_config.settings
        ).base_url,
    )


def _local_provider_messages_e2e(
    smoke_config: SmokeConfig,
    *,
    provider: str,
    base_url: str,
) -> None:
    model_id = first_local_provider_model_id(
        provider,
        base_url,
        timeout_s=smoke_config.timeout_s,
    )

    with SmokeServerDriver(
        smoke_config,
        name=f"product-{provider}-messages",
        env_overrides={"MODEL": f"{provider}/{model_id}", "MESSAGING_PLATFORM": "none"},
    ).run() as server:
        turn = ConversationDriver(server, smoke_config).ask(
            "Reply with one short sentence."
        )

    assert_product_stream(turn.events)
