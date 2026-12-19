import pytest

from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.providers.runtime.config import build_provider_config
from smoke.lib.config import SmokeConfig
from smoke.lib.local_providers import first_local_provider_model_id


@pytest.mark.live
@pytest.mark.smoke_target("lmstudio")
def test_lmstudio_models_endpoint_when_available(smoke_config: SmokeConfig) -> None:
    assert (
        first_local_provider_model_id(
            "lmstudio",
            build_provider_config(
                PROVIDER_CATALOG["lmstudio"], smoke_config.settings
            ).base_url,
            timeout_s=smoke_config.timeout_s,
        )
        != ""
    )


@pytest.mark.live
@pytest.mark.smoke_target("llamacpp")
def test_llamacpp_models_endpoint_when_available(smoke_config: SmokeConfig) -> None:
    assert (
        first_local_provider_model_id(
            "llamacpp",
            build_provider_config(
                PROVIDER_CATALOG["llamacpp"], smoke_config.settings
            ).base_url,
            timeout_s=smoke_config.timeout_s,
        )
        != ""
    )


@pytest.mark.live
@pytest.mark.smoke_target("ollama")
def test_ollama_models_endpoint_when_available(smoke_config: SmokeConfig) -> None:
    assert (
        first_local_provider_model_id(
            "ollama",
            build_provider_config(
                PROVIDER_CATALOG["ollama"], smoke_config.settings
            ).base_url,
            timeout_s=smoke_config.timeout_s,
        )
        != ""
    )


@pytest.mark.live
@pytest.mark.smoke_target("rapid_mlx")
def test_rapid_mlx_models_endpoint_when_available(smoke_config: SmokeConfig) -> None:
    _ = first_local_provider_model_id(
        "rapid_mlx",
        build_provider_config(
            PROVIDER_CATALOG["rapid_mlx"], smoke_config.settings
        ).base_url,
        timeout_s=smoke_config.timeout_s,
    )
