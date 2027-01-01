from dataclasses import replace

from free_claude_code.application.model_catalog import (
    CatalogModel,
    catalog_wire_slug_for_ref,
    read_model_catalog,
)
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ModelCatalogSnapshot
from free_claude_code.config.custom_providers import CustomProviderDefinition
from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.settings import Settings


def test_custom_display_names_sort_as_labels_without_changing_model_identity() -> None:
    names = ["Team/West", "/Gateway", "Team", "z"]
    definitions = tuple(
        CustomProviderDefinition(
            provider_id=f"custom_{index:032x}",
            display_name=name,
            base_url="https://gateway.example/v1",
        )
        for index, name in enumerate(names)
    )
    settings = Settings(
        custom_providers=definitions, model=f"{definitions[0].provider_id}/Z"
    )
    infos = tuple(
        ProviderModelInfo(f"{definition.provider_id}/{model}")
        for definition in definitions
        for model in ("Z", "org/m")
    )
    snapshot = ModelCatalogSnapshot(settings, infos)
    catalog = read_model_catalog(snapshot)
    assert [model.display_name for model in catalog.models] == [
        f"{name}/{model}"
        for name in ("/Gateway", "Team", "Team/West", "z")
        for model in ("org/m", "Z")
    ]
    assert {model.provider_model_ref for model in catalog.models} == {
        info.model_id for info in infos
    }
    assert catalog.default_model_id == settings.model
    assert (
        read_model_catalog(replace(snapshot, model_infos=tuple(reversed(infos))))
        == catalog
    )


def test_catalog_sorts_components_and_preserves_exact_identity_and_default() -> None:
    settings = Settings.model_construct(
        model="open_router/Zulu",
        model_fable=None,
        model_opus=None,
        model_sonnet=None,
        model_haiku=None,
        model_fallbacks=(
            ModelFallback(model="wafer/z"),
            ModelFallback(model="deepseek/a"),
        ),
    )
    infos = (
        ProviderModelInfo("alpha-2/model"),
        ProviderModelInfo("alpha/z"),
        ProviderModelInfo("alpha/ß"),
        ProviderModelInfo("alpha/ss"),
        ProviderModelInfo("alpha/Apple"),
        ProviderModelInfo("alpha/apple"),
        ProviderModelInfo("alpha/vendor/nested"),
        ProviderModelInfo(
            "open_router/Zulu", supports_thinking=False, context_window_tokens=32000
        ),
    )
    snapshot = ModelCatalogSnapshot(settings, infos)
    catalog = read_model_catalog(snapshot)
    assert [model.provider_model_ref for model in catalog.models] == [
        "alpha/Apple",
        "alpha/apple",
        "alpha/ss",
        "alpha/ß",
        "alpha/vendor/nested",
        "alpha/z",
        "alpha-2/model",
        "deepseek/a",
        "open_router/Zulu",
        "wafer/z",
    ]
    assert (
        read_model_catalog(replace(snapshot, model_infos=tuple(reversed(infos))))
        == catalog
    )
    assert catalog.default_model_id == "claude-3-freecc-no-thinking/open_router/Zulu"
    selected = next(
        model for model in catalog.models if model.wire_slug == catalog.default_model_id
    )
    assert selected.context_window_tokens == 32000
    assert settings.model_fallbacks == (
        ModelFallback(model="wafer/z"),
        ModelFallback(model="deepseek/a"),
    )


def test_catalog_retains_configured_models_and_enriches_each_reference_once() -> None:
    settings = Settings.model_construct(
        model="open_router/shared",
        model_opus="open_router/shared",
        model_fable=None,
        model_sonnet=None,
        model_haiku="deepseek/undiscovered",
        model_fallbacks=(ModelFallback(model="open_router/shared"),),
    )
    info = ProviderModelInfo("open_router/shared", context_window_tokens=65536)
    catalog = read_model_catalog(ModelCatalogSnapshot(settings, (info,)))
    assert [model.provider_model_ref for model in catalog.models] == [
        "deepseek/undiscovered",
        "open_router/shared",
    ]
    assert catalog.models[0].supports_reasoning is None
    assert catalog.models[0].context_window_tokens is None
    assert catalog.models[1].context_window_tokens == 65536


def _client_model(wire_slug: str, provider_model_ref: str) -> CatalogModel:
    return CatalogModel(
        wire_slug=wire_slug,
        provider_model_ref=provider_model_ref,
        display_name=provider_model_ref,
        supports_reasoning=wire_slug == provider_model_ref,
    )


def test_catalog_wire_slug_prefers_the_advertised_no_thinking_slug() -> None:
    models = (
        _client_model(
            "claude-3-freecc-no-thinking/open_router/vendor/chat-model",
            "open_router/vendor/chat-model",
        ),
    )

    assert (
        catalog_wire_slug_for_ref(models, "open_router/vendor/chat-model")
        == "claude-3-freecc-no-thinking/open_router/vendor/chat-model"
    )


def test_catalog_wire_slug_keeps_a_directly_advertised_ref() -> None:
    models = (
        _client_model("open_router/vendor/chat-model", "open_router/vendor/chat-model"),
    )

    assert (
        catalog_wire_slug_for_ref(models, "open_router/vendor/chat-model")
        == "open_router/vendor/chat-model"
    )


def test_catalog_wire_slug_falls_back_when_the_catalog_omits_the_ref() -> None:
    models = (_client_model("open_router/vendor/other", "open_router/vendor/other"),)

    assert (
        catalog_wire_slug_for_ref(models, "open_router/vendor/chat-model")
        == "open_router/vendor/chat-model"
    )
    assert catalog_wire_slug_for_ref((), "open_router/vendor/chat-model") == (
        "open_router/vendor/chat-model"
    )


def test_catalog_wire_slug_passes_through_an_unset_model() -> None:
    assert catalog_wire_slug_for_ref((), None) is None
    assert catalog_wire_slug_for_ref((), "") == ""


def test_context_window_override_wins_over_provider_and_default_limits() -> None:
    from free_claude_code.application.model_catalog import (
        context_window_for_client,
        context_window_source,
    )

    nvidia_ref = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
    settings = Settings(
        model=nvidia_ref,
        model_context_overrides={nvidia_ref: 1048576, "open_router/Zulu": 131072},
    )
    infos = (
        ProviderModelInfo(nvidia_ref),
        ProviderModelInfo("open_router/Zulu", context_window_tokens=32000),
        ProviderModelInfo("open_router/other", context_window_tokens=65536),
    )
    catalog = read_model_catalog(ModelCatalogSnapshot(settings, infos))
    models = {model.provider_model_ref: model for model in catalog.models}

    nvidia = models[nvidia_ref]
    assert nvidia.context_window_tokens == 1048576
    assert context_window_for_client(nvidia) == 1048576
    assert context_window_source(nvidia) == "override"

    zulu = models["open_router/Zulu"]
    assert zulu.context_window_tokens == 131072
    assert context_window_for_client(zulu) == 131072
    assert context_window_source(zulu) == "override"

    other = models["open_router/other"]
    assert other.context_window_tokens == 65536
    assert other.context_window_overridden is False
    assert context_window_source(other) == "provider"


def test_context_window_without_override_keeps_default_and_provider_sources() -> None:
    from free_claude_code.application.model_catalog import (
        context_window_for_client,
        context_window_source,
    )

    settings = Settings(model="open_router/unknown")
    catalog = read_model_catalog(ModelCatalogSnapshot(settings, ()))
    model = catalog.models[0]

    assert model.context_window_tokens is None
    assert model.context_window_overridden is False
    assert context_window_for_client(model) == 200000
    assert context_window_source(model) == "default"


def test_max_output_tokens_for_client_fits_the_effective_window() -> None:
    from free_claude_code.application.model_catalog import (
        max_output_tokens_for_client,
    )

    small_override = CatalogModel(
        wire_slug="deepseek/deepseek-chat",
        provider_model_ref="deepseek/deepseek-chat",
        display_name="deepseek/deepseek-chat",
        supports_reasoning=None,
        context_window_tokens=4096,
        context_window_overridden=True,
        max_output_tokens=8192,
    )
    assert max_output_tokens_for_client(small_override) == 2048

    fitting = CatalogModel(
        wire_slug="deepseek/deepseek-chat",
        provider_model_ref="deepseek/deepseek-chat",
        display_name="deepseek/deepseek-chat",
        supports_reasoning=None,
        context_window_tokens=131072,
        max_output_tokens=8192,
    )
    assert max_output_tokens_for_client(fitting) == 8192

    unknown = CatalogModel(
        wire_slug="deepseek/deepseek-chat",
        provider_model_ref="deepseek/deepseek-chat",
        display_name="deepseek/deepseek-chat",
        supports_reasoning=None,
    )
    assert max_output_tokens_for_client(unknown) is None

    unreported_context = CatalogModel(
        wire_slug="deepseek/deepseek-chat",
        provider_model_ref="deepseek/deepseek-chat",
        display_name="deepseek/deepseek-chat",
        supports_reasoning=None,
        max_output_tokens=200000,
    )
    assert max_output_tokens_for_client(unreported_context) == 200000


def test_context_overrides_match_exact_model_ids_before_stripping_whitespace() -> None:
    from free_claude_code.application.model_catalog import read_model_catalog

    settings = Settings(
        model="open_router/vendor/vision ",
        model_context_overrides={
            "open_router/vendor/vision ": 4096,
            " deepseek/deepseek-chat ": 8192,
        },
    )
    infos = (
        ProviderModelInfo("open_router/vendor/vision "),
        ProviderModelInfo("open_router/vendor/vision"),
        ProviderModelInfo("deepseek/deepseek-chat"),
    )
    catalog = read_model_catalog(ModelCatalogSnapshot(settings, infos))
    models = {model.provider_model_ref: model for model in catalog.models}

    assert models["open_router/vendor/vision "].context_window_tokens == 4096
    assert models["open_router/vendor/vision "].context_window_overridden is True
    assert models["open_router/vendor/vision"].context_window_tokens is None
    assert models["open_router/vendor/vision"].context_window_overridden is False
    assert models["deepseek/deepseek-chat"].context_window_tokens == 8192
    assert models["deepseek/deepseek-chat"].context_window_overridden is True


def test_padded_replacement_override_applies_to_the_unpadded_model_id() -> None:
    replacement = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
    settings = Settings(
        model=replacement,
        model_context_overrides={f"{replacement} ": 262144},
    )
    catalog = read_model_catalog(
        ModelCatalogSnapshot(settings, (ProviderModelInfo(replacement),))
    )
    models = {model.provider_model_ref: model for model in catalog.models}

    assert models[replacement].context_window_tokens == 262144
    assert models[replacement].context_window_overridden is True
