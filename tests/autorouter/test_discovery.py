import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.autorouter.discovery import (
    model_rank,
    parse_model_scores,
    tier_models_from_infos,
)


def _info(
    ref: str, window: int | None = None, price: float | None = None
) -> ProviderModelInfo:
    return ProviderModelInfo(
        model_id=ref,
        context_window_tokens=window,
        input_price_per_token=price,
    )


def test_empty_catalog_yields_empty_tiers() -> None:
    models = tier_models_from_infos(())
    assert models.light == models.standard == models.heavy == ()


def test_single_model_fills_every_tier() -> None:
    models = tier_models_from_infos([_info("open_router/only", 1000)])
    assert models.light == models.standard == models.heavy == ("open_router/only",)


def test_context_window_breaks_ties_when_price_is_absent() -> None:
    models = tier_models_from_infos(
        [
            _info("open_router/small", 8_000),
            _info("open_router/mid", 32_000),
            _info("open_router/large", 200_000),
        ]
    )
    assert models.light == ("open_router/small",)
    assert models.standard == ("open_router/mid",)
    assert models.heavy == ("open_router/large",)


def test_standard_falls_back_when_middle_slice_is_empty() -> None:
    models = tier_models_from_infos([_info("a/one", 1_000), _info("b/two", 2_000)])
    assert models.light == ("a/one",)
    assert models.standard == ("b/two",)
    assert models.heavy == ("b/two",)


def test_missing_context_window_sorts_first() -> None:
    models = tier_models_from_infos(
        [
            _info("a/known", 500_000),
            _info("b/unknown", None),
            _info("c/known", 500_000),
        ]
    )
    assert models.light == ("b/unknown",)
    assert models.heavy == ("c/known",)


def test_price_ranks_above_context_window() -> None:
    models = tier_models_from_infos(
        [
            # Cheap but huge window: price still puts it in LIGHT.
            _info("open_router/cheap", 1_000_000, price=0.0000001),
            _info("open_router/mid", 8_000, price=0.000003),
            _info("open_router/dear", 4_000, price=0.000015),
        ]
    )
    assert models.light == ("open_router/cheap",)
    assert models.heavy == ("open_router/dear",)


def test_price_ranking_can_be_disabled() -> None:
    infos = [
        _info("open_router/cheap", 1_000_000, price=0.0000001),
        _info("open_router/dear", 4_000, price=0.000015),
    ]
    models = tier_models_from_infos(infos, by_price=False)
    # By context window, the cheap model has the larger window and ranks last.
    assert models.light == ("open_router/dear",)
    assert models.heavy == ("open_router/cheap",)


def test_manual_score_overrides_price() -> None:
    # Score and price share one scale: 1-10 means $1-10 per 1M input tokens.
    scores = {"open_router/cheap": 10.0}
    models = tier_models_from_infos(
        [
            _info("open_router/cheap", 1_000, price=0.0000001),
            _info("open_router/dear", 4_000, price=0.000005),
        ],
        scores,
    )
    # The manual score (10) outranks the dear model's price ($5), so the cheap
    # model moves to HEAVY despite being cheapest by provider price.
    assert models.light == ("open_router/dear",)
    assert models.heavy == ("open_router/cheap",)


def test_score_of_ten_ranks_like_the_most_expensive_price() -> None:
    expensive = _info("a/dear", price=0.00001)
    scored = _info("b/scored")
    assert model_rank(scored, {"b/scored": 10.0}) == pytest.approx(
        model_rank(expensive, {})
    )


def test_parse_model_scores_rejects_non_object() -> None:
    with pytest.raises(ValueError):
        parse_model_scores("[1, 2]")


def test_parse_model_scores_reads_numbers() -> None:
    assert parse_model_scores('{"a/b": 8}') == {"a/b": 8.0}


def test_variable_pricing_aliases_are_dropped() -> None:
    """OpenRouter router aliases (price -1) must never be picked for a tier."""
    aliases = [
        ProviderModelInfo("openrouter/auto", variable_pricing=True),
        ProviderModelInfo("openrouter/auto-beta", variable_pricing=True),
    ]
    concrete = [
        _info("open_router/cheap", price=0.0000001),
        _info("open_router/dear", price=0.00003),
    ]
    models = tier_models_from_infos([*aliases, *concrete])
    picked = {*models.light, *models.standard, *models.heavy}
    assert picked == {"open_router/cheap", "open_router/dear"}
    assert "openrouter/auto" not in picked


def test_only_aliases_yields_empty_tiers() -> None:
    models = tier_models_from_infos(
        [ProviderModelInfo("openrouter/auto", variable_pricing=True)]
    )
    assert models.light == models.standard == models.heavy == ()
