"""Derive tier pools from discovered models when no ``AUTO_*_MODELS`` are set.

Ranking is layered, strongest signal first:

1. ``AUTO_MODEL_SCORES``: a manual 1-10 quality score per ``provider/model``.
2. Provider-reported input price, when present: cheapest is LIGHT.
3. Context window, smallest first, as the last resort.

None of these is a true capability signal. They only break ties in a way that is
better than alphabetical order. Setting ``AUTO_*_MODELS`` still wins.
"""

import json
from collections.abc import Iterable, Mapping

from free_claude_code.application.model_metadata import ProviderModelInfo

from .tiers import TierModels


def parse_model_scores(raw: str | None) -> dict[str, float]:
    """Parse ``AUTO_MODEL_SCORES``. Bad JSON raises so the operator sees it."""
    if not raw:
        return {}
    parsed: object = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("AUTO_MODEL_SCORES must be a JSON object")
    return {str(ref): float(value) for ref, value in parsed.items()}


def model_rank(info: ProviderModelInfo, scores: Mapping[str, float]) -> float:
    """Lower is cheaper. A score of 10 ranks like $10 per 1M input tokens."""
    if info.model_id in scores:
        # Manual 1-10 quality score, on the same scale as $ per 1M tokens.
        return scores[info.model_id]
    if info.input_price_per_token is not None:
        return info.input_price_per_token * 1_000_000
    # No price at all sorts as the cheapest, matching the old context behavior.
    return float("-inf")


def tier_models_from_infos(
    infos: Iterable[ProviderModelInfo],
    scores: Mapping[str, float] | None = None,
    *,
    by_price: bool = True,
) -> TierModels:
    """Split discovered models into thirds, cheapest first.

    Router aliases (``variable_pricing``) are dropped: their price depends on
    the route they pick, so they cannot be ranked or served as a tier model.
    """
    scores = scores or {}
    models = [
        info for info in infos if info.model_id.strip() and not info.variable_pricing
    ]

    def key(info: ProviderModelInfo) -> tuple[float, float, str]:
        price = model_rank(info, scores) if by_price else float("-inf")
        window = info.context_window_tokens or 0
        return (price, window, info.model_id)

    refs = [info.model_id for info in sorted(models, key=key)]
    if not refs:
        return TierModels(light=(), standard=(), heavy=())
    if len(refs) == 1:
        return TierModels(light=(refs[0],), standard=(refs[0],), heavy=(refs[0],))
    third = max(1, len(refs) // 3)
    light = tuple(refs[:third])
    heavy = tuple(refs[-third:])
    # Keep STANDARD non-empty: it is the most common tier, and a short model
    # list leaves no middle slice.
    standard = tuple(refs[third:-third]) or heavy
    return TierModels(light=light, standard=standard, heavy=heavy)
