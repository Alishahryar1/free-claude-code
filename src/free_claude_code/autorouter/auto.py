"""Resolve the ``auto`` virtual model to a concrete ``provider/model`` ref."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from loguru import logger

from free_claude_code.application.errors import InvalidRequestError

from .classify import Decision, Tier, build_context, classify
from .llm import LlmClassifier
from .privacy import PrivacyPolicy, apply_privacy
from .tiers import AUTO_MODEL, TierModels
from .turn import (
    TierLock,
    current_turn_text,
    is_title_request,
    session_key,
    trailing_tool_error_streak,
    turn_key,
)

TIER_LOCK = TierLock()

_RANK = {Tier.LIGHT: 0, Tier.STANDARD: 1, Tier.HEAVY: 2}


@dataclass(frozen=True, slots=True)
class AutoDecision:
    """Routing outcome for one request. Holds no prompt text."""

    model: str
    session: str | None
    turn: str
    proposed: Tier
    locked: Tier
    served: Tier
    confidence: float
    reasons: tuple[str, ...]
    secondary: bool
    escalations: tuple[str, ...] = ()
    classifier_ms: int = 0


def is_auto_model(model: object) -> bool:
    return isinstance(model, str) and model.strip() == AUTO_MODEL


def auto_keys(raw: Mapping[str, Any]) -> tuple[str | None, str]:
    messages = raw.get("messages")
    turn_messages: list[object] = messages if isinstance(messages, list) else []
    return session_key(raw.get("metadata")), turn_key(turn_messages)


def route_auto(
    raw: Mapping[str, Any],
    models: TierModels,
    lock: TierLock = TIER_LOCK,
    error_streak_limit: int | None = None,
    accepts: Callable[[str], bool] | None = None,
    privacy: PrivacyPolicy | None = None,
) -> AutoDecision:
    """Pick the model for this request. Logs decisions, never text."""
    messages = raw.get("messages")
    if not isinstance(messages, list):
        raise InvalidRequestError("auto model requires a messages list.")
    tools = raw.get("tools")
    has_tools = bool(tools)
    session, turn = auto_keys(raw)

    if is_title_request(messages, has_tools=has_tools):
        return _title_decision(raw, models, session, turn, accepts, privacy)

    text = current_turn_text(messages) or ""
    heuristic = classify(
        build_context(text, message_count=len(messages), has_tools=has_tools)
    )
    return _resolve(
        raw,
        messages,
        models,
        heuristic,
        session,
        turn,
        lock,
        error_streak_limit,
        accepts,
        privacy,
    )


async def route_auto_async(
    raw: Mapping[str, Any],
    models: TierModels,
    lock: TierLock = TIER_LOCK,
    error_streak_limit: int | None = None,
    accepts: Callable[[str], bool] | None = None,
    privacy: PrivacyPolicy | None = None,
    classifier: LlmClassifier | None = None,
) -> AutoDecision:
    """``route_auto`` plus an optional second opinion for ambiguous prompts."""
    messages = raw.get("messages")
    if not isinstance(messages, list):
        raise InvalidRequestError("auto model requires a messages list.")
    session, turn = auto_keys(raw)
    if is_title_request(messages, has_tools=bool(raw.get("tools"))):
        return _title_decision(raw, models, session, turn, accepts, privacy)
    text = current_turn_text(messages) or ""
    heuristic = classify(
        build_context(
            text, message_count=len(messages), has_tools=bool(raw.get("tools"))
        )
    )
    decision, classifier_ms = heuristic, 0
    if classifier is not None and heuristic.needs_second_opinion:
        verdict = await classifier.classify(text)
        classifier_ms = classifier.last_latency_ms
        if verdict is not None and _RANK[verdict] > _RANK[heuristic.tier]:
            decision = Decision(
                tier=verdict,
                confidence=heuristic.confidence,
                reasons=(*heuristic.reasons, "llm_classifier"),
                needs_second_opinion=False,
            )
    return _resolve(
        raw,
        messages,
        models,
        decision,
        session,
        turn,
        lock,
        error_streak_limit,
        accepts,
        privacy,
        classifier_ms,
    )


def _title_decision(
    raw: Mapping[str, Any],
    models: TierModels,
    session: str | None,
    turn: str,
    accepts: Callable[[str], bool] | None,
    privacy: PrivacyPolicy | None,
) -> AutoDecision:
    candidates, privacy_reasons = apply_privacy(
        models.candidates(Tier.LIGHT), raw, privacy
    )
    served, ref = _choose(candidates, accepts)
    logger.debug("AUTO title request -> tier={} model={}", served, ref)
    return AutoDecision(
        model=ref,
        session=session,
        turn=turn,
        proposed=Tier.LIGHT,
        locked=Tier.LIGHT,
        served=served,
        confidence=1.0,
        reasons=("title_request", *privacy_reasons),
        secondary=ref != candidates[0][1],
    )


def _resolve(
    raw: Mapping[str, Any],
    messages: list[object],
    models: TierModels,
    decision: Decision,
    session: str | None,
    turn: str,
    lock: TierLock,
    error_streak_limit: int | None,
    accepts: Callable[[str], bool] | None,
    privacy: PrivacyPolicy | None,
    classifier_ms: int = 0,
) -> AutoDecision:
    # No session_id: decide per request, no lock (avoids sharing a lock across sessions).
    locked_tier = (
        decision.tier if session is None else lock.decide(session, turn, decision.tier)
    )
    escalations: tuple[str, ...] = ()
    if (
        session is not None
        and error_streak_limit is not None
        and trailing_tool_error_streak(messages) >= error_streak_limit
    ):
        lock.escalate(session, turn, "tool_error_streak")
        locked_tier = lock.decide(session, turn, locked_tier)
        escalations = ("tool_error_streak",)
    candidates, privacy_reasons = apply_privacy(
        models.candidates(locked_tier), raw, privacy
    )
    served, ref = _choose(candidates, accepts)
    logger.info(
        "AUTO decision: proposed={} locked={} served={} model={} signals={} turn={}",
        decision.tier.value,
        locked_tier.value,
        served.value,
        ref,
        ",".join(decision.reasons),
        turn,
    )
    return AutoDecision(
        model=ref,
        session=session,
        turn=turn,
        proposed=decision.tier,
        locked=locked_tier,
        served=served,
        confidence=decision.confidence,
        reasons=(*decision.reasons, *privacy_reasons),
        secondary=ref != candidates[0][1],
        escalations=escalations,
        classifier_ms=classifier_ms,
    )


def select_auto_model(
    raw: Mapping[str, Any],
    models: TierModels,
    lock: TierLock = TIER_LOCK,
    error_streak_limit: int | None = None,
    accepts: Callable[[str], bool] | None = None,
    privacy: PrivacyPolicy | None = None,
) -> str:
    return route_auto(
        raw,
        models,
        lock,
        error_streak_limit=error_streak_limit,
        accepts=accepts,
        privacy=privacy,
    ).model


def _choose(
    candidates: tuple[tuple[Tier, str], ...],
    accepts: Callable[[str], bool] | None,
) -> tuple[Tier, str]:
    """First candidate the request fits. If none fit, send the first and let the provider fail."""
    if not candidates:
        raise InvalidRequestError(
            "model 'auto' has no candidates: no AUTO_*_MODELS are configured and no "
            "provider models were discovered yet."
        )
    if accepts is None:
        return candidates[0]
    for tier, ref in candidates:
        if accepts(ref):
            return tier, ref
        logger.info("AUTO skip model={} reason=capability", ref)
    logger.warning("AUTO no capable model; sending {}", candidates[0][1])
    return candidates[0]
