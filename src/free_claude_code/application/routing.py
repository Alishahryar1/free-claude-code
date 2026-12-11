"""Model routing for Claude-compatible requests."""

from dataclasses import dataclass, replace

from loguru import logger

from free_claude_code.application.errors import (
    InvalidRequestError,
    UnknownProviderError,
)
from free_claude_code.config.model_refs import (
    is_retired_model_ref,
    parse_model_name,
    parse_provider_type,
    replace_retired_model_ref,
)
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    MessagesRequest,
    NativeTokenCountRequest,
    TokenCountRequest,
)
from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gateway_model_ids import (
    DESKTOP_MODEL_PREFIX,
    DESKTOP_NO_THINKING_PREFIX,
    decode_gateway_model_id,
)
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.trace import trace_event

from .reasoning import (
    resolve_chat_reasoning_policy,
    resolve_gemini_reasoning_policy,
    resolve_reasoning_policy,
    resolve_responses_reasoning_policy,
)

_ROUTE_SETTINGS = (
    ("fable", "model_fable", "reasoning_fable"),
    ("opus", "model_opus", "reasoning_opus"),
    ("sonnet", "model_sonnet", "reasoning_sonnet"),
    ("haiku", "model_haiku", "reasoning_haiku"),
)


@dataclass(frozen=True, slots=True)
class ProviderModelTarget:
    """One canonical provider/model execution target."""

    provider_id: str
    provider_model: str
    provider_model_ref: str
    api_key_number: int = 1


@dataclass(frozen=True, slots=True)
class ProviderModelCandidate:
    """One execution target with a candidate-local reasoning preference."""

    target: ProviderModelTarget
    reasoning_preference: ReasoningPreference = ReasoningPreference.INHERIT
    tier: str | None = None


@dataclass(frozen=True, slots=True)
class ResolvedModelRoute:
    """One public model resolved to a primary and ordered fallbacks."""

    original_model: str
    primary: ProviderModelTarget
    fallbacks: tuple[ProviderModelCandidate, ...]
    reasoning_preference: ReasoningPreference


@dataclass(frozen=True, slots=True)
class RoutedMessagesRequest:
    request: MessagesRequest
    resolved: ResolvedModelRoute
    reasoning: ReasoningPolicy


@dataclass(frozen=True, slots=True)
class RoutedNativeMessagesRequest:
    request: NativeMessagesRequest
    resolved: ResolvedModelRoute


def supports_native_messages(provider_id: str) -> bool:
    descriptor = PROVIDER_CATALOG.get(provider_id)
    return descriptor is not None and descriptor.native_messages_passthrough


@dataclass(frozen=True, slots=True)
class RoutedResponsesRequest:
    request: OpenAIResponsesRequest
    resolved: ResolvedModelRoute
    reasoning: ReasoningPolicy


@dataclass(frozen=True, slots=True)
class RoutedGeminiRequest:
    request: GeminiRequest
    resolved: ResolvedModelRoute
    reasoning: ReasoningPolicy


@dataclass(frozen=True, slots=True)
class RoutedChatRequest:
    request: ChatRequest
    resolved: ResolvedModelRoute
    reasoning: ReasoningPolicy


@dataclass(frozen=True, slots=True)
class RoutedTokenCountRequest:
    request: TokenCountRequest | NativeTokenCountRequest
    resolved: ResolvedModelRoute


class ModelRouter:
    """Resolve incoming Claude model names to configured provider/model pairs."""

    def __init__(self, settings: Settings):
        self._settings = settings

    def resolve(self, claude_model_name: str) -> ResolvedModelRoute:
        (
            direct_provider_id,
            direct_provider_model,
            force_reasoning_off,
        ) = self._direct_provider_model(claude_model_name)
        if direct_provider_id is not None and direct_provider_model is not None:
            reasoning_preference = (
                ReasoningPreference.OFF
                if force_reasoning_off
                else self._settings.reasoning_policy
            )
            logger.debug(
                "MODEL DIRECT: '{}' -> provider='{}' model='{}' reasoning={}",
                claude_model_name,
                direct_provider_id,
                direct_provider_model,
                reasoning_preference.value,
            )
            primary = self._target(direct_provider_id, direct_provider_model)
            return ResolvedModelRoute(
                original_model=claude_model_name,
                primary=primary,
                fallbacks=self._fallback_targets(primary),
                reasoning_preference=reasoning_preference,
            )

        provider_model_ref = self._resolve_model_ref(claude_model_name)
        route = self._matched_route(claude_model_name)
        reasoning_preference = self._resolve_reasoning_preference(claude_model_name)
        primary = self._target_from_ref(provider_model_ref)
        if primary.provider_model != claude_model_name:
            logger.debug(
                "MODEL MAPPING: '{}' -> '{}'",
                claude_model_name,
                primary.provider_model,
            )
        return ResolvedModelRoute(
            original_model=claude_model_name,
            primary=primary,
            fallbacks=self._fallback_targets(
                primary,
                route=route,
                primary_reasoning=reasoning_preference,
            ),
            reasoning_preference=reasoning_preference,
        )

    def tier_for_model(self, model_name: str) -> str | None:
        direct_provider_id, _, _ = self._direct_provider_model(model_name)
        if direct_provider_id is not None:
            return None
        route = self._matched_route(model_name)
        return route[0] if route is not None else None

    def resolve_assigned_messages_request(
        self,
        request: MessagesRequest,
        *,
        tier: str,
        effort: ReasoningPreference,
    ) -> RoutedMessagesRequest:
        """Resolve a prompt-classified tier while retaining the public model name."""
        if tier not in {"fable", "opus", "sonnet", "haiku"}:
            raise ValueError(f"Unknown prompt-routing tier: {tier}")
        routed = self.resolve_messages_request(
            request.model_copy(update={"model": f"claude-{tier}-4"})
        )
        tier_efforts = {
            "fable": ReasoningPreference.XHIGH,
            "opus": ReasoningPreference.HIGH,
            "sonnet": ReasoningPreference.MEDIUM,
            "haiku": ReasoningPreference.LOW,
        }
        resolved = replace(
            routed.resolved,
            original_model=request.model,
            reasoning_preference=effort,
            fallbacks=tuple(
                replace(
                    candidate,
                    reasoning_preference=tier_efforts[candidate.tier],
                )
                if effort is not ReasoningPreference.CLIENT
                and candidate.tier in tier_efforts
                else candidate
                for candidate in routed.resolved.fallbacks
            ),
        )
        return replace(
            routed,
            resolved=resolved,
            reasoning=resolve_reasoning_policy(request, effort),
        )

    def _target_from_ref(
        self, provider_model_ref: str, api_key_number: int = 1
    ) -> ProviderModelTarget:
        return self._target(
            parse_provider_type(provider_model_ref),
            parse_model_name(provider_model_ref),
            api_key_number,
        )

    def _target(
        self, provider_id: str, provider_model: str, api_key_number: int = 1
    ) -> ProviderModelTarget:
        self._validate_provider_id(provider_id)
        return ProviderModelTarget(
            provider_id=provider_id,
            provider_model=provider_model,
            provider_model_ref=f"{provider_id}/{provider_model}",
            api_key_number=api_key_number,
        )

    def _fallback_targets(
        self,
        primary: ProviderModelTarget,
        *,
        route: tuple[str, str, str] | None = None,
        primary_reasoning: ReasoningPreference = ReasoningPreference.INHERIT,
    ) -> tuple[ProviderModelCandidate, ...]:
        candidates: list[ProviderModelCandidate] = []
        primary_candidate = ProviderModelCandidate(primary, primary_reasoning)

        def append_candidate(candidate: ProviderModelCandidate) -> None:
            if (
                candidate.target == primary_candidate.target
                and candidate.reasoning_preference
                == primary_candidate.reasoning_preference
            ):
                return
            if any(
                existing.target == candidate.target
                and existing.reasoning_preference == candidate.reasoning_preference
                for existing in candidates
            ):
                return
            candidates.append(candidate)

        if route is not None:
            fallbacks_by_tier = {
                "fable": (
                    ("opus", self._settings.model_opus, self._settings.reasoning_opus),
                    (
                        "sonnet",
                        self._settings.model_sonnet,
                        self._settings.reasoning_sonnet,
                    ),
                    (
                        "haiku",
                        self._settings.model_haiku,
                        self._settings.reasoning_haiku,
                    ),
                ),
                "opus": (
                    (
                        "sonnet",
                        self._settings.model_sonnet,
                        self._settings.reasoning_sonnet,
                    ),
                    (
                        "haiku",
                        self._settings.model_haiku,
                        self._settings.reasoning_haiku,
                    ),
                ),
                "sonnet": (
                    (
                        "haiku",
                        self._settings.model_haiku,
                        self._settings.reasoning_haiku,
                    ),
                ),
                "haiku": (),
            }
            for tier, model_ref, preference in fallbacks_by_tier[route[0]]:
                if model_ref is None:
                    continue
                candidate = ProviderModelCandidate(
                    self._target_from_ref(model_ref),
                    preference,
                    tier=tier,
                )
                append_candidate(candidate)

            default = ProviderModelCandidate(
                self._target_from_ref(self._settings.model),
                self._settings.reasoning_policy,
                tier="default",
            )
            append_candidate(default)

        for entry in self._settings.model_fallbacks or ():
            candidate = ProviderModelCandidate(
                self._target_from_ref(entry.model, entry.api_key_number),
                entry.reasoning,
            )
            if candidate.target != primary:
                append_candidate(candidate)

        return tuple(candidates)

    def _validate_provider_id(self, provider_id: str) -> None:
        if provider_id not in self._settings.provider_ids:
            raise UnknownProviderError.for_provider(
                provider_id, self._settings.provider_ids
            )

    def _direct_provider_model(
        self, model_name: str
    ) -> tuple[str | None, str | None, bool]:
        try:
            decoded = decode_gateway_model_id(model_name)
        except ValueError:
            raise InvalidRequestError("Invalid Claude Desktop model ID") from None
        candidate = (
            f"{decoded.provider_id}/{decoded.provider_model}"
            if decoded is not None
            else model_name
        )
        if is_retired_model_ref(candidate):
            return (
                parse_provider_type(self._settings.model),
                parse_model_name(self._settings.model),
                decoded.force_reasoning_off if decoded is not None else False,
            )
        replacement = replace_retired_model_ref(candidate)
        if replacement != candidate:
            return (
                parse_provider_type(replacement),
                parse_model_name(replacement),
                decoded.force_reasoning_off if decoded is not None else False,
            )
        if decoded is not None:
            if decoded.provider_id not in self._settings.provider_ids:
                if decoded.provider_id.startswith("custom_") or model_name.partition(
                    "/"
                )[0] in {
                    DESKTOP_MODEL_PREFIX,
                    DESKTOP_NO_THINKING_PREFIX,
                }:
                    raise UnknownProviderError.for_provider(
                        decoded.provider_id, self._settings.provider_ids
                    )
                return None, None, False
            return (
                decoded.provider_id,
                decoded.provider_model,
                decoded.force_reasoning_off,
            )

        provider_id, separator, provider_model = model_name.partition("/")
        if not separator:
            return None, None, False
        if provider_id not in self._settings.provider_ids:
            if provider_id.startswith("custom_"):
                raise UnknownProviderError.for_provider(
                    provider_id, self._settings.provider_ids
                )
            return None, None, False
        if not provider_model:
            return None, None, False
        return provider_id, provider_model, False

    def _resolve_model_ref(self, claude_model_name: str) -> str:
        """Resolve a Claude model name to the configured provider/model ref."""

        route = self._matched_route(claude_model_name)
        if route is not None:
            model: object = getattr(self._settings, route[1])
            if isinstance(model, str):
                return model
        return self._settings.model

    def _resolve_reasoning_preference(
        self, claude_model_name: str
    ) -> ReasoningPreference:
        """Resolve a route override without inspecting the provider model."""

        route = self._matched_route(claude_model_name)
        if route is not None:
            preference: ReasoningPreference = getattr(self._settings, route[2])
            if preference is not ReasoningPreference.INHERIT:
                return preference
        return self._settings.reasoning_policy

    @staticmethod
    def _matched_route(model_name: str) -> tuple[str, str, str] | None:
        normalized = model_name.lower()
        return next(
            (route for route in _ROUTE_SETTINGS if route[0] in normalized),
            None,
        )

    def route_native_messages(
        self,
        request: NativeMessagesRequest,
        resolved: ResolvedModelRoute,
    ) -> RoutedNativeMessagesRequest:
        eligible = tuple(
            candidate
            for candidate in resolved.fallbacks
            if supports_native_messages(candidate.target.provider_id)
        )
        trace_event(
            stage="routing",
            event="free_claude_code.api.route.messages_contract",
            source="application",
            contract="native",
            excluded_fallbacks=tuple(
                candidate.target.provider_model_ref
                for candidate in resolved.fallbacks
                if candidate not in eligible
            ),
        )
        return RoutedNativeMessagesRequest(
            request, replace(resolved, fallbacks=eligible)
        )

    def resolve_messages_request(
        self, request: MessagesRequest
    ) -> RoutedMessagesRequest:
        """Return an internal routed request context."""
        resolved = self.resolve(request.model)
        routed = request.model_copy(deep=True)
        routed.model = resolved.primary.provider_model
        return RoutedMessagesRequest(
            request=routed,
            resolved=resolved,
            reasoning=resolve_reasoning_policy(
                routed,
                resolved.reasoning_preference,
            ),
        )

    def resolve_token_count_request(
        self,
        request: TokenCountRequest | NativeTokenCountRequest,
        *,
        resolved: ResolvedModelRoute | None = None,
    ) -> RoutedTokenCountRequest:
        """Return an internal token-count request context."""
        resolved = resolved or self.resolve(request.model)
        routed = request.model_copy(
            update={"model": resolved.primary.provider_model}, deep=True
        )
        return RoutedTokenCountRequest(request=routed, resolved=resolved)

    def resolve_responses_request(
        self,
        request: OpenAIResponsesRequest,
    ) -> RoutedResponsesRequest:
        """Route a Responses request without converting its protocol shape."""

        resolved = self.resolve(request.model)
        routed = request.model_copy(deep=True)
        routed.model = resolved.primary.provider_model
        return RoutedResponsesRequest(
            request=routed,
            resolved=resolved,
            reasoning=resolve_responses_reasoning_policy(
                routed,
                resolved.reasoning_preference,
            ),
        )

    def resolve_gemini_request(self, request: GeminiRequest) -> RoutedGeminiRequest:
        resolved = self.resolve(request.model)
        return RoutedGeminiRequest(
            request=request.model_copy(
                update={"model": resolved.primary.provider_model}, deep=True
            ),
            resolved=resolved,
            reasoning=resolve_gemini_reasoning_policy(
                request, resolved.reasoning_preference
            ),
        )

    def resolve_chat_request(self, request: ChatRequest) -> RoutedChatRequest:
        resolved = self.resolve(request.model)
        return RoutedChatRequest(
            request=request.model_copy(
                update={"model": resolved.primary.provider_model}, deep=True
            ),
            resolved=resolved,
            reasoning=resolve_chat_reasoning_policy(
                request, resolved.reasoning_preference
            ),
        )
