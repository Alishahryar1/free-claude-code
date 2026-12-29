"""Auto-Prompter: generates recovery prompts after 5xx errors before any public output."""

import math
import random
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from loguru import logger

from free_claude_code.application.plan_supervisor import PlanSupervisor
from free_claude_code.application.ports import (
    ModelInfoLookup,
    ProviderCall,
    ProviderResolver,
)
from free_claude_code.application.response_collection import collect_response
from free_claude_code.config.constants import DEFAULT_AUTO_PROMPTER_MODEL
from free_claude_code.config.model_refs import parse_model_name, parse_provider_type
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    Message,
    MessagesRequest,
    aggregate_anthropic_sse_to_message,
)
from free_claude_code.core.anthropic.models import ThinkingConfig
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    current_stream_delivery,
)


@dataclass(slots=True, frozen=True)
class AutoPrompterConfig:
    """Configuration for the Auto-Prompter behavior."""

    enabled: bool = False
    restarter_enabled: bool = False
    model: str = DEFAULT_AUTO_PROMPTER_MODEL
    base_delay_seconds: float = 180.0
    max_delay_seconds: float = 360.0
    jitter: float = 1.0
    plan_enabled: bool = False
    plan_discovery_mode: str = "ask_model"
    plan_max_iterations: int = 0


def poisson_sample(rng: random.Random, mean: float) -> int:
    """Knuth sampler for a Poisson-distributed non-negative integer."""
    if mean <= 0:
        return 0
    limit = math.exp(-mean)
    product = 1.0
    count = 0
    while True:
        count += 1
        product *= rng.random()
        if product <= limit:
            return count - 1


def _message_text(message: object) -> str:
    """Extract the concatenated text blocks from an aggregated Anthropic message.

    ``aggregate_anthropic_sse_to_message`` returns a plain JSON body mapping, so
    the content blocks are read as dictionaries rather than model objects.
    """

    if not isinstance(message, Mapping):
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip()
        blocks = cast(list[object], content) if isinstance(content, list) else []
    else:
        raw_content = cast(Mapping[str, object], message).get("content")
        blocks = (
            cast(list[object], raw_content) if isinstance(raw_content, list) else []
        )

    text_parts: list[str] = []
    for block in blocks:
        if isinstance(block, Mapping):
            text = cast(Mapping[str, object], block).get("text")
            if isinstance(text, str) and len(text) > 0:
                text_parts.append(text)
            continue
        text = getattr(block, "text", None)
        if isinstance(text, str) and len(text) > 0:
            text_parts.append(text)
    return "\n".join(text_parts).strip()


class AutoPrompter:
    """Generates recovery prompts after 5xx errors occurring before any public output."""

    def __init__(
        self,
        settings: Settings,
        provider_resolver: ProviderResolver,
        model_info_lookup: ModelInfoLookup,
        *,
        plan_supervisor: PlanSupervisor | None = None,
    ) -> None:
        self._settings = settings
        self._provider_resolver = provider_resolver
        self._model_info_lookup = model_info_lookup
        self._plan_supervisor = plan_supervisor
        self._config = AutoPrompterConfig(
            enabled=settings.auto_prompter_enabled,
            restarter_enabled=settings.auto_restarter_enabled,
            model=(
                settings.auto_restarter_model
                if settings.auto_restarter_enabled
                else settings.auto_prompter_model
            ),
            base_delay_seconds=(
                settings.auto_restarter_base_delay_seconds
                if settings.auto_restarter_enabled
                else settings.auto_prompter_base_delay_seconds
            ),
            max_delay_seconds=(
                settings.auto_restarter_max_delay_seconds
                if settings.auto_restarter_enabled
                else settings.auto_prompter_max_delay_seconds
            ),
            plan_enabled=settings.auto_prompter_plan_enabled,
            plan_discovery_mode=settings.auto_prompter_plan_discovery_mode,
            plan_max_iterations=settings.auto_prompter_plan_max_iterations,
        )
        self._last_pre_error_message: str | None = None
        self._original_user_request: str | None = None
        self._error_attempt_time: float | None = None

    # ------------------------------------------------------------------
    # Configuration access
    # ------------------------------------------------------------------

    @property
    def config(self) -> AutoPrompterConfig:
        return self._config

    @config.setter
    def config(self, value: AutoPrompterConfig) -> None:
        self._config = value

    # ------------------------------------------------------------------
    # State tracking for error -> recovery pipeline
    # ------------------------------------------------------------------

    def record_error_start(
        self, request: MessagesRequest, delivery_state: StreamDeliveryState
    ) -> None:
        """Call when a 5xx error occurs pre-start (before any public chunk)."""

        delivery = current_stream_delivery()
        if delivery is None:
            return

        # Only trigger if no public output has been released yet
        if delivery.content_released:
            return

        # Store the original user request from the request messages
        messages = request.messages
        self._original_user_request = self._extract_user_text(messages)

        # Store the last message before the error (the most recent user/assistant message
        # that was part of the request before the error occurred)
        self._last_pre_error_message = self._extract_last_message_text(messages)

        self._error_attempt_time = time.monotonic()
        logger.debug(
            "Auto-Prompter: recorded 5xx error pre-start; original_request={}, "
            "last_message={}",
            self._original_user_request[:60]
            if self._original_user_request is not None
            and len(self._original_user_request) > 0
            else None,
            self._last_pre_error_message[:60]
            if self._last_pre_error_message is not None
            and len(self._last_pre_error_message) > 0
            else None,
        )

    def _extract_user_text(self, messages: Sequence[Message]) -> str:
        """Extract the original user request text from request messages."""
        for message in reversed(messages):
            if message.role == "user":
                text = _message_text(message)
                if len(text) > 0:
                    return text
        return ""

    def _extract_last_message_text(self, messages: Sequence[Message]) -> str:
        """Extract the text of the last message before the error."""
        for message in reversed(messages):
            if message.role != "user":
                text = _message_text(message)
                if len(text) > 0:
                    return text
        return ""

    # ------------------------------------------------------------------
    # Recovery prompt generation
    # ------------------------------------------------------------------

    async def generate_recovery_prompt(self, request: MessagesRequest) -> str | None:
        """Generate a recovery prompt using the configured auto-prompting model.

        Returns a continuation instruction string (<200 words) to append to the
        request for the next attempt, or None if auto-prompter is not enabled or
        conditions aren't met.
        """
        if not self.is_auto_prompter_enabled():
            return None

        delivery = current_stream_delivery()
        if delivery is None or delivery.content_released:
            return None

        messages = request.messages
        original_user_request = self._extract_user_text(messages)
        last_pre_error_message = self._extract_last_message_text(messages)
        if len(last_pre_error_message) == 0:
            last_pre_error_message = original_user_request
        if len(original_user_request) == 0 or len(last_pre_error_message) == 0:
            return None

        # Auto-Restarter owns the recovery model; plan evaluation uses the
        # separate Auto-Prompter model.
        model_ref = self._config.model
        try:
            continuation = await self._classify_with_model(
                request,
                model_ref=model_ref,
                task_text=self.build_prompt_task_text(
                    original_user_request, last_pre_error_message
                ),
            )
            return continuation if len(continuation) > 0 else None
        except Exception as error:
            logger.warning(
                "Auto-Prompter: model {} failed ({}); will not append recovery prompt",
                model_ref,
                type(error).__name__,
            )
            return None

    def build_prompt_task_text(
        self, original_user_request: str, last_pre_error_message: str
    ) -> str:
        """Build the task text for the auto-prompting model."""
        parts = []
        if len(original_user_request) > 0:
            parts.append(f"Original user request: {original_user_request}")
        if len(last_pre_error_message) > 0:
            parts.append(f"Last message before error: {last_pre_error_message}")
        parts.append(
            "Generate a concise continuation instruction (under 200 words) that "
            "tells the model how to proceed with the coding task after the 5xx error. "
            "The instruction should be practical and directly continue the interrupted "
            "task. Return only the instruction text, no reasoning or analysis."
        )
        return "\n\n".join(parts)

    async def _classify_with_model(
        self,
        request: MessagesRequest,
        *,
        model_ref: str,
        task_text: str,
    ) -> str:
        """Use the specified model to generate a recovery prompt."""

        provider_id = parse_provider_type(model_ref)
        model = parse_model_name(model_ref)

        prompt_request = MessagesRequest(
            model=model,
            messages=[Message(role="user", content=task_text)],
            system=getattr(request, "system", None),
            max_tokens=256,
            stream=False,
            thinking=ThinkingConfig(type="disabled", enabled=False),
        )

        provider = await self._provider_resolver(provider_id, 1)
        call = ProviderCall(
            request_id=f"auto_prompter:{model_ref}",
            response_model=prompt_request.model,
            reasoning=ReasoningPolicy.off(),
            input_tokens=self._count_tokens(prompt_request.messages),
            model_info=self._model_info_lookup(provider_id, model),
        )

        stream = provider.stream_messages(prompt_request, call)
        frames = await collect_response(stream, protocol="messages")

        async def frame_stream() -> AsyncIterator[str]:
            for frame in frames:
                yield frame

        message, error, complete = await aggregate_anthropic_sse_to_message(
            frame_stream()
        )

        if error is not None or not complete:
            raise RuntimeError("Auto-prompting model returned incomplete response.")

        result = _message_text(message)

        # Cap at 200 words
        words = result.split()
        if len(words) > 200:
            result = " ".join(words[:200])

        return result

    async def ask_auto_prompter_model_text(self, prompt: str) -> str:
        """Send arbitrary text to the configured auto-prompter model and return its reply."""

        model_ref = self._settings.auto_prompter_model
        provider_id = parse_provider_type(model_ref)
        model = parse_model_name(model_ref)

        request = MessagesRequest(
            model=model,
            messages=[Message(role="user", content=prompt)],
            system=None,
            max_tokens=512,
            stream=False,
            thinking=ThinkingConfig(type="disabled", enabled=False),
        )
        provider = await self._provider_resolver(provider_id, 1)
        call = ProviderCall(
            request_id=f"auto_prompter:plan:{model_ref}",
            response_model=request.model,
            reasoning=ReasoningPolicy.off(),
            input_tokens=self._count_tokens(request.messages),
            model_info=self._model_info_lookup(provider_id, model),
        )

        stream = provider.stream_messages(request, call)
        frames = await collect_response(stream, protocol="messages")

        async def frame_stream() -> AsyncIterator[str]:
            for frame in frames:
                yield frame

        message, error, complete = await aggregate_anthropic_sse_to_message(
            frame_stream()
        )
        if error is not None or not complete:
            raise RuntimeError("Auto-prompter plan model returned incomplete response.")

        return _message_text(message)

    @property
    def plan_supervisor(self) -> PlanSupervisor | None:
        """Return the plan supervisor when plan supervision is enabled."""
        if not self._settings.auto_prompter_plan_enabled:
            return None
        if self._plan_supervisor is None:
            self._plan_supervisor = PlanSupervisor(
                discovery_mode=self._settings.auto_prompter_plan_discovery_mode,
                max_iterations=self._settings.auto_prompter_plan_max_iterations,
            )
        return self._plan_supervisor

    def _count_tokens(self, messages: Sequence[Message]) -> int:
        """Count tokens in messages using the token counter."""
        from free_claude_code.core.anthropic import get_token_count

        return get_token_count(messages, None, None)

    # ------------------------------------------------------------------
    # Backoff timing
    # ------------------------------------------------------------------

    def compute_backoff_delay(self, attempt: int) -> float:
        """Compute the delay in seconds for the given attempt number.

        Uses exponential backoff starting at base_delay_seconds, capped at
        max_delay_seconds, with a Poisson-distributed deviation factor.
        """
        if attempt < 1:
            attempt = 1

        exponent = max(0, attempt - 1)
        base_delay = self._config.base_delay_seconds
        max_delay = self._config.max_delay_seconds
        # Apply jitter to the uncapped exponential backoff so the deviation factor
        # always has effect, then cap the final result at max_delay.
        backoff = base_delay * (2.0**exponent)
        noise = poisson_sample(random.Random(), self._config.jitter)
        deviation_factor = 1.0 + noise / 10.0
        return min(max_delay, max(0.1, backoff * deviation_factor))

    # ------------------------------------------------------------------
    # Error classification helper
    # ------------------------------------------------------------------

    def is_retryable_5xx(self, failure: ExecutionFailure) -> bool:
        """Check if a failure is a retryable 5xx error (pre-start only)."""
        if failure.status_code < 500 or failure.status_code > 599:
            return False
        # Only retry if content has not been released yet
        delivery = current_stream_delivery()
        if delivery is None:
            return True  # No delivery state, conservative: allow retry
        return not delivery.content_released

    def is_auto_prompter_enabled(self) -> bool:
        """Check if auto-prompter (plan evaluator or auto-restarter) is enabled in settings."""
        return (
            self._settings.auto_prompter_enabled
            or self._settings.auto_restarter_enabled
        )


# Only plan state is shared across requests. Provider resolvers and model lookups
# remain owned by each request-scoped AutoPrompter.
_plan_supervisor: PlanSupervisor | None = None
_plan_supervisor_config: tuple[str, int] | None = None


def get_auto_prompter(
    settings: Settings,
    provider_resolver: ProviderResolver,
    model_info_lookup: ModelInfoLookup,
) -> AutoPrompter:
    """Create request-owned prompting state and share only session plan state."""
    global _plan_supervisor, _plan_supervisor_config
    desired_config = AutoPrompterConfig(
        enabled=settings.auto_prompter_enabled,
        restarter_enabled=settings.auto_restarter_enabled,
        model=(
            settings.auto_restarter_model
            if settings.auto_restarter_enabled
            else settings.auto_prompter_model
        ),
        base_delay_seconds=(
            settings.auto_restarter_base_delay_seconds
            if settings.auto_restarter_enabled
            else settings.auto_prompter_base_delay_seconds
        ),
        max_delay_seconds=(
            settings.auto_restarter_max_delay_seconds
            if settings.auto_restarter_enabled
            else settings.auto_prompter_max_delay_seconds
        ),
        plan_enabled=settings.auto_prompter_plan_enabled,
        plan_discovery_mode=settings.auto_prompter_plan_discovery_mode,
        plan_max_iterations=settings.auto_prompter_plan_max_iterations,
    )
    supervisor = None
    if desired_config.plan_enabled:
        supervisor_config = (
            desired_config.plan_discovery_mode,
            desired_config.plan_max_iterations,
        )
        if _plan_supervisor is None or _plan_supervisor_config != supervisor_config:
            _plan_supervisor = PlanSupervisor(
                discovery_mode=desired_config.plan_discovery_mode,
                max_iterations=desired_config.plan_max_iterations,
            )
            _plan_supervisor_config = supervisor_config
        supervisor = _plan_supervisor
    return AutoPrompter(
        settings,
        provider_resolver,
        model_info_lookup,
        plan_supervisor=supervisor,
    )
