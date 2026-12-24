"""Provider execution shared by inbound API adapters."""

import asyncio
import json
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping
from contextlib import aclosing
from types import MappingProxyType
from typing import cast

from loguru import logger

from free_claude_code.config.loader import get_settings
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    ContentBlockImage,
    ContentBlockText,
    ContentBlockToolResult,
    Message,
    MessagesRequest,
    anthropic_request_snapshot,
    get_token_count,
)
from free_claude_code.core.anthropic.models import MessageContentBlock
from free_claude_code.core.anthropic.tokens import TokenCounter
from free_claude_code.core.async_iterators import try_close_async_iterator
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.gemini.tokens import estimate_gemini_input_tokens
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    estimate_responses_input_tokens,
)
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
    current_stream_delivery,
)
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.core.token_estimation import estimate_text_tokens
from free_claude_code.core.trace import (
    close_stream_input,
    extract_claude_session_id_from_headers,
    trace_event,
    traced_async_stream,
)

from .auto_prompting import get_auto_prompter
from .code_sessions.models import CodeItem
from .code_sessions.ports import CodeStore
from .model_fallback import CandidateStreamOpener, WireApi, stream_model_candidates
from .plan_supervisor import PlanDiscoveryInput, PlanSupervisor
from .ports import ModelInfoLookup, ProviderCall, ProviderResolver
from .reasoning import (
    client_chat_reasoning_policy,
    client_reasoning_policy,
    client_responses_reasoning_policy,
    prepare_fallback_request,
    resolve_fallback_reasoning,
)
from .routing import (
    ProviderModelCandidate,
    ProviderModelTarget,
    ResolvedModelRoute,
    RoutedChatRequest,
    RoutedGeminiRequest,
    RoutedMessagesRequest,
    RoutedNativeMessagesRequest,
    RoutedResponsesRequest,
)

ResponsesTokenCounter = Callable[[OpenAIResponsesRequest], int]

# Public run outcome kept for plan assessment; raw SSE frames are capped so very long
# streams do not inflate the plan model's prompt.
_PLAN_RUN_OUTCOME_MAX_CHARS = 4000
_LARGE_INLINE_IMAGE_WARNING_BYTES = 100 * 1024
_IMAGE_TEXT_FALLBACK_503_THRESHOLD = 2
_IMAGE_OMISSION_PLACEHOLDER = (
    "[Image omitted after repeated upstream 503 responses; image content unavailable.]"
)


def _inline_image_source_bytes(source: object) -> int:
    if not isinstance(source, dict):
        return 0
    image_source = cast(dict[str, object], source)
    if image_source.get("type") != "base64":
        return 0
    data = image_source.get("data")
    if not isinstance(data, str):
        return 0
    payload = data.strip()
    if payload[:5].lower() == "data:":
        _, separator, payload = payload.partition(",")
        if separator == "":
            return 0
    encoded = "".join(payload.split())
    padding = len(encoded) - len(encoded.rstrip("="))
    return max(0, len(encoded) * 3 // 4 - padding)


def _iter_inline_image_sources(value: object) -> Iterator[object]:
    if isinstance(value, ContentBlockImage):
        yield value.source
    elif isinstance(value, ContentBlockToolResult):
        yield from _iter_inline_image_sources(value.content)
    elif isinstance(value, dict):
        block = cast(dict[str, object], value)
        block_type = block.get("type")
        if block_type == "image":
            yield block.get("source")
        elif block_type == "tool_result":
            yield from _iter_inline_image_sources(block.get("content"))
    elif isinstance(value, list):
        for item in cast(list[object], value):
            yield from _iter_inline_image_sources(item)


def _inline_image_payload_bytes(request: MessagesRequest) -> int:
    return sum(
        _inline_image_source_bytes(source)
        for message in request.messages
        for source in _iter_inline_image_sources(message.content)
    )


def _replace_nested_inline_images(
    value: str | list[object] | dict[str, object],
) -> tuple[str | list[object] | dict[str, object], int]:
    if isinstance(value, list):
        replaced_parts: list[object] = []
        replaced_count = 0
        for item in value:
            if isinstance(item, ContentBlockImage):
                if _inline_image_source_bytes(item.source) > 0:
                    replaced_parts.append(
                        {"type": "text", "text": _IMAGE_OMISSION_PLACEHOLDER}
                    )
                    replaced_count += 1
                else:
                    replaced_parts.append(item)
            elif isinstance(item, dict):
                block = cast(dict[str, object], item)
                if (
                    block.get("type") == "image"
                    and _inline_image_source_bytes(block.get("source")) > 0
                ):
                    replaced_parts.append(
                        {"type": "text", "text": _IMAGE_OMISSION_PLACEHOLDER}
                    )
                    replaced_count += 1
                else:
                    replaced_parts.append(block)
            else:
                replaced_parts.append(item)
        return replaced_parts, replaced_count
    if (
        isinstance(value, dict)
        and value.get("type") == "image"
        and _inline_image_source_bytes(value.get("source")) > 0
    ):
        return {"type": "text", "text": _IMAGE_OMISSION_PLACEHOLDER}, 1
    return value, 0


def _request_without_inline_images(
    request: MessagesRequest,
) -> tuple[MessagesRequest, int]:
    compacted = request.model_copy(deep=True)
    replaced_count = 0
    for message in compacted.messages:
        if not isinstance(message.content, list):
            continue
        updated_blocks: list[MessageContentBlock] = []
        for block in message.content:
            if isinstance(block, ContentBlockImage):
                if _inline_image_source_bytes(block.source) > 0:
                    updated_blocks.append(
                        ContentBlockText(
                            type="text",
                            text=_IMAGE_OMISSION_PLACEHOLDER,
                        )
                    )
                    replaced_count += 1
                else:
                    updated_blocks.append(block)
            elif isinstance(block, ContentBlockToolResult):
                block.content, count = _replace_nested_inline_images(block.content)
                replaced_count += count
                updated_blocks.append(block)
            else:
                updated_blocks.append(block)
        message.content = updated_blocks
    return compacted, replaced_count


class ProviderExecutor:
    """Prepare routed requests and compose their model execution streams."""

    def __init__(
        self,
        provider_resolver: ProviderResolver,
        *,
        token_counter: TokenCounter = get_token_count,
        responses_token_counter: ResponsesTokenCounter = estimate_responses_input_tokens,
        generation_id: int | None = None,
        log_raw_payloads: bool = False,
        request_headers: Mapping[str, str] | None = None,
        model_info_lookup: ModelInfoLookup | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._provider_resolver = provider_resolver
        self._model_info_lookup = (
            model_info_lookup
            if model_info_lookup is not None
            else (lambda _provider, _model: None)
        )
        self._token_counter = token_counter
        self._responses_token_counter = responses_token_counter
        self._generation_id = generation_id
        self._log_raw_payloads = log_raw_payloads
        self._request_headers = MappingProxyType(dict(request_headers or {}))
        self._settings = settings

    def _resolved_settings(self) -> Settings:
        """Return the injected settings, falling back to the process-wide cache.

        The executor is created per request in the API handlers, so the injected
        settings reflect the current managed configuration. The cached fallback
        keeps the executor usable in contexts that construct it without settings.
        """

        return self._settings if self._settings is not None else get_settings()

    def stream_native_messages(
        self,
        routed: RoutedNativeMessagesRequest,
        *,
        request_id: str,
    ) -> AsyncIterator[StreamOutput]:
        native_reasoning = ReasoningPolicy.provider_default()

        async def open_candidate(
            index: int,
            candidate: ProviderModelCandidate,
            continuation: ContinuationSeed | None,
        ) -> AsyncIterator[StreamOutput]:
            target = candidate.target
            provider = await self._provider_resolver(
                target.provider_id, target.api_key_number
            )
            return provider.stream_native_messages(
                routed.request.with_model(target.provider_model),
                ProviderCall(
                    request_id=request_id,
                    response_model=routed.resolved.original_model,
                    reasoning=native_reasoning,
                    # Native forwarding relays the upstream's own usage.
                    input_tokens=0,
                    request_headers=self._request_headers,
                    continuation=continuation,
                    fallback_available=index < len(routed.resolved.fallbacks),
                ),
                reasoning_override=(
                    None
                    if candidate.reasoning_preference
                    in {ReasoningPreference.INHERIT, ReasoningPreference.CLIENT}
                    else resolve_fallback_reasoning(
                        native_reasoning,
                        candidate.reasoning_preference,
                        client=native_reasoning,
                    )
                ),
            )

        messages = routed.request.body["messages"]
        assert isinstance(messages, list)
        return self._response_stream(
            resolved=routed.resolved,
            reasoning=native_reasoning,
            wire_api="messages",
            raw_log_label="FULL_NATIVE_MESSAGES_PAYLOAD",
            raw_log_payload=lambda: routed.request.body,
            request_snapshot=lambda: {
                "model": routed.request.model,
                "message_count": len(messages),
                "contract": "native",
            },
            ingress_count_name="message_count",
            ingress_count=len(messages),
            request_id=request_id,
            open_candidate=open_candidate,
        )

    def stream_messages(
        self,
        routed: RoutedMessagesRequest,
        *,
        raw_log_payload: Callable[[], object],
        request_id: str,
        session_id: str | None = None,
        code_store: CodeStore | None = None,
    ) -> AsyncIterator[StreamOutput]:
        image_bytes = _inline_image_payload_bytes(routed.request)
        if image_bytes > _LARGE_INLINE_IMAGE_WARNING_BYTES:
            logger.warning(
                "Large inline image request; images will be sent unchanged and "
                "replaced with explicit text only after {} consecutive upstream "
                "HTTP 503 failures before output (request_id={}, model={}, "
                "image_bytes={})",
                _IMAGE_TEXT_FALLBACK_503_THRESHOLD,
                request_id,
                routed.resolved.original_model,
                image_bytes,
            )
        input_tokens = self._token_counter(
            routed.request.messages,
            routed.request.system,
            routed.request.tools,
        )
        return self._stream_messages(
            routed,
            raw_log_payload=raw_log_payload,
            request_id=request_id,
            session_id=session_id,
            code_store=code_store,
            initial_input_tokens=input_tokens,
        )

    async def _stream_messages(
        self,
        routed: RoutedMessagesRequest,
        *,
        raw_log_payload: Callable[[], object],
        request_id: str,
        session_id: str | None,
        code_store: CodeStore | None,
        initial_input_tokens: int,
    ) -> AsyncIterator[StreamOutput]:
        """Execute one Anthropic Messages request with optional auto-prompting retry.

        When auto-prompting is enabled, a pre-start 5xx (no public content released yet)
        is retried with an auto-prompter recovery prompt appended to the request, using
        exponential backoff with Poisson jitter. When plan supervision is enabled, each
        completed stop is assessed against the discovered plan and only continued while
        the plan remains incomplete.
        """

        auto_prompter = get_auto_prompter(
            self._resolved_settings(),
            self._provider_resolver,
            self._model_info_lookup or (lambda _provider, _model: None),
        )

        settings = self._resolved_settings()
        plan_enabled = auto_prompter.is_auto_prompter_enabled() and (
            settings.auto_prompter_plan_enabled
        )
        plan_supervisor: PlanSupervisor | None = (
            auto_prompter.plan_supervisor if plan_enabled else None
        )
        # Independent guard: the supervisor enforces its own per-session cap, but the
        # executor also stops at the configured continuation cap so a misbehaving
        # supervisor cannot keep an autonomous loop alive.
        plan_max_iterations = settings.auto_prompter_plan_max_iterations
        plan_continuations = 0
        session_id = (
            session_id
            or extract_claude_session_id_from_headers(self._request_headers)
            or request_id
        )

        max_attempts = max(
            settings.provider_max_attempts, 50
        )  # generous cap; auto-prompter has its own logic
        consecutive_5xx = 0
        delivery_state = current_stream_delivery() or StreamDeliveryState()

        attempt = 1
        while attempt <= max_attempts:
            if attempt > 1:
                delivery_state.begin_attempt()
            content_released = False
            primary_request = routed.request.model_copy(deep=True)
            client_reasoning = client_reasoning_policy(routed.request)
            input_tokens = (
                initial_input_tokens
                if attempt == 1
                else self._token_counter(
                    routed.request.messages,
                    routed.request.system,
                    routed.request.tools,
                )
            )

            open_candidate = self._messages_candidate_opener(
                routed=routed,
                request_id=request_id,
                primary_request=primary_request,
                client_reasoning=client_reasoning,
                input_tokens=input_tokens,
            )

            body: AsyncIterator[StreamOutput] | None = None
            try:
                body = self._response_stream(
                    resolved=routed.resolved,
                    reasoning=routed.reasoning,
                    wire_api="messages",
                    raw_log_label="FULL_PAYLOAD",
                    raw_log_payload=raw_log_payload,
                    request_snapshot=lambda: anthropic_request_snapshot(routed.request),
                    ingress_count_name="message_count",
                    ingress_count=len(routed.request.messages),
                    request_id=request_id,
                    open_candidate=open_candidate,
                )
                run_outcome = ""
                try:
                    while True:
                        try:
                            with bind_stream_delivery(delivery_state):
                                chunk = await anext(body)
                        except StopAsyncIteration:
                            break
                        yield chunk
                        if (
                            plan_enabled
                            and len(run_outcome) < _PLAN_RUN_OUTCOME_MAX_CHARS
                        ):
                            remaining = _PLAN_RUN_OUTCOME_MAX_CHARS - len(run_outcome)
                            run_outcome += chunk.frames[0] if chunk.frames else ""
                            run_outcome = run_outcome[:remaining]
                finally:
                    with bind_stream_delivery(delivery_state):
                        close_error = await try_close_async_iterator(body)
                    if close_error is not None:
                        raise close_error

                content_released = delivery_state.content_released
                # Successful stream (no 5xx) resets the consecutive-5xx counter.
                consecutive_5xx = 0

                if (
                    plan_enabled
                    and plan_supervisor is not None
                    and not content_released
                ):
                    discovery_input = await self._plan_discovery_input(
                        session_id, code_store, routed.request
                    )
                    decision = await plan_supervisor.decide_after_stop(
                        session_id,
                        run_outcome=run_outcome,
                        discovery_input=discovery_input,
                    )
                    if decision.continue_ and decision.message:
                        if (
                            plan_max_iterations
                            and plan_continuations >= plan_max_iterations
                        ):
                            logger.info(
                                "Plan supervisor: executor continuation cap {} "
                                "reached for session {}; stopping",
                                plan_max_iterations,
                                session_id,
                            )
                            return
                        plan_continuations += 1
                        routed.request.messages.append(
                            Message(role="user", content=decision.message)
                        )
                        attempt += 1
                        continue
                return
            except ExecutionFailure as failure:
                content_released = delivery_state.content_released
                is_5xx = 500 <= (failure.status_code or 0) <= 599
                if is_5xx:
                    consecutive_5xx += 1
                else:
                    consecutive_5xx = 0
                # Check if auto-prompter or auto-restarter should trigger:
                # - 5xx status code
                # - auto-prompter or auto-restarter enabled in settings
                # - no public output emitted yet (content_released == False)
                _auto_prompter_enabled = (
                    auto_prompter.is_auto_prompter_enabled()
                    or settings.auto_restarter_enabled
                )
                if _auto_prompter_enabled and is_5xx and not content_released:
                    # Excessive consecutive 5xx: log warning; restart is never
                    # auto-executed without explicit user confirmation.
                    if (
                        settings.auto_restarter_max_consecutive_5xx > 0
                        and consecutive_5xx
                        >= settings.auto_restarter_max_consecutive_5xx
                    ):
                        logger.warning(
                            "Auto-Restarter: {} consecutive 5xx failures "
                            "(threshold {}); server restart may be needed. "
                            "Restart is not auto-executed; confirm manually.",
                            consecutive_5xx,
                            settings.auto_restarter_max_consecutive_5xx,
                        )
                    # Generate recovery prompt using the configured auto-prompter model
                    try:
                        with bind_stream_delivery(delivery_state):
                            prompt = await auto_prompter.generate_recovery_prompt(
                                routed.request
                            )
                        if prompt:
                            # Append recovery prompt to request messages
                            recovery_msg = Message(role="user", content=prompt)
                            routed.request.messages.append(recovery_msg)
                            # Exponential backoff with Poisson jitter
                            delay = auto_prompter.compute_backoff_delay(attempt)
                            await asyncio.sleep(delay)
                            # Continue to next attempt with the recovery prompt
                            attempt += 1
                            continue
                    except Exception as error:
                        logger.warning(
                            "Auto-Restarter: recovery prompt generation failed ({}), "
                            "falling through to plan-supervisor fallback",
                            type(error).__name__,
                        )
                    # If auto-prompt did not produce a recovery prompt, try plan-supervisor
                    # continuation so that when retries stop we still attempt to continue
                    # rather than immediately failing.
                    if plan_enabled and plan_supervisor is not None:
                        discovery_input = await self._plan_discovery_input(
                            session_id, code_store, routed.request
                        )
                        decision = await plan_supervisor.decide_after_stop(
                            session_id,
                            run_outcome="",
                            discovery_input=discovery_input,
                        )
                        if decision.continue_ and decision.message:
                            logger.info(
                                "Auto-Prompter: continuing after auto-prompt failure "
                                "for session {} (reason: {})",
                                session_id,
                                decision.reason,
                            )
                            recovery_msg = Message(
                                role="user", content=decision.message
                            )
                            routed.request.messages.append(recovery_msg)
                            plan_continuations += 1
                            attempt += 1
                            continue
                        logger.info(
                            "Auto-Prompter: stopping after auto-prompt failure "
                            "for session {} (reason: {})",
                            session_id,
                            decision.reason,
                        )
                        # Do not re-raise; exit the retry loop cleanly.
                        return
                # If the 5xx pre-output condition is not met, or plan supervision is not
                # enabled, re-raise the original failure.
                raise

            attempt += 1

    def _messages_candidate_opener(
        self,
        *,
        routed: RoutedMessagesRequest,
        request_id: str,
        primary_request: MessagesRequest,
        client_reasoning: ReasoningPolicy,
        input_tokens: int,
    ) -> CandidateStreamOpener:
        """Build the per-attempt candidate opener for one Messages request.

        The values are captured as explicit parameters rather than closure
        variables so each retry attempt opens candidates against its own copy of
        the request.
        """
        consecutive_image_503s = 0
        image_fallback_applied = False
        image_fallback_enabled = (
            _inline_image_payload_bytes(routed.request)
            > _LARGE_INLINE_IMAGE_WARNING_BYTES
        )

        async def open_candidate(
            index: int,
            candidate: ProviderModelCandidate,
            continuation: ContinuationSeed | None,
        ) -> AsyncIterator[StreamOutput]:
            target = candidate.target
            provider = await self._provider_resolver(
                target.provider_id, target.api_key_number
            )
            request = (
                primary_request
                if index == 0
                else prepare_fallback_request(
                    routed.request,
                    model=target.provider_model,
                    preference=candidate.reasoning_preference,
                )
            )
            reasoning = resolve_fallback_reasoning(
                routed.reasoning,
                candidate.reasoning_preference,
                client=client_reasoning,
            )
            fallback_available = index < len(routed.resolved.fallbacks)
            call = self._call(
                request_id=request_id,
                response_model=routed.resolved.original_model,
                reasoning=reasoning,
                input_tokens=input_tokens,
                target=target,
                continuation=continuation,
                fallback_available=fallback_available,
            )

            async def stream_candidate() -> AsyncIterator[StreamOutput]:
                nonlocal consecutive_image_503s, image_fallback_applied
                emitted_output = False

                async def forward(
                    provider_stream: AsyncIterator[StreamOutput],
                ) -> AsyncGenerator[StreamOutput]:
                    nonlocal emitted_output
                    try:
                        async for chunk in provider_stream:
                            if any(chunk.frames) or len(chunk.completed_calls) > 0:
                                emitted_output = True
                            yield chunk
                    finally:
                        await close_stream_input(
                            provider_stream,
                            owner="model_fallback",
                            source="application",
                            preserved_error=sys.exception(),
                        )

                async def stream_attempt(
                    attempt_request: MessagesRequest,
                    attempt_call: ProviderCall,
                ) -> AsyncGenerator[StreamOutput]:
                    provider_stream = provider.stream_messages(
                        attempt_request, attempt_call
                    )
                    async with aclosing(forward(provider_stream)) as forwarded:
                        async for chunk in forwarded:
                            yield chunk

                try:
                    async with aclosing(stream_attempt(request, call)) as attempt:
                        async for chunk in attempt:
                            yield chunk
                except ExecutionFailure as failure:
                    if (
                        not image_fallback_enabled
                        or image_fallback_applied
                        or continuation is not None
                        or emitted_output
                        or failure.status_code != 503
                    ):
                        consecutive_image_503s = 0
                        raise

                    consecutive_image_503s += 1
                    failure_to_raise = failure
                    if (
                        consecutive_image_503s < _IMAGE_TEXT_FALLBACK_503_THRESHOLD
                        and not fallback_available
                    ):
                        try:
                            async with aclosing(
                                stream_attempt(request, call)
                            ) as repeated_attempt:
                                async for chunk in repeated_attempt:
                                    yield chunk
                        except ExecutionFailure as repeated_failure:
                            if repeated_failure.status_code != 503 or emitted_output:
                                consecutive_image_503s = 0
                                raise
                            consecutive_image_503s += 1
                            failure_to_raise = repeated_failure
                        else:
                            consecutive_image_503s = 0
                            return

                    if consecutive_image_503s < _IMAGE_TEXT_FALLBACK_503_THRESHOLD:
                        raise failure_to_raise from None

                    compacted_request, replaced_count = _request_without_inline_images(
                        request
                    )
                    if replaced_count == 0:
                        consecutive_image_503s = 0
                        raise

                    image_fallback_applied = True
                    routed.request.messages = compacted_request.messages
                    logger.warning(
                        "Repeated upstream HTTP 503 failures with inline images; "
                        "retrying without image payload (request_id={}, "
                        "provider_id={}, provider_model={}, replaced_images={})",
                        request_id,
                        target.provider_id,
                        target.provider_model,
                        replaced_count,
                    )
                    retry_call = self._call(
                        request_id=request_id,
                        response_model=routed.resolved.original_model,
                        reasoning=reasoning,
                        input_tokens=self._token_counter(
                            compacted_request.messages,
                            compacted_request.system,
                            compacted_request.tools,
                        ),
                        target=target,
                        continuation=continuation,
                        fallback_available=fallback_available,
                    )
                    async with aclosing(
                        stream_attempt(compacted_request, retry_call)
                    ) as retry_attempt:
                        async for chunk in retry_attempt:
                            yield chunk
                else:
                    consecutive_image_503s = 0

            return stream_candidate()

        return open_candidate

    async def _plan_discovery_input(
        self,
        session_id: str,
        code_store: CodeStore | None,
        request: MessagesRequest,
    ) -> PlanDiscoveryInput:
        """Gather plan evidence from the code session store, falling back to the request."""
        title = request.model
        run_text = ""
        items: tuple[CodeItem, ...] = ()

        if code_store is not None:
            try:
                run = await code_store.latest_run(session_id)
                if run is not None:
                    run_text = getattr(run, "text", "") or ""
                items = await code_store.items(session_id, None, 12) or ()
            except Exception as error:  # keep planning resilient to store failures
                logger.warning(
                    "Plan supervisor: session query failed ({}); using request context",
                    type(error).__name__,
                )

        return PlanDiscoveryInput(
            session_id=session_id,
            title=title,
            run_text=run_text,
            items=items,
        )

    def stream_responses(
        self,
        routed: RoutedResponsesRequest,
        *,
        raw_log_payload: Callable[[], object],
        request_id: str,
    ) -> AsyncIterator[StreamOutput]:
        """Execute one native OpenAI Responses request."""

        primary_request = routed.request.model_copy(deep=True)
        client_reasoning = client_responses_reasoning_policy(routed.request)
        input_tokens = self._responses_token_counter(routed.request)

        async def open_candidate(
            index: int,
            candidate: ProviderModelCandidate,
            continuation: ContinuationSeed | None,
        ) -> AsyncIterator[StreamOutput]:
            target = candidate.target
            provider = await self._provider_resolver(
                target.provider_id, target.api_key_number
            )
            request = (
                primary_request
                if index == 0
                else prepare_fallback_request(
                    routed.request,
                    model=target.provider_model,
                    preference=candidate.reasoning_preference,
                )
            )
            return provider.stream_responses(
                request,
                self._call(
                    request_id=request_id,
                    response_model=routed.resolved.original_model,
                    reasoning=resolve_fallback_reasoning(
                        routed.reasoning,
                        candidate.reasoning_preference,
                        client=client_reasoning,
                    ),
                    input_tokens=input_tokens,
                    target=target,
                    continuation=continuation,
                    fallback_available=index < len(routed.resolved.fallbacks),
                ),
            )

        raw_input = routed.request.input
        input_item_count = (
            len(raw_input)
            if isinstance(raw_input, list)
            else int(raw_input is not None)
        )
        return self._response_stream(
            resolved=routed.resolved,
            reasoning=routed.reasoning,
            wire_api="responses",
            raw_log_label="FULL_RESPONSES_PAYLOAD",
            raw_log_payload=raw_log_payload,
            request_snapshot=lambda: {
                "model": routed.request.model,
                "input_item_count": input_item_count,
                "tool_count": len(routed.request.listed_tools),
            },
            ingress_count_name="input_item_count",
            ingress_count=input_item_count,
            request_id=request_id,
            open_candidate=open_candidate,
        )

    def stream_gemini(
        self,
        routed: RoutedGeminiRequest,
        *,
        raw_log_payload: Callable[[], object],
        request_id: str,
    ) -> AsyncIterator[StreamOutput]:
        client_reasoning = routed.request.reasoning_policy()
        input_tokens = estimate_gemini_input_tokens(routed.request)

        async def open_candidate(
            index: int,
            candidate: ProviderModelCandidate,
            continuation: ContinuationSeed | None,
        ) -> AsyncIterator[StreamOutput]:
            target = candidate.target
            provider = await self._provider_resolver(
                target.provider_id, target.api_key_number
            )
            request = prepare_fallback_request(
                routed.request,
                model=target.provider_model,
                preference=(
                    routed.resolved.reasoning_preference
                    if candidate.reasoning_preference is ReasoningPreference.INHERIT
                    else candidate.reasoning_preference
                ),
            )
            return provider.stream_gemini(
                request,
                self._call(
                    request_id=request_id,
                    response_model=routed.resolved.original_model,
                    reasoning=resolve_fallback_reasoning(
                        routed.reasoning,
                        candidate.reasoning_preference,
                        client=client_reasoning,
                    ),
                    input_tokens=input_tokens,
                    target=target,
                    continuation=continuation,
                    fallback_available=index < len(routed.resolved.fallbacks),
                ),
            )

        return self._response_stream(
            resolved=routed.resolved,
            reasoning=routed.reasoning,
            wire_api="gemini",
            raw_log_label="FULL_GEMINI_PAYLOAD",
            raw_log_payload=raw_log_payload,
            request_snapshot=lambda: {
                "model": routed.request.model,
                "content_count": len(routed.request.contents),
            },
            ingress_count_name="content_count",
            ingress_count=len(routed.request.contents),
            request_id=request_id,
            open_candidate=open_candidate,
        )

    def stream_chat(
        self,
        routed: RoutedChatRequest,
        *,
        raw_log_payload: Callable[[], object],
        request_id: str,
    ) -> AsyncIterator[StreamOutput]:
        client_reasoning = client_chat_reasoning_policy(routed.request)
        input_tokens = sum(
            estimate_text_tokens(json.dumps(message)[:1_000_000])
            for message in routed.request.messages
        )

        async def open_candidate(
            index: int,
            candidate: ProviderModelCandidate,
            continuation: ContinuationSeed | None,
        ) -> AsyncIterator[StreamOutput]:
            target = candidate.target
            provider = await self._provider_resolver(
                target.provider_id, target.api_key_number
            )
            request = prepare_fallback_request(
                routed.request,
                model=target.provider_model,
                preference=candidate.reasoning_preference,
            )
            return provider.stream_chat(
                request,
                self._call(
                    request_id=request_id,
                    response_model=routed.resolved.original_model,
                    reasoning=resolve_fallback_reasoning(
                        routed.reasoning,
                        candidate.reasoning_preference,
                        client=client_reasoning,
                    ),
                    input_tokens=input_tokens,
                    target=target,
                    continuation=continuation,
                    fallback_available=index < len(routed.resolved.fallbacks),
                ),
            )

        return self._response_stream(
            resolved=routed.resolved,
            reasoning=routed.reasoning,
            wire_api="chat",
            raw_log_label="FULL_CHAT_PAYLOAD",
            raw_log_payload=raw_log_payload,
            request_snapshot=lambda: {
                "model": routed.request.model,
                "message_count": len(routed.request.messages),
            },
            ingress_count_name="message_count",
            ingress_count=len(routed.request.messages),
            request_id=request_id,
            open_candidate=open_candidate,
        )

    def _call(
        self,
        *,
        request_id: str,
        response_model: str,
        reasoning: ReasoningPolicy,
        input_tokens: int,
        target: ProviderModelTarget,
        continuation: ContinuationSeed | None,
        fallback_available: bool,
    ) -> ProviderCall:
        return ProviderCall(
            request_id=request_id,
            response_model=response_model,
            reasoning=reasoning,
            input_tokens=input_tokens,
            request_headers=self._request_headers,
            model_info=self._model_info_lookup(
                target.provider_id, target.provider_model
            ),
            continuation=continuation,
            fallback_available=fallback_available,
        )

    def _response_stream(
        self,
        *,
        resolved: ResolvedModelRoute,
        reasoning: ReasoningPolicy,
        wire_api: WireApi,
        raw_log_label: str,
        raw_log_payload: Callable[[], object],
        request_snapshot: Callable[[], dict[str, object]],
        ingress_count_name: str,
        ingress_count: int,
        request_id: str,
        open_candidate: CandidateStreamOpener,
    ) -> AsyncIterator[StreamOutput]:
        """Compose request observations and the candidate response stream."""

        primary = resolved.primary
        candidates = (ProviderModelCandidate(primary), *resolved.fallbacks)
        gateway_model = resolved.original_model
        route_trace: dict[str, object] = {
            "request_id": request_id,
            "provider_id": primary.provider_id,
            "provider_model": primary.provider_model,
            "provider_model_ref": primary.provider_model_ref,
            "fallback_count": len(resolved.fallbacks),
            "gateway_model": gateway_model,
            "reasoning_control": reasoning.control.value,
            "reasoning_effort": (
                reasoning.effort.value if reasoning.effort is not None else None
            ),
            "reasoning_budget_tokens": reasoning.budget_tokens,
        }
        if wire_api != "messages":
            route_trace["wire_api"] = wire_api
        if self._generation_id is not None:
            route_trace["generation_id"] = self._generation_id
        trace_event(
            stage="routing",
            event="free_claude_code.api.route.resolved",
            source="api",
            **route_trace,
        )

        trace_event(
            lambda: {"snapshot": {**request_snapshot(), "model": gateway_model}},
            stage="ingress",
            event=(
                "free_claude_code.api.responses.request.received"
                if wire_api == "responses"
                else "free_claude_code.api.request.received"
            ),
            source="api",
            request_id=request_id,
            **{ingress_count_name: ingress_count},
        )

        if self._log_raw_payloads:
            logger.opt(lazy=True).debug(
                f"{raw_log_label} [{{}}]: {{}}", lambda: request_id, raw_log_payload
            )

        stream_trace: dict[str, object] = {
            "request_id": request_id,
            "initial_provider_id": primary.provider_id,
            "gateway_model": gateway_model,
        }
        if self._generation_id is not None:
            stream_trace["generation_id"] = self._generation_id

        return traced_async_stream(
            stream_model_candidates(
                candidates,
                open_candidate,
                get_delivery=current_stream_delivery,
                request_id=request_id,
                wire_api=wire_api,
                generation_id=self._generation_id,
            ),
            stage="egress",
            source="api",
            complete_event=(
                "free_claude_code.api.responses.stream_completed"
                if wire_api == "responses"
                else "free_claude_code.api.response.stream_completed"
            ),
            interrupted_event=(
                "free_claude_code.api.responses.stream_interrupted"
                if wire_api == "responses"
                else "free_claude_code.api.response.stream_interrupted"
            ),
            chunk_event=None,
            extra=stream_trace,
        )
