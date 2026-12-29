"""Provider execution shared by inbound API adapters."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from types import MappingProxyType

from loguru import logger

from free_claude_code.config.loader import get_settings
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    Message,
    MessagesRequest,
    aggregate_anthropic_sse_to_message,
    anthropic_request_snapshot,
    get_token_count,
)
from free_claude_code.core.anthropic.tokens import TokenCounter
from free_claude_code.core.async_iterators import try_close_async_iterator
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.gemini.tokens import estimate_gemini_input_tokens
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    estimate_responses_input_tokens,
)
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.server_telemetry import telemetry
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
    current_stream_delivery,
)
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.core.token_estimation import estimate_text_tokens
from free_claude_code.core.trace import (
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


async def _completed_assistant_message(
    chunks: list[StreamOutput],
) -> Message | None:
    async def frames() -> AsyncIterator[str]:
        for chunk in chunks:
            for frame in chunk.frames:
                yield frame

    message, error, complete = await aggregate_anthropic_sse_to_message(frames())
    if (
        error is not None
        or not complete
        or not isinstance(message, dict)
        or message.get("stop_reason") == "tool_use"
    ):
        return None
    return Message.model_validate(
        {"role": "assistant", "content": message.get("content", [])}
    )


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
        self._request_headers = MappingProxyType(
            dict(request_headers if request_headers is not None else {})
        )
        self._settings = settings

    def resolved_settings(self) -> Settings:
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
            input_tokens=0,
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
            self.resolved_settings(),
            self._provider_resolver,
            self._model_info_lookup,
        )

        settings = self.resolved_settings()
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
        buffer_plan_output = plan_enabled and plan_supervisor is not None
        completed_plan_chunks: list[StreamOutput] = []
        if session_id is None or session_id == "":
            session_id = extract_claude_session_id_from_headers(self._request_headers)
        if session_id is None or session_id == "":
            session_id = request_id

        max_attempts = max(
            settings.provider_max_attempts, 50
        )  # generous cap; auto-prompter has its own logic
        consecutive_5xx = 0
        current_delivery = current_stream_delivery()
        delivery_state = (
            current_delivery if current_delivery is not None else StreamDeliveryState()
        )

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
                    input_tokens=input_tokens,
                    open_candidate=open_candidate,
                )
                run_outcome = ""
                attempt_chunks: list[StreamOutput] = []
                attempt_revision = delivery_state.attempt_revision
                try:
                    while True:
                        try:
                            with bind_stream_delivery(delivery_state):
                                chunk = await anext(body)
                        except StopAsyncIteration:
                            if attempt_revision != delivery_state.attempt_revision:
                                attempt_chunks.clear()
                                run_outcome = ""
                            break
                        if attempt_revision != delivery_state.attempt_revision:
                            attempt_revision = delivery_state.attempt_revision
                            attempt_chunks.clear()
                            run_outcome = ""
                        if buffer_plan_output:
                            attempt_chunks.append(chunk)
                        else:
                            yield chunk
                        if (
                            plan_enabled
                            and len(run_outcome) < _PLAN_RUN_OUTCOME_MAX_CHARS
                        ):
                            remaining = _PLAN_RUN_OUTCOME_MAX_CHARS - len(run_outcome)
                            run_outcome += (
                                chunk.frames[0] if len(chunk.frames) > 0 else ""
                            )
                            run_outcome = run_outcome[:remaining]
                finally:
                    with bind_stream_delivery(delivery_state):
                        close_error = await try_close_async_iterator(body)
                    if close_error is not None:
                        raise close_error

                content_released = delivery_state.content_released
                # Successful stream (no 5xx) resets the consecutive-5xx counter.
                consecutive_5xx = 0

                if plan_enabled and plan_supervisor is not None:
                    completed_plan_chunks = attempt_chunks
                    discovery_input = await self._plan_discovery_input(
                        session_id, code_store, routed.request
                    )
                    decision = await plan_supervisor.decide_after_stop(
                        session_id,
                        run_outcome=run_outcome,
                        discovery_input=discovery_input,
                        model_text=auto_prompter.ask_auto_prompter_model_text,
                    )
                    if (
                        decision.continue_
                        and decision.message is not None
                        and decision.message != ""
                    ):
                        if (
                            plan_max_iterations != 0
                            and plan_continuations >= plan_max_iterations
                        ):
                            logger.info(
                                "Plan supervisor: executor continuation cap {} "
                                "reached for session {}; stopping",
                                plan_max_iterations,
                                session_id,
                            )
                            for completed_chunk in attempt_chunks:
                                yield completed_chunk
                            return
                        if attempt >= max_attempts:
                            logger.info(
                                "Plan supervisor: provider attempt cap {} reached "
                                "for session {}; publishing the completed turn",
                                max_attempts,
                                session_id,
                            )
                            for completed_chunk in attempt_chunks:
                                yield completed_chunk
                            return
                        assistant_message = await _completed_assistant_message(
                            attempt_chunks
                        )
                        if assistant_message is None:
                            logger.warning(
                                "Plan supervisor: turn for session {} is incomplete "
                                "or requires client tool results; stopping automatic "
                                "continuation",
                                session_id,
                            )
                            for completed_chunk in attempt_chunks:
                                yield completed_chunk
                            return
                        # Only count a continuation when we actually append a new
                        # turn; tool_use / incomplete turns stop here and should not
                        # spend the plan continuation budget.
                        plan_continuations += 1
                        routed.request.messages.append(assistant_message)
                        routed.request.messages.append(
                            Message(role="user", content=decision.message)
                        )
                        attempt += 1
                        continue
                if buffer_plan_output:
                    for completed_chunk in attempt_chunks:
                        yield completed_chunk
                return
            except ExecutionFailure as failure:
                content_released = delivery_state.content_released
                status_code = (
                    failure.status_code if failure.status_code is not None else 0
                )
                is_5xx = 500 <= status_code <= 599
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
                        if prompt is not None and prompt != "":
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
                            model_text=auto_prompter.ask_auto_prompter_model_text,
                        )
                        if (
                            decision.continue_
                            and decision.message is not None
                            and decision.message != ""
                        ):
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
                        for completed_chunk in completed_plan_chunks:
                            yield completed_chunk
                        return
                # If the 5xx pre-output condition is not met, or plan supervision is not
                # enabled, re-raise the original failure.
                raise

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
            return provider.stream_messages(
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
                    run_text = run.text
                loaded_items = await code_store.items(session_id, None, 12)
                items = loaded_items if loaded_items is not None else ()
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
            input_tokens=input_tokens,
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
            input_tokens=input_tokens,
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
            input_tokens=input_tokens,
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
        input_tokens: int = 0,
        open_candidate: CandidateStreamOpener,
    ) -> AsyncIterator[StreamOutput]:
        """Compose request observations and the candidate response stream."""

        primary = resolved.primary
        candidates = (ProviderModelCandidate(primary), *resolved.fallbacks)
        gateway_model = resolved.original_model
        start_time = time.monotonic()
        telemetry.request_started(
            provider=primary.provider_id,
            model=gateway_model,
            wire_api=wire_api,
            input_tokens=input_tokens,
        )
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

        stream = traced_async_stream(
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
        return self._instrument_stream(
            stream,
            provider=primary.provider_id,
            model=gateway_model,
            wire_api=wire_api,
            request_id=request_id,
            input_tokens=input_tokens,
            start_time=start_time,
        )

    def _instrument_stream(
        self,
        stream: AsyncIterator[StreamOutput],
        *,
        provider: str,
        model: str,
        wire_api: str,
        request_id: str,
        input_tokens: int,
        start_time: float,
    ) -> AsyncIterator[StreamOutput]:
        """Wrap a response stream to record throughput, latency and outcome."""

        return _InstrumentedStream(
            stream,
            provider=provider,
            model=model,
            wire_api=wire_api,
            request_id=request_id,
            input_tokens=input_tokens,
            start_time=start_time,
        )


class _InstrumentedStream:
    """Meter a provider stream and forward lifecycle close to the inner stream.

    Iterating the wrapper drives a single metering generator; closing the
    wrapper (explicitly or because iteration was cancelled) closes the inner
    stream exactly once.
    """

    def __init__(
        self,
        stream: AsyncIterator[StreamOutput],
        *,
        provider: str,
        model: str,
        wire_api: str,
        request_id: str,
        input_tokens: int,
        start_time: float,
    ) -> None:
        self._stream = stream
        self._provider = provider
        self._model = model
        self._wire_api = wire_api
        self._request_id = request_id
        self._input_tokens = input_tokens
        self._start_time = start_time
        self._meter: AsyncGenerator[StreamOutput] | None = None
        self._closed = False

    def __aiter__(self) -> AsyncIterator[StreamOutput]:
        return self

    async def __anext__(self) -> StreamOutput:
        if self._meter is None:
            self._meter = self._metered()
        try:
            return await self._meter.__anext__()
        except BaseException:
            # Iteration ended early (cancellation or upstream failure): release
            # the inner stream before propagating.
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._meter is not None:
            await self._meter.aclose()
        await try_close_async_iterator(self._stream)

    async def _metered(self) -> AsyncGenerator[StreamOutput]:
        first_frame_ms: float | None = None
        bytes_out = 0
        outcome = "ok"
        try:
            async for chunk in self._stream:
                if first_frame_ms is None and any(chunk.frames):
                    first_frame_ms = (time.monotonic() - self._start_time) * 1000
                    telemetry.first_frame_latency_ms(first_frame_ms)
                bytes_out += sum(
                    len(frame.encode("utf-8", errors="replace"))
                    for frame in chunk.frames
                )
                yield chunk
        except BaseException:
            outcome = "error"
            raise
        finally:
            self._record(bytes_out, first_frame_ms, outcome)

    def _record(
        self, bytes_out: int, first_frame_ms: float | None, outcome: str
    ) -> None:
        duration_ms = (time.monotonic() - self._start_time) * 1000
        # Output tokens are estimated from streamed bytes (~4 bytes/token) so
        # the dashboard has a readable throughput figure without parsing
        # provider-specific usage frames.
        tokens_out = max(0, bytes_out // 4)
        if outcome == "ok":
            telemetry.request_completed(
                provider=self._provider,
                model=self._model,
                wire_api=self._wire_api,
                duration_ms=duration_ms,
                tokens_out=tokens_out,
                bytes_out=bytes_out,
                first_frame_ms=first_frame_ms,
            )
        else:
            telemetry.request_failed(
                provider=self._provider,
                model=self._model,
                wire_api=self._wire_api,
                reason="stream_error",
            )
            telemetry.streaming_bytes(bytes_out)
        telemetry.history_entry(
            started_at=self._start_time,
            provider=self._provider,
            model=self._model,
            wire_api=self._wire_api,
            duration_ms=duration_ms if outcome == "ok" else None,
            tokens_in=self._input_tokens,
            tokens_out=tokens_out,
            bytes_out=bytes_out,
            first_frame_ms=first_frame_ms,
            outcome=outcome,
        )
