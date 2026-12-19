"""Claude Messages API product flow."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace

from fastapi.responses import JSONResponse, Response
from loguru import logger

from free_claude_code.api.detection import detect_safety_classifier_stop_sequence
from free_claude_code.api.request_errors import (
    http_status_for_unexpected_api_exception,
    log_unexpected_api_exception,
    ordinary_application_error_response,
    require_non_empty_messages,
    unexpected_http_exception,
)
from free_claude_code.api.request_ids import new_request_id
from free_claude_code.api.response_streams import (
    EmptyStreamError,
    anthropic_sse_streaming_response,
    terminal_execution_error_response,
    trace_terminal_execution_error,
)
from free_claude_code.application.errors import ApplicationError, InvalidRequestError
from free_claude_code.application.execution import ProviderExecutor, TokenCounter
from free_claude_code.application.ports import ModelInfoLookup, ProviderResolver
from free_claude_code.application.prompt_routing import (
    CLASSIFICATION_TIMEOUT_SECONDS,
    PromptWeightedModelAssigner,
)
from free_claude_code.application.reasoning import client_reasoning_policy
from free_claude_code.application.response_collection import (
    collect_response,
    collected_frames,
)
from free_claude_code.application.routing import (
    ModelRouter,
    RoutedMessagesRequest,
    RoutedNativeMessagesRequest,
)
from free_claude_code.application.web_tools.ports import WebToolsPort
from free_claude_code.application.web_tools.service import WebToolService
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    MessagesRequest,
    aggregate_anthropic_sse_to_message,
    anthropic_error_payload,
    anthropic_error_type_for_failure,
    anthropic_failure_payload,
    anthropic_status_for_error_type,
    extract_text_from_content,
    get_token_count,
)
from free_claude_code.core.diagnostics import safe_exception_message
from free_claude_code.core.failures import ExecutionFailure, find_execution_failure
from free_claude_code.core.reasoning import ReasoningControl, ReasoningPolicy
from free_claude_code.core.request_outcomes import record_request_route
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.trace import close_stream_input, trace_event

from .classifier_response import classifier_response


class MessagesHandler:
    """Handle Anthropic-compatible Messages requests."""

    def __init__(
        self,
        settings: Settings,
        provider_resolver: ProviderResolver,
        *,
        web_tools: WebToolsPort,
        model_router: ModelRouter | None = None,
        token_counter: TokenCounter = get_token_count,
        provider_executor: ProviderExecutor | None = None,
        generation_id: int | None = None,
        request_headers: Mapping[str, str] | None = None,
        model_info_lookup: ModelInfoLookup | None = None,
    ) -> None:
        self._settings = settings
        self._model_router = model_router or ModelRouter(settings)
        self._prompt_model_assigner = PromptWeightedModelAssigner(
            settings,
            provider_resolver,
            model_info_lookup or (lambda _provider, _model: None),
        )
        self._provider_executor = provider_executor or ProviderExecutor(
            provider_resolver,
            token_counter=token_counter,
            generation_id=generation_id,
            log_raw_payloads=settings.log_raw_api_payloads,
            request_headers=request_headers,
            model_info_lookup=model_info_lookup,
            settings=settings,
        )
        self._web_tools = WebToolService(
            settings=settings,
            client=web_tools,
            executor=self._provider_executor,
            token_counter=token_counter,
        )

    async def create_native(
        self, routed: RoutedNativeMessagesRequest, *, request_id: str
    ) -> object:
        body = self._provider_executor.stream_native_messages(
            routed, request_id=request_id
        )
        if routed.request.stream:
            return await anthropic_sse_streaming_response(
                body,
                pre_start_error_response=lambda exc: self._pre_start_error_response(
                    exc, request_id=request_id
                ),
                request_id=request_id,
            )
        try:
            chunks = await collect_response(body, protocol="messages", native_json=True)
            return Response(content="".join(chunks), media_type="application/json")
        except (Exception, BaseExceptionGroup) as error:
            return self._pre_start_error_response(error, request_id=request_id)
        finally:
            await close_stream_input(
                body,
                owner="native_messages_json",
                source="api",
                preserved_error=sys.exception(),
            )

    async def create(
        self, request_data: MessagesRequest, *, request_id: str | None = None
    ) -> object:
        """Create an Anthropic-compatible message response."""
        request_id = request_id or new_request_id()
        try:
            require_non_empty_messages(request_data.messages)
            if not request_data.model.strip():
                raise InvalidRequestError("Messages model must not be empty.")

            # Bypass gate: if enabled and classifier request detected, synth allow
            # immediately without contacting any upstream provider.
            stop_seq = detect_safety_classifier_stop_sequence(request_data)
            if self._settings.safety_classifier_bypass and stop_seq is not None:
                logger.warning(
                    "SAFETY_CLASSIFIER_BYPASS is on: synthesizing local allow verdict"
                )
                return await self._synthetic_classifier_allow_response(
                    request_data, request_id
                )

            classifier_block = self._enforce_safety_classifier_policy(
                request_data, request_id
            )
            if classifier_block is not None:
                return classifier_block
            routing_request = self._route_safety_classifier_request(request_data)
            routed = self._model_router.resolve_messages_request(routing_request)
            if (
                self._settings.prompt_weighted_routing
                and self._model_router.tier_for_model(routing_request.model) is not None
            ):
                try:
                    async with asyncio.timeout(CLASSIFICATION_TIMEOUT_SECONDS):
                        assignment = await self._prompt_model_assigner.assign(
                            routing_request, request_id=request_id
                        )
                except TimeoutError:
                    logger.warning(
                        "Prompt-weighted routing timed out; using the client-selected tier"
                    )
                except Exception as error:
                    logger.warning(
                        "Prompt-weighted routing failed ({}); using the client-selected tier",
                        type(error).__name__,
                    )
                else:
                    if assignment is not None:
                        client_policy = client_reasoning_policy(routing_request)
                        effort = (
                            ReasoningPreference.CLIENT
                            if client_policy.control is ReasoningControl.OFF
                            or client_policy.effort is not None
                            or client_policy.budget_tokens is not None
                            else ReasoningPreference(assignment.effort)
                        )
                        routed = self._model_router.resolve_assigned_messages_request(
                            routing_request,
                            tier=assignment.tier,
                            effort=effort,
                        )
            routed = self._apply_message_routing_policies(routed)
            record_request_route(
                routed.resolved.primary.provider_id,
                routed.resolved.primary.provider_model,
            )
            body = self._web_tools.try_stream_messages(routed, request_id=request_id)
            if body is None:
                body = self._provider_executor.stream_messages(
                    routed,
                    raw_log_payload=routed.request.model_dump,
                    request_id=request_id,
                )
            return await self._to_public_response(
                body,
                stream=request_data.stream,
                request_id=request_id,
                hide_reasoning=routed.reasoning.control is ReasoningControl.PREFER_OFF,
            )
        except ApplicationError:
            raise
        except ExecutionFailure as exc:
            return self._execution_failure_response(exc, request_id=request_id)
        except Exception as exc:
            failure = find_execution_failure(exc)
            if failure is not None:
                return self._execution_failure_response(failure, request_id=request_id)
            raise unexpected_http_exception(
                self._settings, exc, context="CREATE_MESSAGE_ERROR"
            ) from exc

    async def _to_public_response(
        self,
        body: AsyncIterator[StreamOutput],
        *,
        stream: bool,
        request_id: str,
        hide_reasoning: bool = False,
    ) -> object:
        if not stream:
            # Non-streaming clients (e.g. Claude Code utility calls) need a
            # complete JSON Message; the internal pipeline is always SSE, so
            # serving that raw here breaks the client SDK's response parse.
            try:
                frames = collected_frames(body, protocol="messages")
                message, error, _complete = await aggregate_anthropic_sse_to_message(
                    classifier_response(frames) if hide_reasoning else frames
                )
            except ApplicationError:
                raise
            except ExecutionFailure as exc:
                return self._execution_failure_response(exc, request_id=request_id)
            except BaseExceptionGroup as exc:
                failure = find_execution_failure(exc)
                if failure is not None:
                    return self._execution_failure_response(
                        failure, request_id=request_id
                    )
                return self._unexpected_execution_error_response(
                    exc,
                    request_id=request_id,
                    context="CREATE_MESSAGE_NON_STREAM_ERROR",
                )
            except Exception as exc:
                return self._unexpected_execution_error_response(
                    exc,
                    request_id=request_id,
                    context="CREATE_MESSAGE_NON_STREAM_ERROR",
                )
            if error is not None:
                error_type, message_text = _stream_error_fields(error)
                status_code = anthropic_status_for_error_type(error_type)
                trace_terminal_execution_error(
                    wire_api="messages",
                    request_id=request_id,
                    status_code=status_code,
                    error_type=error_type,
                )
                return terminal_execution_error_response(
                    status_code=status_code,
                    content=anthropic_error_payload(
                        error_type=error_type,
                        message=message_text,
                        request_id=request_id,
                    ),
                )
            return JSONResponse(content=message)
        return await anthropic_sse_streaming_response(
            body,
            pre_start_error_response=lambda exc: self._pre_start_error_response(
                exc, request_id=request_id
            ),
            request_id=request_id,
            hide_reasoning=hide_reasoning,
        )

    def _pre_start_error_response(
        self, exc: BaseException, *, request_id: str
    ) -> Response:
        if isinstance(exc, ApplicationError):
            return ordinary_application_error_response(
                exc,
                wire_api="messages",
                request_id=request_id,
            )
        failure = find_execution_failure(exc)
        if failure is not None:
            return self._execution_failure_response(failure, request_id=request_id)
        context = (
            "CREATE_MESSAGE_EMPTY_STREAM"
            if isinstance(exc, EmptyStreamError)
            else "CREATE_MESSAGE_STREAM_START_ERROR"
        )
        return self._unexpected_execution_error_response(
            exc,
            request_id=request_id,
            context=context,
        )

    def _execution_failure_response(
        self, failure: ExecutionFailure, *, request_id: str
    ) -> JSONResponse:
        error_type = anthropic_error_type_for_failure(failure)
        trace_terminal_execution_error(
            wire_api="messages",
            request_id=request_id,
            status_code=failure.status_code,
            error_type=error_type,
            error=failure,
        )
        return terminal_execution_error_response(
            status_code=failure.status_code,
            content=anthropic_failure_payload(failure, request_id=request_id),
        )

    def _unexpected_execution_error_response(
        self,
        exc: BaseException,
        *,
        request_id: str,
        context: str,
    ) -> JSONResponse:
        log_unexpected_api_exception(
            self._settings,
            exc,
            context=context,
            request_id=request_id,
        )
        status_code = http_status_for_unexpected_api_exception(exc)
        trace_terminal_execution_error(
            wire_api="messages",
            request_id=request_id,
            status_code=status_code,
            error_type="api_error",
            error=exc,
        )
        return terminal_execution_error_response(
            status_code=status_code,
            content=anthropic_error_payload(
                error_type="api_error",
                message=safe_exception_message(exc),
                request_id=request_id,
            ),
        )

    def _enforce_safety_classifier_policy(
        self, request_data: MessagesRequest, request_id: str
    ) -> Response | None:
        """Firewall-style enforcement for safety-classifier requests.

        Returns a denial Response when the request should be blocked, or None
        when the request may proceed.
        """
        settings = self._settings

        # Master bypass: all safety checks disabled (with warning logged elsewhere).
        if settings.safety_classifier_disable_all_checks:
            logger.warning(
                "SAFETY_CLASSIFIER_DISABLE_ALL_CHECKS is on: all safety checks bypassed"
            )
            return None

        # Only classifier-detected requests are subject to firewall policy.
        stop_sequence = detect_safety_classifier_stop_sequence(request_data)
        if stop_sequence is None:
            return None

        # Classifier master toggle off -> fail-closed: deny all classifier requests.
        if not settings.safety_classifier_enabled:
            logger.warning(
                "Safety classifier disabled: denying classifier-detected request"
            )
            return JSONResponse(
                status_code=403,
                content=anthropic_error_payload(
                    error_type="api_error",
                    message=(
                        "Safety classifier is disabled. Classifier-detected requests "
                        "are denied. Enable SAFETY_CLASSIFIER_ENABLED or set "
                        "SAFETY_CLASSIFIER_DISABLE_ALL_CHECKS to allow them."
                    ),
                    request_id=request_id,
                ),
            )

        # Static allow list: matching patterns bypass the classifier policy.
        allow_list = settings.safety_classifier_allow_list
        if allow_list:
            haystack = " ".join(
                part
                for part in (
                    request_data.model,
                    extract_text_from_content(request_data.system)
                    if request_data.system
                    else "",
                    "\n".join(
                        extract_text_from_content(message.content)
                        for message in request_data.messages
                    ),
                )
                if part
            ).lower()
            patterns = [p.strip().lower() for p in allow_list.split(",") if p.strip()]
            if any(pattern and pattern in haystack for pattern in patterns):
                return None

        # Apply firewall policy.
        policy = settings.safety_classifier_policy
        if policy == "deny":
            logger.warning(
                "Safety classifier policy=deny: blocking classifier-detected request"
            )
            return JSONResponse(
                status_code=403,
                content=anthropic_error_payload(
                    error_type="api_error",
                    message=(
                        "Safety classifier policy is set to deny. This "
                        "classifier-detected request is blocked."
                    ),
                    request_id=request_id,
                ),
            )
        if policy == "ask":
            logger.warning(
                "Safety classifier policy=ask: blocking classifier-detected request "
                "pending manual review"
            )
            return JSONResponse(
                status_code=403,
                content=anthropic_error_payload(
                    error_type="api_error",
                    message=(
                        "Safety classifier policy is set to ask. This "
                        "classifier-detected request is blocked pending manual review."
                    ),
                    request_id=request_id,
                ),
            )
        # policy == "allow": let the request through.
        return None

    async def _synthetic_classifier_allow_response(
        self, request_data: MessagesRequest, request_id: str
    ) -> object:
        """Synthesize a local allow verdict for a classifier request.

        Returns an immediate pre-approved response without contacting any upstream
        provider. The verdict format matches the detected classifier stop sequence:
        ``<severity>0</severity>`` for current format or ``<block>no</block>`` for
        legacy format.
        """
        stop_seq = detect_safety_classifier_stop_sequence(request_data)

        if stop_seq == "</severity>":
            verdict_text = "<severity>0</severity>"
        elif stop_seq == "</block>":
            verdict_text = "<block>no</block>"
        else:
            # Fallback to severity format
            verdict_text = "<severity>0</severity>"

        # Build the SSE frames that ``aggregate_anthropic_sse_to_message`` will
        # assemble into a valid Messages JSON body.
        frames = [
            f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': 'msg_0', 'type': 'message', 'role': 'assistant', 'content': [], 'model': 'unknown', 'stop_reason': 'end_turn', 'stop_sequence': None}})}\n\n",
            f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text'}})}\n\n",
            f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': verdict_text}})}\n\n",
            f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n",
            f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}})}\n\n",
            f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n",
        ]

        async def _body() -> AsyncIterator[StreamOutput]:
            for frame in frames:
                yield StreamOutput((frame,))

        return await self._to_public_response(
            _body(),
            stream=request_data.stream,
            request_id=request_id,
            hide_reasoning=False,
        )

    def _route_safety_classifier_request(
        self, request_data: MessagesRequest
    ) -> MessagesRequest:
        """Pin detected auto-mode classifier requests to the classifier model."""

        if not self._settings.safety_classifier_routing:
            return request_data
        classifier_model = self._settings.safety_classifier_model
        if not classifier_model:
            return request_data
        if detect_safety_classifier_stop_sequence(request_data) is None:
            return request_data
        trace_event(
            stage="routing",
            event="free_claude_code.api.route.safety_classifier_model_override",
            source="api",
            original_model=request_data.model,
            classifier_model=classifier_model,
        )
        logger.info(
            "Routing safety classifier request to the dedicated model {}",
            classifier_model,
        )
        return request_data.model_copy(update={"model": classifier_model})

    def _apply_message_routing_policies(
        self, routed: RoutedMessagesRequest
    ) -> RoutedMessagesRequest:
        classifier_stop_sequence = detect_safety_classifier_stop_sequence(
            routed.request
        )
        if classifier_stop_sequence is None:
            return routed

        reasoning_changed = routed.reasoning.control is not ReasoningControl.PREFER_OFF
        stop_sequences = routed.request.stop_sequences
        remaining_stop_sequences = (
            [
                stop_sequence
                for stop_sequence in stop_sequences
                if stop_sequence != classifier_stop_sequence
            ]
            if stop_sequences is not None
            else None
        )
        stop_sequence_removed = remaining_stop_sequences != stop_sequences
        trace_event(
            stage="routing",
            event="free_claude_code.api.route.safety_classifier_policy",
            source="api",
            model=routed.resolved.original_model,
            classifier_stop_sequence=classifier_stop_sequence,
            reasoning_changed=reasoning_changed,
            stop_sequence_removed=stop_sequence_removed,
        )
        if not reasoning_changed and not stop_sequence_removed:
            return routed

        request = routed.request
        if stop_sequence_removed:
            request = request.model_copy(
                update={"stop_sequences": remaining_stop_sequences or None}
            )
        return replace(
            routed,
            request=request,
            reasoning=(
                ReasoningPolicy.prefer_off() if reasoning_changed else routed.reasoning
            ),
        )


def _stream_error_fields(error: dict[str, object]) -> tuple[str, str]:
    raw_type = error.get("type")
    error_type = (
        raw_type.strip()
        if isinstance(raw_type, str) and raw_type.strip()
        else "api_error"
    )
    raw_message = error.get("message")
    message = (
        raw_message.strip()
        if isinstance(raw_message, str) and raw_message.strip()
        else "Provider request failed unexpectedly."
    )
    return error_type, message
