"""FastAPI route handlers."""

import json
import time
from collections.abc import Mapping
from typing import Annotated, Any, cast

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from loguru import logger
from pydantic import ValidationError

from free_claude_code.application.errors import ApplicationError, InvalidRequestError
from free_claude_code.application.ports import (
    ModelCatalogSnapshot,
    ProviderResolver,
    RequestRuntimeLease,
)
from free_claude_code.application.routing import ModelRouter, supports_native_messages
from free_claude_code.autorouter.auto import (
    TIER_LOCK,
    AutoDecision,
    auto_keys,
    is_auto_model,
    route_auto_async,
)
from free_claude_code.autorouter.capability import make_accepts, request_needs
from free_claude_code.autorouter.decision_log import record_auto_decision
from free_claude_code.autorouter.discovery import (
    parse_model_scores,
    tier_models_from_infos,
)
from free_claude_code.autorouter.llm import LlmClassifier, chat_completion_text
from free_claude_code.autorouter.privacy import PrivacyPolicy
from free_claude_code.autorouter.tiers import TierModels, parse_tier_models
from free_claude_code.config.model_refs import parse_provider_type
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    MessagesRequest,
    NativeTokenCountRequest,
    TokenCountRequest,
    get_token_count,
)
from free_claude_code.core.anthropic.native import (
    NativeMessagesError,
    validate_messages_json,
)
from free_claude_code.core.anthropic.passthrough import NativeMessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.trace import trace_event

from .dependencies import (
    get_services,
    get_settings,
    require_anthropic_proxy_auth,
    require_gemini_proxy_auth,
    require_proxy_auth,
    resolve_provider,
)
from .handlers import MessagesHandler, ResponsesHandler, TokenCountHandler
from .handlers.chat import ChatHandler
from .handlers.gemini import GeminiHandler
from .inline_system_turns import reject_inline_system_turns
from .model_catalog import (
    ModelCatalogView,
    ModelsListResponse,
    build_models_list_response,
    build_muse_models_list_response,
)
from .ports import ApiServices
from .request_errors import ordinary_application_error_response
from .request_ids import get_request_id
from .response_streams import bind_response_lifetime

router = APIRouter()


def _unique_json_fields(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    result: JsonObject = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


@router.post("/v1beta/models/{resource:path}")
@router.post("/v1/models/{resource:path}")
async def create_gemini_response(
    resource: str,
    request: Request,
    request_data: Annotated[dict[str, Any], Body()],
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_gemini_proxy_auth),
):
    try:
        json.loads(await request.body(), object_pairs_hook=_unique_json_fields)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    model, separator, action = resource.rpartition(":")
    if not separator or action not in {"generateContent", "streamGenerateContent"}:
        raise HTTPException(status_code=404, detail="Unknown Gemini generation method")
    if not model.strip() or any(
        not segment or segment in {".", ".."} or any(char.isspace() for char in segment)
        for segment in model.split("/")
    ):
        raise HTTPException(status_code=400, detail="Invalid model resource")
    streaming = action == "streamGenerateContent"
    alt = request.query_params.getlist("alt")
    if (
        len(alt) > 1
        or (streaming and alt != ["sse"])
        or (not streaming and alt not in ([], ["json"]))
    ):
        raise HTTPException(
            status_code=400,
            detail="Streaming requires alt=sse; JSON generation accepts alt=json",
        )
    if "model" in request_data:
        raise HTTPException(status_code=400, detail="Specify the model in the URL only")
    try:
        data = GeminiRequest.model_validate({**request_data, "model": model})
    except ValidationError as error:
        raise RequestValidationError(
            [{**item, "loc": ("body", *item["loc"])} for item in error.errors()],
            body=request_data,
        ) from error
    lease = await services.requests.acquire()
    try:
        await lease.wait_for_token_estimation()
        handler = GeminiHandler(
            lease.settings,
            _provider_resolver(lease),
            generation_id=lease.generation_id,
            request_headers={
                key: value
                for key, value in request.headers.items()
                if key.lower() not in {"authorization", "x-api-key", "x-goog-api-key"}
            },
            model_info_lookup=lease.model_info,
        )
        response = await handler.create(
            data, streaming=streaming, request_id=get_request_id(request)
        )
    except BaseException:
        await lease.release()
        raise
    return await bind_response_lifetime(response, lease.release)


def _provider_resolver(lease: RequestRuntimeLease) -> ProviderResolver:
    return lambda provider_type, api_key_number: resolve_provider(
        provider_type, api_key_number, lease=lease
    )


@router.post("/v1/chat/completions")
async def create_chat_completion(
    request: Request,
    request_data: ChatRequest,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    lease = await services.requests.acquire()
    try:
        await lease.wait_for_token_estimation()
        handler = ChatHandler(
            lease.settings,
            _provider_resolver(lease),
            generation_id=lease.generation_id,
            request_headers=request.headers,
            model_info_lookup=lease.model_info,
        )
        response = await handler.create(
            request_data, request_id=get_request_id(request)
        )
    except BaseException:
        await lease.release()
        raise
    return await bind_response_lifetime(response, lease.release)


@router.api_route("/v1/chat/completions", methods=["HEAD", "OPTIONS"])
async def probe_chat(_auth=Depends(require_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


def _auto_tier_models(settings: Settings, snapshot: ModelCatalogSnapshot) -> TierModels:
    if (
        settings.auto_light_models
        or settings.auto_standard_models
        or settings.auto_heavy_models
    ):
        return TierModels(
            light=parse_tier_models(settings.auto_light_models),
            standard=parse_tier_models(settings.auto_standard_models),
            heavy=parse_tier_models(settings.auto_heavy_models),
        )
    # ponytail: no explicit pools means rank the discovered models. Scores win
    # over price, price over context window. Skipped: a real capability score;
    # no provider reports one. Add a benchmark table when quality matters more
    # than cost, and let it feed AUTO_MODEL_SCORES.
    return tier_models_from_infos(
        snapshot.cached_prefixed_model_infos(),
        parse_model_scores(settings.auto_model_scores),
        by_price=settings.auto_routing_by_price,
    )


def _auto_privacy(settings: Settings) -> PrivacyPolicy:
    return PrivacyPolicy(
        no_train=frozenset(parse_tier_models(settings.auto_no_train_models)),
        sensitive_mode=settings.auto_sensitive_mode,
        block_on_secret=settings.auto_secret_action == "block",
    )


def _auto_classifier(lease: RequestRuntimeLease) -> LlmClassifier | None:
    """Second opinion via the existing provider layer, or None when disabled."""
    settings = lease.settings
    ref = settings.auto_llm_classifier_model
    if not settings.auto_llm_classifier_enabled or not ref:
        return None

    async def ask(system: str, prompt: str) -> str:
        handler = ChatHandler(
            settings,
            _provider_resolver(lease),
            generation_id=lease.generation_id,
            model_info_lookup=lease.model_info,
        )
        request = ChatRequest(
            model=ref,
            stream=False,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        response = await handler.create(request, request_id="auto-classifier")
        body = getattr(response, "body", b"")
        return chat_completion_text(body) if isinstance(body, bytes) else ""

    return LlmClassifier(
        ask=ask,
        model=ref,
        policy=_auto_privacy(settings),
        max_chars=settings.auto_llm_classifier_max_chars,
        timeout=settings.auto_llm_classifier_timeout_ms / 1000,
        cache_size=settings.auto_llm_classifier_cache_size,
    )


def _is_provider_failure(response: object) -> bool:
    status = getattr(response, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


def _is_context_overflow(response: object) -> bool:
    """Detect the Anthropic wire error for input larger than the model window."""
    body = getattr(response, "body", None)
    if getattr(response, "status_code", None) != 400 or not isinstance(body, bytes):
        return False
    try:
        payload: object = json.loads(body)
    except ValueError:
        return False
    if not isinstance(payload, dict):
        return False
    error: object = payload.get("error")
    message = error.get("message") if isinstance(error, dict) else None
    return isinstance(message, str) and message.lstrip().lower().startswith(
        "prompt is too long"
    )


async def _create_messages_response(
    services: ApiServices,
    request_data: MessagesRequest | JsonObject,
    *,
    request_id: str,
    request_headers: Mapping[str, str] | None = None,
) -> object:
    lease: RequestRuntimeLease | None = None
    auto_session: str | None = None
    auto_turn = ""
    auto_decision: AutoDecision | None = None
    auto_escalation: str | None = None
    auto_started = time.monotonic()
    try:
        lease = await services.requests.acquire()
        raw = (
            request_data.model_dump(mode="json", exclude_unset=True)
            if isinstance(request_data, MessagesRequest)
            else request_data
        )
        if lease.settings.auto_routing_enabled and is_auto_model(raw.get("model")):
            auto_session, auto_turn = auto_keys(raw)
            auto_decision = await route_auto_async(
                raw,
                _auto_tier_models(lease.settings, services.requests.catalog_snapshot()),
                error_streak_limit=lease.settings.auto_escalate_error_streak,
                accepts=make_accepts(request_needs(raw), lease.model_info),
                privacy=_auto_privacy(lease.settings),
                classifier=_auto_classifier(lease),
            )
            raw = {**raw, "model": auto_decision.model}
            request_data = raw
        router = ModelRouter(lease.settings)
        model = raw.get("model")
        resolved = (
            router.resolve(model) if isinstance(model, str) and model.strip() else None
        )
        native = resolved is not None and supports_native_messages(
            resolved.primary.provider_id
        )
        native_request = None
        if native:
            try:
                native_request = NativeMessagesRequest(raw)
            except NativeMessagesError as error:
                raise InvalidRequestError(str(error)) from error
        else:
            if not isinstance(request_data, MessagesRequest):
                reject_inline_system_turns(raw, request_headers)
                try:
                    request_data = MessagesRequest.model_validate(raw)
                except ValidationError as error:
                    raise RequestValidationError(
                        [
                            {**item, "loc": ("body", *item["loc"])}
                            for item in error.errors()
                        ],
                        body=raw,
                    ) from error
            await lease.wait_for_token_estimation()
        handler = MessagesHandler(
            lease.settings,
            web_tools=services.web_tools,
            provider_resolver=_provider_resolver(lease),
            token_counter=get_token_count,
            generation_id=lease.generation_id,
            request_headers=request_headers,
            model_info_lookup=lease.model_info,
        )
        if native_request is not None:
            assert resolved is not None
            response = await handler.create_native(
                router.route_native_messages(native_request, resolved),
                request_id=request_id,
            )
        else:
            assert isinstance(request_data, MessagesRequest)
            response = await handler.create(request_data, request_id=request_id)
        if auto_session is not None and _is_provider_failure(response):
            TIER_LOCK.escalate(auto_session, auto_turn, "provider_failure")
            auto_escalation = "provider_failure"
        elif auto_session is not None and _is_context_overflow(response):
            TIER_LOCK.escalate(auto_session, auto_turn, "context_window_exceeded")
            auto_escalation = "context_window_exceeded"
        if auto_decision is not None:
            record_auto_decision(
                auto_decision,
                raw,
                latency_ms=int((time.monotonic() - auto_started) * 1000),
                escalation=auto_escalation,
                classifier_ms=auto_decision.classifier_ms,
            )
    except ApplicationError as exc:
        if lease is not None:
            await lease.release()
        return ordinary_application_error_response(
            exc,
            wire_api="messages",
            request_id=request_id,
        )
    except BaseException:
        if lease is not None:
            await lease.release()
        raise
    assert lease is not None
    return await bind_response_lifetime(response, lease.release)


async def _create_responses_response(
    services: ApiServices,
    request_data: OpenAIResponsesRequest,
    *,
    request_id: str,
    request_headers: Mapping[str, str] | None = None,
) -> object:
    lease: RequestRuntimeLease | None = None
    try:
        lease = await services.requests.acquire()
        await lease.wait_for_token_estimation()
        handler = ResponsesHandler(
            lease.settings,
            provider_resolver=_provider_resolver(lease),
            generation_id=lease.generation_id,
            request_headers=request_headers,
            model_info_lookup=lease.model_info,
        )
        response = await handler.create(request_data, request_id=request_id)
    except ApplicationError as exc:
        if lease is not None:
            await lease.release()
        return ordinary_application_error_response(
            exc,
            wire_api="responses",
            request_id=request_id,
        )
    except BaseException:
        if lease is not None:
            await lease.release()
        raise
    assert lease is not None
    return await bind_response_lifetime(response, lease.release)


def _probe_response(allow: str) -> Response:
    return Response(status_code=204, headers={"Allow": allow})


@router.post("/v1/messages")
async def create_message(
    request: Request,
    request_data: Annotated[dict[str, Any], Body()],
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_anthropic_proxy_auth),
):
    """Create a message (JSON by default; stream=true returns Anthropic SSE)."""
    return await _create_messages_response(
        services,
        cast(JsonObject, request_data),
        request_id=get_request_id(request),
        request_headers=request.headers,
    )


@router.api_route("/v1/messages", methods=["HEAD", "OPTIONS"])
async def probe_messages(_auth=Depends(require_anthropic_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


@router.post("/v1/responses")
async def create_response(
    request: Request,
    request_data: OpenAIResponsesRequest,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Create an OpenAI Responses-compatible response through this proxy."""
    return await _create_responses_response(
        services,
        request_data,
        request_id=get_request_id(request),
        request_headers=request.headers,
    )


@router.api_route("/v1/responses", methods=["HEAD", "OPTIONS"])
async def probe_responses(_auth=Depends(require_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


@router.post("/v1/messages/count_tokens")
async def count_tokens(
    request: Request,
    request_data: Annotated[dict[str, Any], Body()],
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_anthropic_proxy_auth),
):
    """Count tokens for a request."""
    lease = await services.requests.acquire()
    try:
        model_router = ModelRouter(lease.settings)
        model = request_data.get("model")
        if isinstance(model, str) and not model.strip():
            raise InvalidRequestError("Messages model must not be empty.")
        resolved = (
            model_router.resolve(model)
            if isinstance(model, str) and model.strip()
            else None
        )
        try:
            if resolved is not None and supports_native_messages(
                resolved.primary.provider_id
            ):
                validate_messages_json(request_data)
                counted = NativeTokenCountRequest.model_validate(request_data)
            else:
                reject_inline_system_turns(request_data, request.headers)
                counted = TokenCountRequest.model_validate(request_data)
        except NativeMessagesError as error:
            raise InvalidRequestError(str(error)) from error
        except ValidationError as error:
            raise RequestValidationError(
                [{**item, "loc": ("body", *item["loc"])} for item in error.errors()],
                body=request_data,
            ) from error
        await lease.wait_for_token_estimation()
        handler = TokenCountHandler(
            lease.settings, model_router=model_router, token_counter=get_token_count
        )
        return handler.count(
            counted, request_id=get_request_id(request), resolved=resolved
        )
    finally:
        await lease.release()


@router.api_route("/v1/messages/count_tokens", methods=["HEAD", "OPTIONS"])
async def probe_count_tokens(_auth=Depends(require_anthropic_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


@router.get("/")
async def root(
    settings: Settings = Depends(get_settings),
    _auth=Depends(require_proxy_auth),
):
    return {
        "status": "ok",
        "provider": parse_provider_type(settings.model),
        "model": settings.model,
    }


@router.api_route("/", methods=["HEAD", "OPTIONS"])
async def probe_root():
    return _probe_response("GET, HEAD, OPTIONS")


@router.get("/health")
async def health():
    return {"status": "healthy"}


@router.api_route("/health", methods=["HEAD", "OPTIONS"])
async def probe_health():
    return _probe_response("GET, HEAD, OPTIONS")


@router.get(
    "/v1/models",
    response_model=ModelsListResponse,
    response_model_exclude_none=True,
)
async def list_models(
    view: ModelCatalogView | None = None,
    x_fcc_model_view: ModelCatalogView | None = Header(default=None),
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """List the model ids this proxy advertises to compatible clients."""
    trace_event(stage="ingress", event="free_claude_code.api.models.list", source="api")
    snapshot = services.requests.catalog_snapshot()
    return build_models_list_response(
        snapshot.settings,
        snapshot,
        view=view or x_fcc_model_view or ModelCatalogView.CLAUDE,
    )


@router.get(
    "/muse-code/models",
    response_model=ModelsListResponse,
    response_model_exclude_none=True,
)
async def list_muse_models(
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """List the direct Responses models expected by Muse Code."""
    trace_event(stage="ingress", event="free_claude_code.api.models.list", source="api")
    snapshot = services.requests.catalog_snapshot()
    return build_muse_models_list_response(snapshot.settings, snapshot)


@router.post("/stop")
async def stop_cli(
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Stop all CLI sessions and pending tasks."""
    result = await services.tasks.stop_all()
    if result is None:
        raise HTTPException(status_code=503, detail="Messaging system not initialized")
    if result.source is not None:
        logger.info("STOP_CLI: source={} cancelled_count=N/A", result.source)
        return {"status": "stopped", "source": result.source}

    count = result.cancelled_count or 0
    trace_event(
        stage="ingress",
        event="free_claude_code.api.cli.stop_via_messaging_workflow",
        source="api",
        cancelled_nodes=count,
    )
    logger.info("STOP_CLI: source=messaging_workflow cancelled_count={}", count)
    return {"status": "stopped", "cancelled_count": count}
