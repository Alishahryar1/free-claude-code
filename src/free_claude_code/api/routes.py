"""FastAPI route handlers."""

import json
from collections.abc import Mapping
from typing import Annotated, cast

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from loguru import logger
from pydantic import ValidationError

from free_claude_code.application.errors import ApplicationError, InvalidRequestError
from free_claude_code.application.ports import ProviderResolver, RequestRuntimeLease
from free_claude_code.application.routing import ModelRouter, supports_native_messages
from free_claude_code.config.editor_profiles import decode_editor_model_profiles
from free_claude_code.config.model_refs import parse_provider_type
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import (
    MessagesRequest,
    NativeTokenCountRequest,
    TokenCountRequest,
    get_token_count,
)
from free_claude_code.core.anthropic.models import TokenCountResponse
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


def editor_profile(
    settings: Settings, headers: Mapping[str, str] | None
) -> tuple[Settings, str | None]:
    profile_id = headers.get("x-fcc-editor-profile") if headers is not None else None
    if profile_id is None or profile_id == "":
        return settings, None
    profile = decode_editor_model_profiles(settings.editor_model_profiles).get(
        profile_id
    )
    if profile is None:
        raise InvalidRequestError("Unknown FCC editor model profile.")
    return (
        settings.model_copy(update={"reasoning_policy": profile.reasoning_effort}),
        profile.model,
    )


def _without_editor_profile(
    headers: Mapping[str, str] | None,
) -> Mapping[str, str] | None:
    if headers is None:
        return None
    return {
        key: value
        for key, value in headers.items()
        if key.lower() != "x-fcc-editor-profile"
    }


@router.post("/v1beta/models/{resource:path}")
@router.post("/v1/models/{resource:path}")
async def create_gemini_response(
    resource: str,
    request: Request,
    request_data: Annotated[dict[str, object], Body()],
    services: ApiServices = Depends(get_services),
    _auth: None = Depends(require_gemini_proxy_auth),
) -> Response:
    try:
        json.loads(await request.body(), object_pairs_hook=_unique_json_fields)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    model, separator, action = resource.rpartition(":")
    if separator == "" or action not in {"generateContent", "streamGenerateContent"}:
        raise HTTPException(status_code=404, detail="Unknown Gemini generation method")
    if model.strip() == "" or any(
        segment == ""
        or segment in {".", ".."}
        or any(char.isspace() for char in segment)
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
        settings, profile_model = editor_profile(lease.settings, request.headers)
        if profile_model is not None:
            data = data.model_copy(update={"model": profile_model})
        await lease.wait_for_token_estimation()
        handler = GeminiHandler(
            settings,
            _provider_resolver(lease),
            generation_id=lease.generation_id,
            request_headers={
                key: value
                for key, value in request.headers.items()
                if key.lower()
                not in {
                    "authorization",
                    "x-api-key",
                    "x-goog-api-key",
                    "x-fcc-editor-profile",
                }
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
    _auth: None = Depends(require_proxy_auth),
) -> Response:
    lease = await services.requests.acquire()
    try:
        settings, profile_model = editor_profile(lease.settings, request.headers)
        if profile_model is not None:
            request_data = request_data.model_copy(update={"model": profile_model})
        await lease.wait_for_token_estimation()
        handler = ChatHandler(
            settings,
            _provider_resolver(lease),
            generation_id=lease.generation_id,
            request_headers=_without_editor_profile(request.headers),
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
async def probe_chat(_auth: None = Depends(require_proxy_auth)) -> Response:
    return _probe_response("POST, HEAD, OPTIONS")


async def _create_messages_response(
    services: ApiServices,
    request_data: MessagesRequest | JsonObject,
    *,
    request_id: str,
    request_headers: Mapping[str, str] | None = None,
) -> Response:
    lease: RequestRuntimeLease | None = None
    try:
        lease = await services.requests.acquire()
        settings, profile_model = editor_profile(lease.settings, request_headers)
        model_router = ModelRouter(settings)
        raw: JsonObject = (
            request_data.model_dump(mode="json", exclude_unset=True)
            if isinstance(request_data, MessagesRequest)
            else request_data
        )
        if profile_model is not None:
            raw["model"] = profile_model
        model = raw.get("model")
        resolved = (
            model_router.resolve(model)
            if isinstance(model, str) and model.strip() != ""
            else None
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
            settings,
            web_tools=services.web_tools,
            provider_resolver=_provider_resolver(lease),
            token_counter=get_token_count,
            generation_id=lease.generation_id,
            request_headers=_without_editor_profile(request_headers),
            model_info_lookup=lease.model_info,
        )
        if native_request is not None:
            assert resolved is not None
            response = await handler.create_native(
                model_router.route_native_messages(native_request, resolved),
                request_id=request_id,
            )
        else:
            assert isinstance(request_data, MessagesRequest)
            response = await handler.create(request_data, request_id=request_id)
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
) -> Response:
    lease: RequestRuntimeLease | None = None
    try:
        lease = await services.requests.acquire()
        settings, profile_model = editor_profile(lease.settings, request_headers)
        if profile_model is not None:
            request_data = request_data.model_copy(update={"model": profile_model})
        await lease.wait_for_token_estimation()
        handler = ResponsesHandler(
            settings,
            provider_resolver=_provider_resolver(lease),
            generation_id=lease.generation_id,
            request_headers=_without_editor_profile(request_headers),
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
    request_data: Annotated[dict[str, object], Body()],
    services: ApiServices = Depends(get_services),
    _auth: None = Depends(require_anthropic_proxy_auth),
) -> Response:
    """Create a message (JSON by default; stream=true returns Anthropic SSE)."""
    return await _create_messages_response(
        services,
        cast(JsonObject, request_data),
        request_id=get_request_id(request),
        request_headers=request.headers,
    )


@router.api_route("/v1/messages", methods=["HEAD", "OPTIONS"])
async def probe_messages(
    _auth: None = Depends(require_anthropic_proxy_auth),
) -> Response:
    return _probe_response("POST, HEAD, OPTIONS")


@router.post("/v1/responses")
async def create_response(
    request: Request,
    request_data: OpenAIResponsesRequest,
    services: ApiServices = Depends(get_services),
    _auth: None = Depends(require_proxy_auth),
) -> Response:
    """Create an OpenAI Responses-compatible response through this proxy."""
    return await _create_responses_response(
        services,
        request_data,
        request_id=get_request_id(request),
        request_headers=request.headers,
    )


@router.api_route("/v1/responses", methods=["HEAD", "OPTIONS"])
async def probe_responses(_auth: None = Depends(require_proxy_auth)) -> Response:
    return _probe_response("POST, HEAD, OPTIONS")


@router.post("/v1/messages/count_tokens", response_model=None)
async def count_tokens(
    request: Request,
    request_data: Annotated[dict[str, object], Body()],
    services: ApiServices = Depends(get_services),
    _auth: None = Depends(require_anthropic_proxy_auth),
) -> TokenCountResponse:
    """Count tokens for a request."""
    lease = await services.requests.acquire()
    try:
        settings, profile_model = editor_profile(lease.settings, request.headers)
        model_router = ModelRouter(settings)
        model = request_data.get("model")
        if profile_model is not None:
            model = profile_model
        if isinstance(model, str) and model.strip() == "":
            raise InvalidRequestError("Messages model must not be empty.")
        resolved = (
            model_router.resolve(model)
            if isinstance(model, str) and model.strip() != ""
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
            settings, model_router=model_router, token_counter=get_token_count
        )
        return handler.count(
            counted, request_id=get_request_id(request), resolved=resolved
        )
    finally:
        await lease.release()


@router.api_route("/v1/messages/count_tokens", methods=["HEAD", "OPTIONS"])
async def probe_count_tokens(
    _auth: None = Depends(require_anthropic_proxy_auth),
) -> Response:
    return _probe_response("POST, HEAD, OPTIONS")


@router.get("/", response_model=None)
async def root(
    settings: Settings = Depends(get_settings),
    _auth: None = Depends(require_proxy_auth),
) -> dict[str, str]:
    return {
        "status": "ok",
        "provider": parse_provider_type(settings.model),
        "model": settings.model,
    }


@router.api_route("/", methods=["HEAD", "OPTIONS"])
async def probe_root() -> Response:
    return _probe_response("GET, HEAD, OPTIONS")


@router.get("/health", response_model=None)
async def health() -> dict[str, str]:
    return {"status": "healthy"}


@router.api_route("/health", methods=["HEAD", "OPTIONS"])
async def probe_health() -> Response:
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
    _auth: None = Depends(require_proxy_auth),
) -> ModelsListResponse:
    """List the model ids this proxy advertises to compatible clients."""
    trace_event(stage="ingress", event="free_claude_code.api.models.list", source="api")
    snapshot = services.requests.catalog_snapshot()
    if view is None:
        view = x_fcc_model_view
    return build_models_list_response(
        snapshot.settings,
        snapshot,
        view=view if view is not None else ModelCatalogView.CLAUDE,
    )


@router.get(
    "/muse-code/models",
    response_model=ModelsListResponse,
    response_model_exclude_none=True,
)
async def list_muse_models(
    services: ApiServices = Depends(get_services),
    _auth: None = Depends(require_proxy_auth),
) -> ModelsListResponse:
    """List the direct Responses models expected by Muse Code."""
    trace_event(stage="ingress", event="free_claude_code.api.models.list", source="api")
    snapshot = services.requests.catalog_snapshot()
    return build_muse_models_list_response(snapshot.settings, snapshot)


@router.post("/stop", response_model=None)
async def stop_cli(
    services: ApiServices = Depends(get_services),
    _auth: None = Depends(require_proxy_auth),
) -> JsonObject:
    """Stop all CLI sessions and pending tasks."""
    result = await services.tasks.stop_all()
    if result is None:
        raise HTTPException(status_code=503, detail="Messaging system not initialized")
    if result.source is not None:
        logger.info("STOP_CLI: source={} cancelled_count=N/A", result.source)
        return {"status": "stopped", "source": result.source}

    count = result.cancelled_count if result.cancelled_count is not None else 0
    trace_event(
        stage="ingress",
        event="free_claude_code.api.cli.stop_via_messaging_workflow",
        source="api",
        cancelled_nodes=count,
    )
    logger.info("STOP_CLI: source=messaging_workflow cancelled_count={}", count)
    return {"status": "stopped", "cancelled_count": count}
