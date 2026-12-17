"""OpenAI-compatible embeddings API product flow."""

from collections.abc import Mapping

from fastapi.responses import JSONResponse

from free_claude_code.api.request_errors import (
    http_status_for_unexpected_api_exception,
    log_unexpected_api_exception,
    ordinary_application_error_response,
    openai_error_payload,
    openai_error_type_for_failure,
)
from free_claude_code.api.request_ids import new_request_id
from free_claude_code.api.response_streams import (
    terminal_execution_error_response,
    trace_terminal_execution_error,
)
from free_claude_code.api.stream_frames import frame_data
from free_claude_code.application.errors import ApplicationError, InvalidRequestError
from free_claude_code.application.execution import ProviderExecutor
from free_claude_code.application.ports import ModelInfoLookup, ProviderResolver
from free_claude_code.application.routing import ModelRouter
from free_claude_code.config.settings import Settings
from free_claude_code.core.diagnostics import safe_exception_message
from free_claude_code.core.embeddings import EmbeddingsRequest, EmbeddingsResponse
from free_claude_code.core.failures import ExecutionFailure, find_execution_failure
from free_claude_code.core.stream_output import StreamOutput


class EmbeddingsHandler:
    """Handle OpenAI-compatible embeddings requests."""

    def __init__(
        self,
        settings: Settings,
        provider_resolver: ProviderResolver,
        *,
        model_router: ModelRouter | None = None,
        provider_executor: ProviderExecutor | None = None,
        generation_id: int | None = None,
        request_headers: Mapping[str, str] | None = None,
        model_info_lookup: ModelInfoLookup | None = None,
    ) -> None:
        self._settings = settings
        self._model_router = model_router or ModelRouter(settings)
        self._provider_executor = provider_executor or ProviderExecutor(
            provider_resolver,
            generation_id=generation_id,
            log_raw_payloads=settings.log_raw_api_payloads,
            request_headers=request_headers,
            model_info_lookup=model_info_lookup,
        )

    async def create(
        self, request: EmbeddingsRequest, *, request_id: str | None = None
    ) -> JSONResponse:
        """Create an OpenAI-compatible embeddings response."""
        request_id = request_id or new_request_id()
        model = request.model or self._settings.model_embeddings
        if not model or not model.strip():
            return ordinary_application_error_response(
                InvalidRequestError(
                    "Embeddings request model must not be empty. "
                    "Specify a model or configure MODEL_EMBEDDINGS in the Admin UI."
                ),
                wire_api="embeddings",
                request_id=request_id,
            )
        if request.model is None:
            request = EmbeddingsRequest(
                model=model,
                input=request.input,
                user=request.user,
                encoding_format=request.encoding_format,
                dimensions=request.dimensions,
                extra_body=request.extra_body,
            )
        try:
            routed = self._model_router.resolve_embeddings_request(request)
            streamed = self._provider_executor.stream_embeddings(
                routed,
                raw_log_payload=lambda: request.body(),
                request_id=request_id,
            )
            collected: list[StreamOutput] = []
            async for output in streamed:
                collected.append(output)
            if not collected:
                return ordinary_application_error_response(
                    ApplicationError("No embeddings response received."),
                    wire_api="embeddings",
                    request_id=request_id,
                )
            payload = None
            for output in collected:
                for frame in output.frames:
                    data = frame_data(frame)
                    if data is not None:
                        payload = data
                        break
                if payload is not None:
                    break
            if payload is None:
                return ordinary_application_error_response(
                    ApplicationError("Embeddings response could not be parsed."),
                    wire_api="embeddings",
                    request_id=request_id,
                )
            response = EmbeddingsResponse.model_validate(payload)
            return JSONResponse(
                content=response.model_dump(mode="json", exclude_none=True),
                media_type="application/json",
            )
        except ApplicationError:
            raise
        except ExecutionFailure as exc:
            error_type = openai_error_type_for_failure(exc)
            trace_terminal_execution_error(
                wire_api="embeddings",
                request_id=request_id,
                status_code=exc.status_code,
                error_type=error_type,
                error=exc,
            )
            return terminal_execution_error_response(
                status_code=exc.status_code,
                content=openai_error_payload(
                    message=safe_exception_message(exc), error_type=error_type
                ),
            )
        except Exception as exc:
            failure = find_execution_failure(exc)
            if failure is not None:
                error_type = openai_error_type_for_failure(failure)
                trace_terminal_execution_error(
                    wire_api="embeddings",
                    request_id=request_id,
                    status_code=failure.status_code,
                    error_type=error_type,
                    error=failure,
                )
                return terminal_execution_error_response(
                    status_code=failure.status_code,
                    content=openai_error_payload(
                        message=safe_exception_message(failure), error_type=error_type
                    ),
                )
            log_unexpected_api_exception(
                self._settings,
                exc,
                context="CREATE_EMBEDDINGS_ERROR",
                request_id=request_id,
            )
            return JSONResponse(
                status_code=http_status_for_unexpected_api_exception(exc),
                content=openai_error_payload(
                    message=safe_exception_message(exc), error_type="api_error"
                ),
            )
