"""ChatGPT Codex provider backed by shared SDK Responses execution."""

import sys
import uuid
from collections.abc import AsyncIterator
from importlib.metadata import PackageNotFoundError, version
from typing import override

import httpx2
from openai import AsyncOpenAI
from packaging.version import Version

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.json_types import is_wire_list, is_wire_mapping
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderCorrectionAction,
    ProviderOperationKind,
)
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.endpoint import RequestEndpoint
from free_claude_code.providers.failure_classification import classify
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.http import ProviderAttemptScope
from free_claude_code.providers.model_listing import (
    optional_input_modalities,
    optional_positive_int,
    reasoning_capability_from_options,
)
from free_claude_code.providers.openai_client import OpenAIRequestClient
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport
from free_claude_code.providers.stream_failure_resolution import (
    Repair,
    Stage,
    repairs,
)

from .endpoint import CodexCredentials, CodexEndpointContext
from .login import OPENAI_CODEX_ORIGINATOR

try:
    FCC_VERSION = version("free-claude-code")
except PackageNotFoundError:
    FCC_VERSION = "dev"


class OpenAICodexProvider(BaseProvider):
    """Own SDK resources and supply the Codex backend's request requirements."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        auth: CodexCredentials,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(config, history_cache=history_cache)
        self._auth = auth
        self._admission = admission
        self._client_headers = {
            "User-Agent": f"{OPENAI_CODEX_ORIGINATOR}/{FCC_VERSION}",
            "originator": OPENAI_CODEX_ORIGINATOR,
            "version": FCC_VERSION,
        }
        self._pool = (
            transport
            if transport is not None
            else httpx2.AsyncHTTPTransport(proxy=config.proxy)
        )
        timeout = httpx2.Timeout(
            config.http_read_timeout,
            connect=config.http_connect_timeout,
            write=config.http_write_timeout,
        )
        self._client = AsyncOpenAI(
            api_key=_endpoint_required,
            base_url=config.base_url,
            max_retries=0,
            timeout=timeout,
            http_client=httpx2.AsyncClient(transport=self._pool, timeout=timeout),
        )
        self._responses = OpenAIResponsesTransport(
            client=self._client,
            admission=admission,
            history_cache=self._history_cache,
            provider_name="OpenAI",
            read_timeout_s=config.http_read_timeout,
            log_raw_sse_events=config.log_raw_sse_events,
            endpoint_transport=self._pool,
            omitted_request_fields=frozenset({"max_output_tokens", "metadata"}),
        )

    def _endpoint(self, *, session_id: str | None = None) -> CodexEndpointContext:
        return CodexEndpointContext(
            self._auth,
            base_url=self._config.base_url,
            headers=self._client_headers,
            session_id=session_id,
        )

    async def cleanup(self) -> None:
        await self._client.close()

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Discover models visible to the currently connected ChatGPT account."""
        return _model_infos(await self._list_models_payload())

    async def _list_models_payload(self) -> object:
        """Admit each catalog GET while borrowing request-scoped SDK credentials."""
        execution = self._admission.start_execution(model=None)
        endpoint = RequestEndpoint(self._endpoint())
        request_client = OpenAIRequestClient(self._pool)
        refreshed = False
        try:
            while execution.can_attempt:
                scope: ProviderAttemptScope | None = None
                try:
                    client = request_client.for_endpoint(
                        self._client, await endpoint.resolve()
                    )
                    attempt = await execution.open_attempt(
                        ProviderOperationKind.MODEL_DISCOVERY
                    )
                    scope = ProviderAttemptScope(
                        attempt,
                        provider_name="OpenAI",
                        request_id=execution.request_id,
                    )
                    payload = await client.get(
                        "models",
                        cast_to=object,
                        options={
                            "params": {"client_version": _model_list_client_version()}
                        },
                    )
                    await attempt.accept()
                    execution.succeed()
                    return payload
                except Exception as error:
                    if scope is not None:
                        found = repairs(
                            stage=Stage.OPEN,
                            auth_status=classify(error).auth_status,
                            can_refresh=endpoint.can_refresh,
                            refreshed=refreshed,
                            content_released=None,
                            attempt_content_released=False,
                            normal_stop_seen=False,
                            continuing=False,
                        )
                        if (
                            Repair.REFRESH in found
                            and await scope.attempt.correct(error)
                            is ProviderCorrectionAction.RETRY
                        ):
                            refreshed = True
                            endpoint.request_refresh()
                            continue
                        if not scope.attempt.accepted:
                            decision = await scope.attempt.fail(error)
                            if decision.retry_allowed:
                                continue
                            if decision.error is not error:
                                raise decision.error from error
                    execution.fail(error)
                    raise
                finally:
                    if scope is not None:
                        await scope.aclose(active_error=sys.exception())
            if execution.last_failure is not None:
                raise execution.last_failure
            raise RuntimeError("OpenAI model discovery ended without an outcome.")
        finally:
            try:
                await request_client.aclose()
            finally:
                execution.abandon()

    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        session_id = _stable_session_id(
            call, ("x-claude-code-session-id",), scope="messages"
        )
        return self._responses.stream_messages(
            request,
            call,
            endpoint_context=self._endpoint(
                session_id=str(uuid.uuid4()) if session_id is None else session_id
            ),
            prompt_cache_key=session_id,
        )

    @override
    def stream_chat(
        self, request: ChatRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._responses.stream_chat(
            request, call, endpoint_context=self._endpoint(session_id=str(uuid.uuid4()))
        )

    @override
    def stream_gemini(
        self, request: GeminiRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._responses.stream_gemini(
            request, call, endpoint_context=self._endpoint(session_id=str(uuid.uuid4()))
        )

    def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        # The client's own prompt_cache_key already travels in the request body.
        session_id = _stable_session_id(
            call, ("session-id", "session_id"), scope="responses"
        )
        return self._responses.stream_responses(
            request,
            call,
            endpoint_context=self._endpoint(
                session_id=str(uuid.uuid4()) if session_id is None else session_id
            ),
        )


def _stable_session_id(
    call: ProviderCall, header_names: tuple[str, ...], *, scope: str
) -> str | None:
    """Derive a Codex session ID from the client's conversation header."""
    values = {
        value.lower()
        for key, value in call.request_headers.items()
        if key.lower() in header_names
    }
    if len(values) != 1:
        return None
    value = values.pop()
    if len(value) != 36:
        return None
    try:
        session = uuid.UUID(value)
    except ValueError:
        return None
    if session.int == 0 or str(session) != value:
        return None
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"fcc:codex:{scope}:{session}"))


def _model_list_client_version() -> str:
    """Format FCC's release and VCS development versions for the catalog API."""
    if FCC_VERSION == "dev":
        return "0.0.0-dev"
    parsed = Version(FCC_VERSION)
    formatted = f"{parsed.major}.{parsed.minor}.{parsed.micro}"
    if parsed.dev is not None:
        formatted += f"-dev.{parsed.dev}"
    if parsed.local is not None:
        formatted += f"+{parsed.local}"
    return formatted


async def _endpoint_required() -> str:
    raise RuntimeError(
        "Codex requests require request-scoped subscription credentials."
    )


def _model_infos(payload: object) -> frozenset[ProviderModelInfo]:
    models = payload.get("models") if is_wire_mapping(payload) else None
    if not is_wire_list(models):
        raise ValueError("OpenAI model-list response is missing the models array.")
    infos: set[ProviderModelInfo] = set()
    for model in models:
        if not is_wire_mapping(model):
            continue
        model_id = model.get("slug")
        visibility = model.get("visibility")
        if (
            not isinstance(model_id, str)
            or model_id.strip() == ""
            or visibility != "list"
        ):
            continue
        efforts = _reasoning_efforts(
            model.get(
                "supported_reasoning_levels", model.get("supported_reasoning_efforts")
            )
        )
        infos.add(
            ProviderModelInfo(
                model_id=model_id,
                supports_thinking=bool(efforts) if efforts is not None else None,
                reasoning_capability=reasoning_capability_from_options(
                    {"supported_efforts": efforts}
                ),
                input_modalities=optional_input_modalities(
                    model.get("input_modalities")
                ),
                context_window_tokens=optional_positive_int(
                    model.get("context_window")
                ),
            )
        )
    if len(infos) == 0:
        raise ValueError("OpenAI did not advertise any visible models.")
    return frozenset(infos)


def _reasoning_efforts(levels: object) -> list[str] | None:
    if not is_wire_list(levels):
        return None
    efforts: list[str] = []
    for level in levels:
        if not is_wire_mapping(level):
            return None
        effort = level.get("effort")
        if not isinstance(effort, str) or effort.strip() == "":
            return None
        efforts.append(effort)
    return efforts
