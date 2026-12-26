"""NVIDIA NIM provider implementation."""

import json
import re
from collections.abc import Mapping
from typing import override

import openai

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import NVIDIA_NIM_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.canonical_failures import (
    context_window_exceeded_provider_failure,
    overloaded_provider_failure,
)
from free_claude_code.providers.failure_classification import error_mappings
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatProvider,
)
from free_claude_code.providers.request_correction import Proposal

from .models import HOSTED_MODEL_EXCLUSIONS
from .request_options import (
    NIM_REQUEST_POLICY,
    apply_nim_request_options,
    build_nim_request_body,
)
from .retry import (
    clone_body_without_chat_template,
)
from .tool_schema import (
    body_without_nim_tool_argument_aliases,
    nim_tool_argument_aliases_from_body,
)

_DEGRADED_FUNCTION_STATE = "degraded function cannot be invoked"
_FIRST_FRAME_TIMEOUT_SECONDS = 45.0
_DEGRADED_FUNCTION_MESSAGE = (
    "NVIDIA cannot run this model right now. Choose another model if this continues."
)
_MISSING_FUNCTION_STATE = "not found for account "
_MISSING_FUNCTION_MESSAGE = (
    "NVIDIA does not offer this model to your account. Choose another model."
)
_NEGATIVE_MAX_TOKENS_PATTERN = re.compile(
    r"\bmax_tokens must be at least 1,\s*got\s+-[1-9]\d*\b",
    re.IGNORECASE,
)
_PROFILE = OpenAIChatProfile(
    NIM_REQUEST_POLICY,
    NO_REASONING,
)


class NvidiaNimChatBehavior(OpenAIChatBehavior):
    """NVIDIA NIM Chat adaptation without HTTP ownership."""

    def __init__(self) -> None:
        super().__init__(_PROFILE)

    @property
    @override
    def reasoning_off_fields(self) -> tuple[tuple[str, ...], ...]:
        return (("reasoning_effort",),)

    @property
    @override
    def fallback_client_errors(self) -> bool:
        return True

    @property
    @override
    def fallback_zero_frame_timeouts(self) -> bool:
        return True

    @property
    @override
    def trace_request_payload(self) -> bool:
        return False

    @override
    def build_messages_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> JsonObject:
        """Internal helper for tests and shared building."""
        return build_nim_request_body(
            request,
            reasoning=reasoning,
        )

    @override
    def finalize_chat_body(
        self,
        body: JsonObject,
        *,
        reasoning: ReasoningPolicy,
    ) -> JsonObject:
        """Apply NIM policy after either client-protocol translation."""
        apply_nim_request_options(body, reasoning)
        return body

    @override
    def prepare_create_body(self, body: JsonObject) -> JsonObject:
        """Strip private request metadata before calling NVIDIA NIM."""
        return body_without_nim_tool_argument_aliases(body)

    @override
    def tool_argument_aliases(self, body: JsonObject) -> dict[str, dict[str, str]]:
        """Return NIM tool argument aliases captured while building this request."""
        return nim_tool_argument_aliases_from_body(body)

    @override
    def retry_request_body(self, error: Exception, body: JsonObject) -> Proposal | None:
        """Retry once with a downgraded body when NIM rejects a known field."""
        status_code = getattr(error, "status_code", None)
        bad_request_like = isinstance(error, openai.BadRequestError) or (
            status_code == 400
        )

        error_text = str(error)
        error_body: object = getattr(error, "body", None)
        if error_body is not None:
            error_text = f"{error_text} {json.dumps(error_body, default=str)}"
        error_text = error_text.lower()

        if not bad_request_like:
            return None

        if "chat_template" in error_text:
            retry_body = clone_body_without_chat_template(body)
            if retry_body is None:
                return None
            return Proposal(retry_body, "dropped chat_template")

        return None

    @override
    def failure_override(self, error: Exception) -> ExecutionFailure | None:
        """Classify NVIDIA-specific responses by their actual semantics."""
        if isinstance(error, openai.NotFoundError):
            if any(_is_missing_function(body) for body in error_mappings(error.body)):
                return ExecutionFailure(
                    FailureKind.UPSTREAM, 404, _MISSING_FUNCTION_MESSAGE, False
                )
            return None
        if not isinstance(error, openai.BadRequestError | openai.InternalServerError):
            return None
        if error.status_code not in (400, 500):
            return None
        bodies = error_mappings(error.body)
        if any(_is_context_window_exhaustion(body) for body in bodies):
            return context_window_exceeded_provider_failure()
        if isinstance(error, openai.BadRequestError) and any(
            _is_degraded_function(body) for body in bodies
        ):
            return overloaded_provider_failure(_DEGRADED_FUNCTION_MESSAGE)
        return None


class NvidiaNimProvider(OpenAIChatProvider):
    """NVIDIA NIM provider using official OpenAI client."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
    ):
        super().__init__(
            config,
            behavior=NvidiaNimChatBehavior(),
            admission=admission,
            history_cache=history_cache,
            first_frame_timeout_s=_FIRST_FRAME_TIMEOUT_SECONDS,
            track_connections=True,
        )

    @override
    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Filter known unavailable and non-chat models from hosted discovery."""
        infos = await super().list_model_infos()
        if self._base_url != NVIDIA_NIM_DEFAULT_BASE:
            return infos
        return frozenset(
            info for info in infos if info.model_id not in HOSTED_MODEL_EXCLUSIONS
        )


def _is_context_window_exhaustion(body: Mapping[object, object]) -> bool:
    message = body.get("message")
    return (
        body.get("param") == "max_tokens"
        and isinstance(message, str)
        and _NEGATIVE_MAX_TOKENS_PATTERN.search(message) is not None
    )


def _is_degraded_function(body: Mapping[object, object]) -> bool:
    detail = body.get("detail")
    if not isinstance(detail, str):
        return False
    function_ref, separator, state = detail.lower().partition(": ")
    function_id = function_ref.removeprefix("function id ").strip(" '\"")
    return (
        separator != ""
        and function_ref.startswith("function id ")
        and function_id != ""
        and state.strip() == _DEGRADED_FUNCTION_STATE
    )


def _is_missing_function(body: Mapping[object, object]) -> bool:
    detail = body.get("detail")
    if not isinstance(detail, str):
        return False
    function_ref, _, state = detail.lower().partition(": ")
    return function_ref.startswith("function ") and state.startswith(
        _MISSING_FUNCTION_STATE
    )
