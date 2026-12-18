"""NVIDIA NIM provider implementation."""

import json
import re
from collections.abc import Mapping
from typing import Any, override

import openai

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import NVIDIA_NIM_DEFAULT_BASE
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.canonical_failures import (
    context_window_exceeded_provider_failure,
    overloaded_provider_failure,
)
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
    clamp_nim_effort,
)
from .retry import (
    clone_body_without_chat_template,
)
from .tool_schema import (
    body_without_nim_tool_argument_aliases,
    nim_tool_argument_aliases_from_body,
)

_DEGRADED_FUNCTION_STATE = "degraded function cannot be invoked"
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
        # Reasoning-effort values each model's deployment rejected at least
        # once, learned from in-stream "Invalid request" corrections. Used to
        # clamp efforts before sending so known-bad values are not retried.
        self._rejected_efforts: dict[str, set[str]] = {}

    @property
    @override
    def reasoning_off_fields(self) -> tuple[tuple[str, ...], ...]:
        return (("reasoning_effort",),)

    @override
    def build_messages_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> dict[str, Any]:
        """Internal helper for tests and shared building."""
        return build_nim_request_body(
            request,
            reasoning=reasoning,
        )

    @override
    def finalize_chat_body(
        self,
        body: dict[str, Any],
        *,
        reasoning: ReasoningPolicy,
    ) -> dict[str, Any]:
        """Apply NIM policy after either client-protocol translation."""
        apply_nim_request_options(body, reasoning)
        return body

    @override
    def prepare_create_body(self, body: dict[str, Any]) -> dict[str, Any]:
        """Strip private request metadata before calling NVIDIA NIM."""
        self._apply_learned_effort_clamp(body)
        return body_without_nim_tool_argument_aliases(body)

    def _apply_learned_effort_clamp(self, body: dict[str, Any]) -> None:
        """Clamp an effort this model already rejected, before sending."""
        model = body.get("model")
        effort = body.get("reasoning_effort")
        if not isinstance(model, str) or not isinstance(effort, str):
            return
        rejected = self._rejected_efforts.get(model)
        if not rejected or effort not in rejected:
            return
        clamped = clamp_nim_effort(model, effort, rejected=frozenset(rejected))
        if clamped is None:
            body.pop("reasoning_effort", None)
        else:
            body["reasoning_effort"] = clamped

    @override
    def tool_argument_aliases(self, body: dict[str, Any]) -> dict[str, dict[str, str]]:
        """Return NIM tool argument aliases captured while building this request."""
        return nim_tool_argument_aliases_from_body(body)

    @override
    def retry_request_body(
        self, error: Exception, body: dict[str, Any]
    ) -> Proposal | None:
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

        effort_proposal = self._effort_downgrade_proposal(error, body, error_text)
        if effort_proposal is not None:
            return effort_proposal

        if not bad_request_like:
            return None

        if "chat_template" in error_text:
            retry_body = clone_body_without_chat_template(body)
            if retry_body is None:
                return None
            return Proposal(retry_body, "dropped chat_template")

        return None

    def _effort_downgrade_proposal(
        self, error: Exception, body: dict[str, Any], error_text: str
    ) -> Proposal | None:
        """Learn from in-stream 'Invalid request' rejections of an effort.

        NIM deployments with a narrower effort vocabulary answer HTTP 200 and
        emit {"error":{"message":"Invalid request"}} as the first SSE event;
        the OpenAI SDK surfaces that as openai.APIError without a status
        code, so the bad_request_like gate never sees it. The rejected value
        is remembered per model so later requests clamp before sending.
        """
        if isinstance(error, openai.BadRequestError):
            return None
        if "invalid request" not in error_text:
            return None
        model = body.get("model")
        effort = body.get("reasoning_effort")
        if not isinstance(model, str) or not isinstance(effort, str):
            return None
        rejected = self._rejected_efforts.setdefault(model, set())
        if effort in rejected:
            # Already learned as bad; the pre-send clamp should have
            # prevented it, so never loop on the same correction.
            return None
        rejected.add(effort)
        clamped = clamp_nim_effort(model, effort, rejected=frozenset(rejected))
        retry_body = dict(body)
        if clamped is None:
            retry_body.pop("reasoning_effort", None)
            note = f"dropped unsupported reasoning_effort={effort} for {model}"
        else:
            retry_body["reasoning_effort"] = clamped
            note = f"downgraded reasoning_effort {effort} -> {clamped} for {model}"
        return Proposal(retry_body, note)

    @override
    def failure_override(self, error: Exception) -> ExecutionFailure | None:
        """Classify NVIDIA-specific 400/500 responses by their actual semantics."""
        if not isinstance(error, openai.BadRequestError | openai.InternalServerError):
            return None
        if error.status_code not in (400, 500):
            return None
        bodies = _nim_error_bodies(error)
        if any(_is_context_window_exhaustion(body) for body in bodies):
            return context_window_exceeded_provider_failure()
        if isinstance(error, openai.BadRequestError) and any(
            _is_degraded_function(body) for body in bodies
        ):
            return overloaded_provider_failure()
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


def _nim_error_bodies(error: Exception) -> tuple[Mapping[str, Any], ...]:
    body = getattr(error, "body", None)
    if not isinstance(body, Mapping):
        return ()
    nested = body.get("error")
    if isinstance(nested, Mapping):
        return body, nested
    return (body,)


def _is_context_window_exhaustion(body: Mapping[str, Any]) -> bool:
    message = body.get("message")
    return (
        body.get("param") == "max_tokens"
        and isinstance(message, str)
        and _NEGATIVE_MAX_TOKENS_PATTERN.search(message) is not None
    )


def _is_degraded_function(body: Mapping[str, Any]) -> bool:
    detail = body.get("detail")
    if not isinstance(detail, str):
        return False
    function_ref, separator, state = detail.lower().partition(": ")
    function_id = function_ref.removeprefix("function id ").strip(" '\"")
    return bool(
        separator
        and function_ref.startswith("function id ")
        and function_id
        and state.strip() == _DEGRADED_FUNCTION_STATE
    )
