"""Groq chat-completions provider with per-model reasoning negotiation."""

from dataclasses import dataclass
from typing import override

from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import (
    JsonObject,
)
from free_claude_code.core.reasoning import (
    ReasoningEffort,
    ReasoningPolicy,
)
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.openai_chat import (
    NamedEffortReasoning,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
    OpenAIModelListing,
    validate_extra_body_does_not_override_reasoning_fields,
)
from free_claude_code.providers.request_correction import Proposal

from .reasoning import (
    REASONING_FIELD,
    parse_reasoning_vocabulary,
    rewrite_reasoning_effort,
)
from .tpm import correct_tpm_completion_budget, token_limit_message

_GROQ_EFFORTS = (
    (ReasoningEffort.MINIMAL, "low"),
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.MEDIUM, "medium"),
    (ReasoningEffort.HIGH, "high"),
    (ReasoningEffort.XHIGH, "high"),
    (ReasoningEffort.MAX, "high"),
)
_REQUEST_POLICY = OpenAIChatRequestPolicy(
    provider_name="GROQ",
    reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    include_extra_body=True,
    extra_body_validator=validate_extra_body_does_not_override_reasoning_fields,
    max_tokens_field="max_completion_tokens",
    strip_message_names=True,
    unsupported_body_keys=frozenset({"logprobs", "logit_bias", "top_logprobs"}),
    normalize_n_to_one=True,
)
_PROFILE = OpenAIChatProfile(
    _REQUEST_POLICY,
    NamedEffortReasoning(
        _GROQ_EFFORTS,
        disabled_value="none",
        enabled_value="medium",
    ),
    model_listing=OpenAIModelListing(
        context_window_tokens_path=("context_window",),
        max_output_tokens_path=("max_completion_tokens",),
    ),
)


class GroqChatBehavior(OpenAIChatBehavior):
    """Groq Chat adaptation without HTTP ownership."""

    def __init__(self) -> None:
        super().__init__(_PROFILE)
        self._model_reasoning_vocabularies: dict[str, frozenset[str]] = {}

    @override
    def failure_override(self, error: Exception) -> ExecutionFailure | None:
        if token_limit_message(error) is None:
            return None
        return ExecutionFailure(
            FailureKind.INVALID_REQUEST,
            400,
            "Groq rejected this request because it exceeds the account's token-rate "
            "allowance. Reduce the request's token budget or use a model/provider "
            "with a higher allowance.",
            False,
        )

    @override
    def finalize_chat_body(
        self,
        body: JsonObject,
        *,
        reasoning: ReasoningPolicy,
    ) -> JsonObject:
        model = body.get("model")
        if not isinstance(model, str):
            return body
        accepted = self._model_reasoning_vocabularies.get(model)
        if accepted is None:
            return body
        rewritten = rewrite_reasoning_effort(body, accepted)
        return rewritten if rewritten is not None and len(rewritten) > 0 else body

    @override
    def reasoning_disable_rejected(self, error: Exception) -> bool:
        accepted = parse_reasoning_vocabulary(error)
        return accepted is not None and "none" not in accepted

    @override
    def retry_request_body(self, error: Exception, body: JsonObject) -> Proposal | None:
        accepted = parse_reasoning_vocabulary(error)
        model = body.get("model")
        if accepted is None or not isinstance(model, str):
            return None

        retry_body = rewrite_reasoning_effort(body, accepted)
        if retry_body is None:
            return None

        note = (
            "omitted reasoning_effort"
            if REASONING_FIELD not in retry_body
            else "adjusted reasoning_effort"
        )
        return Proposal(
            retry_body, note, ReasoningVocabularyLearned(self, model, accepted)
        )

    def learn_reasoning_vocabulary(self, model: str, accepted: frozenset[str]) -> None:
        self._model_reasoning_vocabularies[model] = accepted

    @override
    def retry_after_standard_corrections(
        self,
        error: Exception,
        body: JsonObject,
    ) -> Proposal | None:
        correction = correct_tpm_completion_budget(error, body)
        if correction is None:
            return None
        return Proposal(
            correction.body,
            f"TPM limit={correction.limit} requested={correction.requested}; "
            f"max_completion_tokens {correction.previous_max_completion_tokens} -> "
            f"{correction.corrected_max_completion_tokens}",
        )


@dataclass(frozen=True, slots=True)
class ReasoningVocabularyLearned:
    """The reasoning efforts a Groq model accepts, named by a rejection."""

    behavior: GroqChatBehavior
    model: str
    accepted: frozenset[str]

    def apply(self) -> None:
        self.behavior.learn_reasoning_vocabulary(self.model, self.accepted)


class GroqProvider(OpenAIChatProvider):
    """Groq API with model-agnostic reasoning-vocabulary learning."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
    ) -> None:
        super().__init__(
            config,
            behavior=GroqChatBehavior(),
            admission=admission,
            history_cache=history_cache,
        )
