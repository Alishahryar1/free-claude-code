"""Provider-specific Chat adaptation, independent of HTTP resource ownership."""

from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import replace

from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.usage import anthropic_input_usage_fields
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.history_replay import ReplayOrigin
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ResponsesChatRequest,
    ResponsesConversionError,
    build_responses_chat_request,
)
from free_claude_code.core.openai_tool_names import encode_openai_chat_tool_names
from free_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningPolicy,
)
from free_claude_code.providers.history_replay import validate_history
from free_claude_code.providers.request_correction import Proposal

from .media_support import is_media_rejection
from .profiles import OpenAIChatProfile
from .reasoning import ModelPrefixReasoning
from .request_policy import (
    apply_openai_chat_body_policy,
    build_openai_chat_request_body,
)
from .stream_output import (
    ChatStreamOutput,
)
from .usage import (
    nested_usage_int,
    usage_int,
)


class OpenAIChatBehavior:
    """Default Chat behavior; exceptional providers override only their quirks."""

    def __init__(self, profile: OpenAIChatProfile) -> None:
        self._profile = profile

    @property
    def profile(self) -> OpenAIChatProfile:
        return self._profile

    def build_messages_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> JsonObject:
        """Build a provider request from the immutable profile."""
        body = build_openai_chat_request_body(
            request,
            reasoning=reasoning,
            policy=self.profile.request_policy,
            postprocessors=self.profile.request_postprocessors,
            structured_reasoning_details=self.profile.structured_reasoning_details,
        )
        return self.finalize_chat_body(body, reasoning=reasoning)

    def build_responses_body(
        self,
        request: OpenAIResponsesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> ResponsesChatRequest:
        """Build a Chat body directly from Responses ingress."""
        validate_history(request.model_dump(mode="json"))
        try:
            translated = build_responses_chat_request(
                request,
                reasoning_replay=self.profile.request_policy.reasoning_replay,
                structured_reasoning_details=(
                    self.profile.structured_reasoning_details
                ),
            )
        except ResponsesConversionError as exc:
            raise InvalidRequestError(str(exc)) from exc
        body = translated.body
        apply_openai_chat_body_policy(body, self.profile.request_policy)
        self.profile.apply_reasoning_to_body(body, reasoning)
        body = self.finalize_chat_body(body, reasoning=reasoning)
        encode_openai_chat_tool_names(body, translated.tool_names)
        return replace(translated, body=body)

    @property
    def reasoning_off_fields(self) -> tuple[tuple[str, ...], ...]:
        field = self.profile.reasoning.off_field
        return (field,) if field is not None else ()

    def reasoning_off_fields_for(
        self, model: str | None
    ) -> tuple[tuple[str, ...], ...]:
        """Return disable fields for ``model`` while preserving subclass overrides."""
        reasoning = self.profile.reasoning
        if isinstance(reasoning, ModelPrefixReasoning):
            field = reasoning.off_field_for_model(model)
            return (field,) if field is not None else ()
        return self.reasoning_off_fields

    @property
    def normal_max_tokens(self) -> int | None:
        return self.profile.request_policy.default_max_tokens

    def finalize_chat_body(
        self,
        body: JsonObject,
        *,
        reasoning: ReasoningPolicy,
    ) -> JsonObject:
        """Apply provider behavior that is independent of client protocol."""
        return body

    def prepare_history_body(
        self, body: JsonObject, origin: ReplayOrigin
    ) -> JsonObject:
        """Apply provider metadata after connection-scoped history projection."""
        return body

    def extra_reasoning_events(
        self,
        delta: Mapping[str, JsonValue],
        output: ChatStreamOutput,
        *,
        output_reasoning: bool,
    ) -> Iterable[str]:
        """Hook for provider-specific reasoning."""
        return ()

    def retry_request_body(self, error: Exception, body: JsonObject) -> Proposal | None:
        """Return a corrected request for one retry, or None."""
        return None

    def media_rejected(self, error: Exception) -> bool:
        """Whether the upstream rejected the request because it carried media."""
        return is_media_rejection(error)

    def reasoning_disable_rejected(self, error: Exception) -> bool:
        """Recognize provider-owned OFF rejection formats without learning state."""
        return False

    def failure_override(self, error: Exception) -> ExecutionFailure | None:
        """Return provider-specific failure semantics, or defer to shared policy."""
        return None

    def prepare_create_body(self, body: JsonObject) -> JsonObject:
        """Return the body passed to the upstream OpenAI-compatible client."""
        return body

    def normalize_stream(
        self,
        stream: AsyncIterator[ChatCompletionChunk],
        _body: Mapping[str, object],
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Return the provider-specific stream view consumed by the base runner."""
        return stream

    def normalize_chunk(self, chunk: ChatCompletionChunk) -> ChatCompletionChunk:
        """Normalize provider wire quirks before observation or presentation."""
        return chunk

    def record_tool_call_extra_content(
        self, tool_call_id: str, extra_content: JsonObject, *, origin: ReplayOrigin
    ) -> None:
        """Hook for providers that must replay OpenAI tool-call metadata later."""

    def tool_argument_aliases(self, body: JsonObject) -> dict[str, dict[str, str]]:
        """Return provider-specific per-tool argument aliases for this request."""
        return {}

    def cached_input_tokens(self, usage_info: object) -> int | None:
        """Return the provider's cached-input count from final Chat usage."""
        return nested_usage_int(
            usage_info,
            "prompt_tokens_details",
            "cached_tokens",
        )

    def cache_write_input_tokens(self, usage_info: object) -> int | None:
        """Return the provider's cache-write count from final Chat usage."""
        return nested_usage_int(
            usage_info,
            "prompt_tokens_details",
            "cache_write_tokens",
        )

    def anthropic_usage_fields(self, usage_info: object) -> dict[str, int]:
        """Split standard prompt cache counts for final Anthropic usage."""
        return anthropic_input_usage_fields(
            usage_int(usage_info, "prompt_tokens"),
            cache_read_tokens=self.cached_input_tokens(usage_info),
            cache_creation_tokens=self.cache_write_input_tokens(usage_info),
        )

    def retry_after_standard_corrections(
        self, error: Exception, body: JsonObject
    ) -> Proposal | None:
        """Offer one provider correction after the standard correction sequence."""
        return None
