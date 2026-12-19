"""Shared Google behavior for OpenAI-compatible Gemini endpoints."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import override

from free_claude_code.core.history_replay import ReplayOrigin
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.openai_chat import (
    ChatStreamOutput,
    OpenAIAsyncCredentialProvider,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatProvider,
)

from .thought_signatures import (
    apply_google_thought_signatures,
    apply_native_message_signatures,
)

_MAX_TOOL_CALL_EXTRA_CONTENT_CACHE = 4096


class GoogleChatBehavior(OpenAIChatBehavior):
    """Google Chat adaptation without HTTP ownership."""

    def __init__(self, profile: OpenAIChatProfile) -> None:
        super().__init__(profile)
        self._tool_call_extra_content_by_id: dict[
            tuple[ReplayOrigin, str], JsonObject
        ] = {}

    @override
    def record_tool_call_extra_content(
        self, tool_call_id: str, extra_content: JsonObject, *, origin: ReplayOrigin
    ) -> None:
        key = (origin, tool_call_id)
        if (
            key not in self._tool_call_extra_content_by_id
            and len(self._tool_call_extra_content_by_id)
            >= _MAX_TOOL_CALL_EXTRA_CONTENT_CACHE
        ):
            del self._tool_call_extra_content_by_id[
                next(iter(self._tool_call_extra_content_by_id))
            ]
        _ = self._tool_call_extra_content_by_id.pop(key, None)
        self._tool_call_extra_content_by_id[key] = deepcopy(extra_content)

    @override
    def prepare_history_body(
        self,
        body: JsonObject,
        origin: ReplayOrigin,
    ) -> JsonObject:
        apply_google_thought_signatures(
            body,
            tool_call_extra_content_by_id={
                call_id: metadata
                for (
                    source,
                    call_id,
                ), metadata in self._tool_call_extra_content_by_id.items()
                if origin.accepts(source)
            },
        )
        return body

    @override
    def finalize_chat_body(
        self, body: JsonObject, *, reasoning: ReasoningPolicy
    ) -> JsonObject:
        # Preserve the native caller field before generic history projection drops
        # unsupported Chat details. FCC carriers and cached metadata are resolved
        # later, using the actual attempt's origin.
        if isinstance(messages := body.get("messages"), list):
            apply_native_message_signatures(messages)
        return body

    @override
    def extra_reasoning_events(
        self,
        delta: Mapping[str, JsonValue],
        output: ChatStreamOutput,
        *,
        output_reasoning: bool,
    ) -> Iterator[str]:
        extra = delta.get("extra_content")
        if isinstance(extra, Mapping):
            google = extra.get("google")
            signature = (
                google.get("thought_signature") if isinstance(google, Mapping) else None
            )
            if isinstance(signature, str) and signature != "":
                record: JsonObject = {
                    "reasoning_details": [],
                    "extra_content": deepcopy(dict(extra)),
                }
                if not output.capture_reasoning_record(record):
                    output.defer_opaque_reasoning(signature)
        return iter(())


class GoogleOpenAIProvider(OpenAIChatProvider):
    """Shared thought-signature and request behavior for Google Gemini APIs."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        profile: OpenAIChatProfile,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
        api_key_provider: OpenAIAsyncCredentialProvider | None = None,
        default_headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            config,
            behavior=GoogleChatBehavior(profile),
            admission=admission,
            history_cache=history_cache,
            api_key_provider=api_key_provider,
            default_headers=default_headers,
        )
