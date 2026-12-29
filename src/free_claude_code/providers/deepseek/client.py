"""DeepSeek provider implementation (OpenAI-compatible Chat Completions)."""

from typing import override

from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatProvider,
    usage_int,
)

from .compat import (
    DEEPSEEK_REQUEST_POLICY,
    build_deepseek_request_body,
    finalize_deepseek_chat_body,
)

_PROFILE = OpenAIChatProfile(
    DEEPSEEK_REQUEST_POLICY,
    NO_REASONING,
)


def _deepseek_cache_partition(
    usage_info: object,
) -> tuple[int, int, int | None] | None:
    cache_hit_tokens = usage_int(usage_info, "prompt_cache_hit_tokens")
    cache_miss_tokens = usage_int(usage_info, "prompt_cache_miss_tokens")
    if (
        cache_hit_tokens is None
        or cache_hit_tokens < 0
        or cache_miss_tokens is None
        or cache_miss_tokens < 0
    ):
        return None

    prompt_tokens = usage_int(usage_info, "prompt_tokens")
    if prompt_tokens is None or prompt_tokens < 0:
        return cache_hit_tokens, cache_miss_tokens, None
    if prompt_tokens != cache_hit_tokens + cache_miss_tokens:
        return None
    return cache_hit_tokens, cache_miss_tokens, prompt_tokens


class DeepSeekChatBehavior(OpenAIChatBehavior):
    """DeepSeek Chat adaptation without HTTP ownership."""

    def __init__(self, profile: OpenAIChatProfile = _PROFILE) -> None:
        super().__init__(profile)

    @property
    @override
    def reasoning_off_fields(self) -> tuple[tuple[str, ...], ...]:
        return (("extra_body", "thinking"),)

    @property
    @override
    def normal_max_tokens(self) -> int:
        return ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS

    @override
    def build_messages_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> JsonObject:
        return build_deepseek_request_body(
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
        """Apply DeepSeek policy after either client-protocol translation."""
        finalize_deepseek_chat_body(body, reasoning)
        return body

    @override
    def cached_input_tokens(self, usage_info: object) -> int | None:
        cache_partition = _deepseek_cache_partition(usage_info)
        if cache_partition is None:
            return None
        cache_hit_tokens, _, prompt_tokens = cache_partition
        return cache_hit_tokens if prompt_tokens is not None else None

    @override
    def anthropic_usage_fields(self, usage_info: object) -> dict[str, int]:
        cache_partition = _deepseek_cache_partition(usage_info)
        if cache_partition is None:
            return {}
        cache_hit_tokens, cache_miss_tokens, _ = cache_partition
        return {
            "input_tokens": cache_miss_tokens,
            "cache_read_input_tokens": cache_hit_tokens,
        }


class DeepSeekProvider(OpenAIChatProvider):
    """DeepSeek using ``https://api.deepseek.com`` Chat Completions."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
    ):
        super().__init__(
            config,
            behavior=DeepSeekChatBehavior(),
            admission=admission,
            history_cache=history_cache,
        )
