"""OpenAI-compatible provider family."""

from dataclasses import replace

from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache

from .behavior import OpenAIChatBehavior
from .client import OpenAIAsyncCredentialProvider, create_chat_client
from .extra_body import (
    validate_extra_body_does_not_override_canonical_fields,
    validate_extra_body_does_not_override_reasoning_fields,
)
from .native_output import NativeChatStreamOutput
from .output_cap import clamp_output_tokens
from .profiles import OPENAI_CHAT_PROFILES, OpenAIChatProfile, OpenAIModelListing
from .provider import OpenAIChatProvider
from .reasoning import (
    NO_REASONING,
    ChatTemplateReasoning,
    NamedEffortReasoning,
    ReasoningEncoder,
    ReasoningObject,
    ThinkingObjectReasoning,
)
from .request_policy import (
    OpenAIChatRequestPolicy,
    apply_openai_chat_body_policy,
    build_openai_chat_request_body,
)
from .stream_output import (
    AnthropicChatStreamOutput,
    ChatStreamOutput,
    ChatStreamUsage,
    CompletedToolCall,
    ResponsesChatStreamOutput,
)
from .transport import OpenAIChatTransport
from .usage import usage_int


def create_openai_chat_provider(
    provider_id: str,
    config: ProviderConfig,
    admission: ProviderAdmission,
    history_cache: HistoryModeCache | None = None,
) -> OpenAIChatProvider:
    """Construct one profile-driven provider."""
    profile = OPENAI_CHAT_PROFILES.get(provider_id)
    if profile is None:
        raise KeyError(f"No declarative OpenAI-chat profile for {provider_id!r}")
    base_url = PROVIDER_CATALOG[provider_id].api_base(config.base_url)
    if base_url != config.base_url:
        config = replace(config, base_url=base_url)
    return OpenAIChatProvider(
        config,
        profile=profile,
        admission=admission,
        history_cache=history_cache,
        default_headers=(
            {"User-Agent": profile.user_agent}
            if profile.user_agent not in (None, "")
            else None
        ),
    )


__all__ = [
    "NO_REASONING",
    "OPENAI_CHAT_PROFILES",
    "AnthropicChatStreamOutput",
    "ChatStreamOutput",
    "ChatStreamUsage",
    "ChatTemplateReasoning",
    "CompletedToolCall",
    "NamedEffortReasoning",
    "NativeChatStreamOutput",
    "OpenAIAsyncCredentialProvider",
    "OpenAIChatBehavior",
    "OpenAIChatProfile",
    "OpenAIChatProvider",
    "OpenAIChatRequestPolicy",
    "OpenAIChatTransport",
    "OpenAIModelListing",
    "ReasoningEncoder",
    "ReasoningObject",
    "ResponsesChatStreamOutput",
    "ThinkingObjectReasoning",
    "apply_openai_chat_body_policy",
    "build_openai_chat_request_body",
    "clamp_output_tokens",
    "create_chat_client",
    "create_openai_chat_provider",
    "usage_int",
    "validate_extra_body_does_not_override_canonical_fields",
    "validate_extra_body_does_not_override_reasoning_fields",
]
