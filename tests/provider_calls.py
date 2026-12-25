"""Build ProviderCall values for provider and transport tests."""

from collections.abc import Mapping

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.core.stream_recovery import ContinuationSeed


def provider_call(
    response_model: str,
    *,
    request_id: str = "test-request",
    reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    input_tokens: int = 0,
    request_headers: Mapping[str, str] | None = None,
    model_info: ProviderModelInfo | None = None,
    continuation: ContinuationSeed | None = None,
) -> ProviderCall:
    """Return a call that answers as ``response_model`` with test defaults."""
    return ProviderCall(
        request_id=request_id,
        response_model=response_model,
        reasoning=reasoning,
        input_tokens=input_tokens,
        request_headers=request_headers
        if request_headers is not None and len(request_headers) > 0
        else {},
        model_info=model_info,
        continuation=continuation,
    )
