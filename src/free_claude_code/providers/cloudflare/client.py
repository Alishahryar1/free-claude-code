"""Cloudflare Workers AI provider using OpenAI-compatible chat completions."""

import math
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import override
from urllib.parse import quote

import httpx
from openai.types.chat import ChatCompletionChunk

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.provider_catalog import CLOUDFLARE_AI_REST_ROOT
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.chat_completions.response import chat_failure
from free_claude_code.core.json_types import JsonValue
from free_claude_code.core.text import text_or
from free_claude_code.providers.admission import (
    ProviderAdmission,
    ProviderOperationKind,
)
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.http import maybe_await_aclose
from free_claude_code.providers.model_listing import (
    ModelListResponseError,
    extract_openai_model_infos,
)
from free_claude_code.providers.openai_chat import (
    ChatStreamOutput,
    ChatTemplateReasoning,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
    validate_extra_body_does_not_override_canonical_fields,
)
from free_claude_code.providers.openai_stream import chunk_choices

_REQUEST_POLICY = OpenAIChatRequestPolicy(
    provider_name="CLOUDFLARE",
    reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    include_extra_body=True,
    extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
    max_tokens_field="max_completion_tokens",
)
_PROFILE = OpenAIChatProfile(_REQUEST_POLICY, ChatTemplateReasoning())


def cloudflare_ai_base_url(api_root: str | None, account_id: str) -> str:
    """Return the account-scoped Cloudflare Workers AI OpenAI-compatible base URL."""

    return f"{_cloudflare_account_api_url(api_root, account_id)}/ai/v1"


def _cloudflare_model_search_url(api_root: str | None, account_id: str) -> str:
    """Return the Cloudflare account model-search endpoint URL."""

    return f"{_cloudflare_account_api_url(api_root, account_id)}/ai/models/search"


def _cloudflare_account_api_url(api_root: str | None, account_id: str) -> str:
    """Return the account-scoped Cloudflare API root URL."""

    stripped_account = account_id.strip()
    if stripped_account == "":
        raise ApplicationUnavailableError(
            "CLOUDFLARE_ACCOUNT_ID is not set. Add it in the Admin UI."
        )
    root = text_or(api_root, CLOUDFLARE_AI_REST_ROOT).rstrip("/")
    encoded_account = quote(stripped_account, safe="")
    return f"{root}/accounts/{encoded_account}"


class CloudflareChatBehavior(OpenAIChatBehavior):
    """Cloudflare Chat adaptation without HTTP ownership."""

    def __init__(self) -> None:
        super().__init__(_PROFILE)

    @override
    def normalize_chunk(self, chunk: ChatCompletionChunk) -> ChatCompletionChunk:
        choices = []
        changed = False
        for choice in chunk_choices(chunk):
            content = getattr(getattr(choice, "delta", None), "content", None)
            if content is None or isinstance(content, str):
                choices.append(choice)
                continue
            # Workers AI can emit numeric text tokens as JSON numbers, even 0.
            if type(content) is int or (
                type(content) is float and math.isfinite(content)
            ):
                delta = choice.delta.model_copy(update={"content": str(content)})
                choices.append(choice.model_copy(update={"delta": delta}))
                changed = True
            else:
                raise chat_failure(
                    "Cloudflare returned invalid text content in a Chat delta"
                )
        return chunk.model_copy(update={"choices": choices}) if changed else chunk

    @override
    def extra_reasoning_events(
        self,
        delta: Mapping[str, JsonValue],
        output: ChatStreamOutput,
        *,
        output_reasoning: bool,
    ) -> Iterator[str]:
        """Map Cloudflare's ``reasoning`` delta field to Anthropic thinking."""
        reasoning = _cloudflare_reasoning(delta)
        if not output_reasoning or reasoning is None:
            return
        yield from output.ensure_reasoning_block()
        yield output.emit_reasoning_delta(reasoning)


class CloudflareProvider(OpenAIChatProvider):
    """Cloudflare Workers AI OpenAI-compatible chat provider."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        account_id: str,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
    ):
        base_url = cloudflare_ai_base_url(config.base_url, account_id)
        self._model_search_url = _cloudflare_model_search_url(
            config.base_url, account_id
        )
        self._model_list_client = httpx.AsyncClient(
            proxy=config.proxy,
            timeout=httpx.Timeout(
                config.http_read_timeout,
                connect=config.http_connect_timeout,
                read=config.http_read_timeout,
                write=config.http_write_timeout,
            ),
        )
        super().__init__(
            replace(config, base_url=base_url),
            behavior=CloudflareChatBehavior(),
            admission=admission,
            history_cache=history_cache,
        )

    @override
    async def cleanup(self) -> None:
        """Release provider client resources."""
        await super().cleanup()
        await self._model_list_client.aclose()

    @override
    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Return Cloudflare Workers AI metadata from account model search."""

        async def request() -> httpx.Response:
            response = await self._model_list_client.get(
                self._model_search_url,
                params={"format": "openrouter"},
                headers=self._model_list_headers(),
            )
            try:
                return response.raise_for_status()
            except Exception:
                await maybe_await_aclose(response)
                raise

        execution = self._admission.start_execution(model=None)
        response = await execution.run_call(
            request,
            operation_kind=ProviderOperationKind.MODEL_DISCOVERY,
        )
        try:
            try:
                payload: JsonValue = response.json()
            except ValueError as exc:
                raise ModelListResponseError(
                    "CLOUDFLARE model-list response is malformed: invalid JSON"
                ) from exc
            return extract_openai_model_infos(payload, provider_name="CLOUDFLARE")
        finally:
            await maybe_await_aclose(response)

    def _model_list_headers(self) -> dict[str, str]:
        if self._api_key is None:
            raise AssertionError("Cloudflare requires a static API token")
        return {"Authorization": f"Bearer {self._api_key}"}


def _cloudflare_reasoning(delta: Mapping[str, JsonValue]) -> str | None:
    reasoning = delta.get("reasoning")
    if isinstance(reasoning, str) and reasoning != "":
        return reasoning

    model_extra = delta.get("model_extra")
    if isinstance(model_extra, Mapping):
        reasoning = model_extra.get("reasoning")
        if isinstance(reasoning, str) and reasoning != "":
            return reasoning

    return None
