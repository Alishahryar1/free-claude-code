"""Tests for the Azure OpenAI v1 provider profile."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from free_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningEffort,
    ReasoningPolicy,
)
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    immediate_admission,
    make_provider_config,
    messages_chat_body,
    profiled_provider,
)
from tests.wire_payload import array_payload, object_payload

AZURE_OPENAI_BASE_URL = "https://example-resource.openai.azure.com/openai/v1/"
AZURE_OPENAI_DEPLOYMENT = "gpt-5.1"


def _provider() -> OpenAIChatProvider:
    return profiled_provider(
        "azure_openai",
        make_provider_config(
            api_key="azure-key",
            base_url=AZURE_OPENAI_BASE_URL,
        ),
        admission=immediate_admission(),
    )


def test_init_uses_resource_v1_url_and_api_key() -> None:
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI"
    ) as openai_client:
        provider = _provider()

    assert provider._provider_name == "AZURE_OPENAI"
    assert provider._api_key == "azure-key"
    assert provider._base_url == AZURE_OPENAI_BASE_URL.rstrip("/")
    assert openai_client.call_args.kwargs["api_key"] == "azure-key"
    assert openai_client.call_args.kwargs["base_url"] == AZURE_OPENAI_BASE_URL.rstrip(
        "/"
    )


def test_request_uses_deployment_name_modern_token_field_tools_and_reasoning() -> None:
    request = make_messages_request(
        AZURE_OPENAI_DEPLOYMENT,
        temperature=None,
        top_p=None,
        tools=[
            {
                "name": "read_file",
                "description": "Read one file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
    )

    body = messages_chat_body(
        _provider(), request, reasoning=ReasoningPolicy.on(effort=ReasoningEffort.HIGH)
    )

    assert body["model"] == AZURE_OPENAI_DEPLOYMENT
    assert array_payload(body["messages"])[0] == {
        "role": "system",
        "content": "System prompt",
    }
    assert body["max_completion_tokens"] == 100
    assert "max_tokens" not in body
    assert body["reasoning_effort"] == "high"
    assert (
        object_payload(object_payload(array_payload(body["tools"])[0])["function"])[
            "name"
        ]
        == "read_file"
    )


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (ReasoningPolicy.off(), "none"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL), "low"),
        (ReasoningPolicy.on(effort=ReasoningEffort.XHIGH), "high"),
        (ReasoningPolicy.on(effort=ReasoningEffort.MAX), "high"),
    ],
)
def test_reasoning_uses_azure_supported_provider_vocabulary(
    policy: ReasoningPolicy,
    expected: str,
) -> None:
    body = messages_chat_body(
        _provider(),
        make_messages_request(
            AZURE_OPENAI_DEPLOYMENT,
            temperature=None,
            top_p=None,
        ),
        reasoning=policy,
    )

    assert body["reasoning_effort"] == expected


def test_reasoning_history_replays_in_native_field() -> None:
    request = make_messages_request(
        AZURE_OPENAI_DEPLOYMENT,
        temperature=None,
        top_p=None,
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Inspect the repository."},
                    {"type": "text", "text": "I found the file."},
                ],
            },
            {"role": "user", "content": "Continue."},
        ],
    )

    body = messages_chat_body(_provider(), request, reasoning=DEFAULT_REASONING_POLICY)
    assistant = next(
        message
        for message in array_payload(body["messages"])
        if object_payload(message)["role"] == "assistant"
    )

    assert object_payload(assistant)["content"] == "I found the file."
    assert object_payload(assistant)["reasoning_content"] == "Inspect the repository."
    assert object_payload(assistant)["reasoning_content"] == "Inspect the repository."
    assert "reasoning" not in object_payload(assistant)


@pytest.mark.asyncio
async def test_model_discovery_does_not_advertise_model_ids_as_deployments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider()
    mock_list = AsyncMock(
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(id="gpt-5.1"),
                SimpleNamespace(id="gpt-4.1"),
            ]
        )
    )
    monkeypatch.setattr(provider._client.models, "list", mock_list)

    assert await provider.list_model_infos() == frozenset()
    mock_list.assert_awaited_once_with()
