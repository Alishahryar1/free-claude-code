"""Tests for the OpenAI-compatible /v1/embeddings API handler."""

import json
from collections.abc import AsyncIterator
from typing import Any, override
from unittest.mock import AsyncMock

import pytest
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from free_claude_code.api.handlers import EmbeddingsHandler
from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.ports import ProviderCall
from free_claude_code.config.settings import Settings
from free_claude_code.core.embeddings import EmbeddingsRequest
from free_claude_code.core.stream_output import StreamOutput
from tests.wire_payload import load_json_value


class FakeEmbeddingsProvider:
    """A minimal fake provider that returns a canned embeddings response."""

    def __init__(self, response: dict[str, Any] | None = None) -> None:
        self.requests: list[EmbeddingsRequest] = []
        self.response = response or {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "embedding": [0.1, 0.2, 0.3],
                    "index": 0,
                }
            ],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }

    async def cleanup(self) -> None:
        return None

    @override
    async def stream_embeddings(
        self, request: EmbeddingsRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self.requests.append(request)
        yield StreamOutput((f"data: {json.dumps(self.response)}\n\n",))


def _json_content(response: JSONResponse) -> dict[str, Any]:
    content = load_json_value(bytes(response.body).decode("utf-8"))
    assert isinstance(content, dict)
    return content


@pytest.mark.asyncio
async def test_embeddings_handler_returns_vector_response() -> None:
    provider = FakeEmbeddingsProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int):
        return provider

    handler = EmbeddingsHandler(
        Settings(),
        provider_resolver=AsyncMock(side_effect=resolve_provider),
    )
    request = EmbeddingsRequest(
        model="openai_api/text-embedding-3-small",
        input="hello world",
    )

    response = await handler.create(request, request_id="req_test")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 200

    content = _json_content(response)
    assert content["object"] == "list"
    assert len(content["data"]) == 1
    assert content["data"][0]["object"] == "embedding"
    assert content["data"][0]["embedding"] == [0.1, 0.2, 0.3]
    assert content["data"][0]["index"] == 0
    assert content["model"] == "text-embedding-3-small"
    assert content["usage"]["prompt_tokens"] == 5
    assert content["usage"]["total_tokens"] == 5

    # The routed model should be the provider model name, not the gateway ref.
    assert provider.requests[0].model == "text-embedding-3-small"
    assert provider.requests[0].input == "hello world"


@pytest.mark.asyncio
async def test_embeddings_handler_accepts_array_input() -> None:
    provider = FakeEmbeddingsProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int):
        return provider

    handler = EmbeddingsHandler(
        Settings(),
        provider_resolver=AsyncMock(side_effect=resolve_provider),
    )
    request = EmbeddingsRequest(
        model="openai_api/text-embedding-3-small",
        input=["first", "second"],
    )

    response = await handler.create(request, request_id="req_test")
    content = _json_content(response)
    assert content["object"] == "list"
    assert len(content["data"]) == 1
    assert provider.requests[0].input == ["first", "second"]


@pytest.mark.asyncio
async def test_embeddings_handler_rejects_empty_model() -> None:
    provider = FakeEmbeddingsProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int):
        return provider

    handler = EmbeddingsHandler(
        Settings(),
        provider_resolver=AsyncMock(side_effect=resolve_provider),
    )
    # Whitespace-only model passes pydantic min_length but is rejected by the handler.
    request = EmbeddingsRequest.model_construct(model="   ", input="hello world")

    response = await handler.create(request, request_id="req_test")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    content = _json_content(response)
    assert content["error"]["type"] == "invalid_request_error"
    assert "model must not be empty" in content["error"]["message"].lower()


@pytest.mark.asyncio
async def test_embeddings_handler_uses_default_embedding_model_when_configured() -> None:
    """When no model is specified and MODEL_EMBEDDINGS is set, use it as the default."""
    provider = FakeEmbeddingsProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int):
        return provider

    settings = Settings(model_embeddings="openai_api/text-embedding-3-small")
    handler = EmbeddingsHandler(
        settings,
        provider_resolver=AsyncMock(side_effect=resolve_provider),
    )
    request = EmbeddingsRequest(input="hello world")

    response = await handler.create(request, request_id="req_test")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 200

    # The routed model should be the configured default.
    assert provider.requests[0].model == "text-embedding-3-small"
    assert provider.requests[0].input == "hello world"


@pytest.mark.asyncio
async def test_embeddings_handler_rejects_missing_model_when_not_configured() -> None:
    """When no model is specified and MODEL_EMBEDDINGS is unset, return 400."""
    provider = FakeEmbeddingsProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int):
        return provider

    handler = EmbeddingsHandler(
        Settings(),
        provider_resolver=AsyncMock(side_effect=resolve_provider),
    )
    request = EmbeddingsRequest(input="hello world")

    response = await handler.create(request, request_id="req_test")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    content = _json_content(response)
    assert content["error"]["type"] == "invalid_request_error"
    assert "model must not be empty" in content["error"]["message"].lower()


@pytest.mark.asyncio
async def test_embeddings_request_rejects_invalid_encoding_format() -> None:
    """Pydantic rejects invalid encoding_format at construction time."""
    with pytest.raises(ValidationError, match="encoding_format"):
        EmbeddingsRequest(
            model="openai_api/text-embedding-3-small",
            input="hello",
            encoding_format="invalid",
        )


@pytest.mark.asyncio
async def test_embeddings_request_rejects_empty_input() -> None:
    """Pydantic rejects empty input at construction time."""
    with pytest.raises(ValidationError, match="input"):
        EmbeddingsRequest(
            model="openai_api/text-embedding-3-small",
            input="",
        )


@pytest.mark.asyncio
async def test_embeddings_handler_passes_extra_body_to_provider() -> None:
    """Verify extra_body (e.g. NVIDIA NIM modality params) reaches the provider."""

    class CaptureProvider(FakeEmbeddingsProvider):
        @override
        async def stream_embeddings(
            self, request: EmbeddingsRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            self.captured_extra_body = request.extra_body
            async for output in super().stream_embeddings(request, call):
                yield output

    provider = CaptureProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int):
        return provider

    handler = EmbeddingsHandler(
        Settings(),
        provider_resolver=AsyncMock(side_effect=resolve_provider),
    )
    request = EmbeddingsRequest(
        model="nvidia_nim/nvidia/nemotron-3.5-embed-1b",
        input=["https://example.com/image.jpg"],
        encoding_format="float",
        extra_body={"modality": "image", "input_type": "", "truncate": "END"},
    )

    response = await handler.create(request, request_id="req_test")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 200
    assert provider.captured_extra_body == {
        "modality": "image",
        "input_type": "",
        "truncate": "END",
    }


@pytest.mark.asyncio
async def test_embeddings_handler_provider_error_raises_application_error() -> None:
    class ErrorProvider(FakeEmbeddingsProvider):
        @override
        def stream_embeddings(
            self, request: EmbeddingsRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            raise InvalidRequestError("unsupported model")

    provider = ErrorProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int):
        return provider

    handler = EmbeddingsHandler(
        Settings(),
        provider_resolver=AsyncMock(side_effect=resolve_provider),
    )
    request = EmbeddingsRequest(
        model="openai_api/text-embedding-3-small",
        input="hello",
    )

    with pytest.raises(InvalidRequestError, match="unsupported model"):
        await handler.create(request, request_id="req_test")
