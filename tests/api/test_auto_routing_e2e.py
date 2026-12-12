"""End-to-end checks for the ``auto`` virtual model against fake providers."""

import json
from collections.abc import AsyncIterator
from contextlib import AbstractContextManager
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.config.api_keys import normalize_api_keys
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import MessagesRequest
from free_claude_code.core.anthropic.models import ContentBlockToolUse
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.chat_completions.response import ChatOutput
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningCapability
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.canonical_failures import (
    context_window_exceeded_provider_failure,
)
from free_claude_code.runtime.provider_manager import ProviderGenerationLease
from tests.api.model_fallback_support import (
    ControlledFallbackProvider,
    fallback_client,
    text_stream,
)
from tests.api.support import provider_manager_for_app

LIGHT_REF = "nvidia_nim/light-model"
HEAVY_REF = "groq/heavy-model"
STANDARD_REF = "open_router/standard-model"
CLASSIFIER_REF = "open_router/classifier-model"
CLASSIFIER_PROVIDER = "open_router"
TOOLS = [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}]


def _settings(*, enabled: bool) -> Settings:
    return Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=enabled,
        auto_light_models=LIGHT_REF,
        auto_standard_models=LIGHT_REF,
        auto_heavy_models=HEAVY_REF,
    )


def _payload(session: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "auto",
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": 32,
        "stream": False,
        "metadata": {"user_id": json.dumps({"session_id": session})},
    }


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _tool_use() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}],
    }


def _tool_result() -> dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
    }


def _providers() -> tuple[ControlledFallbackProvider, ControlledFallbackProvider]:
    light = ControlledFallbackProvider(text="ok")
    heavy = ControlledFallbackProvider(text="ok")
    return light, heavy


def test_auto_routes_trivial_turn_to_light_and_hard_turn_to_heavy() -> None:
    light, heavy = _providers()
    with fallback_client(
        light,
        heavy,
        settings=_settings(enabled=True),
    ) as client:
        trivial = client.post(
            "/v1/messages",
            json=_payload(
                "e2e-trivial", [_user("tolong perbaiki typo di README baris 12")]
            ),
        )
        hard = client.post(
            "/v1/messages",
            json=_payload(
                "e2e-hard",
                [_user("debug a race condition that shows up in the worker queue")],
            ),
        )

    assert trivial.status_code == 200
    assert hard.status_code == 200
    assert light.stream_models == ["light-model"]
    assert heavy.stream_models == ["heavy-model"]


def test_tool_result_continuation_keeps_locked_tier() -> None:
    light, heavy = _providers()
    with fallback_client(
        light,
        heavy,
        settings=_settings(enabled=True),
    ) as client:
        first = _payload(
            "e2e-lock", [_user("debug a race condition in the worker queue")]
        )
        client.post("/v1/messages", json=first)
        continuation = _payload(
            "e2e-lock",
            [
                _user("debug a race condition in the worker queue"),
                _tool_use(),
                _tool_result(),
            ],
        )
        response = client.post("/v1/messages", json=continuation)

    assert response.status_code == 200
    assert heavy.stream_models == ["heavy-model", "heavy-model"]
    assert light.stream_models == []


def _listed_model_ids(client: TestClient) -> set[str]:
    data: list[dict[str, str]] = client.get("/v1/models").json()["data"]
    return {entry["id"] for entry in data}


def test_auto_model_is_listed_only_when_routing_enabled() -> None:
    light, heavy = _providers()
    with fallback_client(light, heavy, settings=_settings(enabled=True)) as client:
        enabled_ids = _listed_model_ids(client)
    with fallback_client(light, heavy, settings=_settings(enabled=False)) as client:
        disabled_ids = _listed_model_ids(client)

    assert "auto" in enabled_ids
    assert "auto" not in disabled_ids


def test_empty_tier_settings_pick_discovered_models_by_context_window() -> None:
    """No AUTO_*_MODELS: tiers come from discovered models, smallest first."""
    small = ControlledFallbackProvider(text="ok")
    large = ControlledFallbackProvider(text="ok")
    settings = Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=True,
        nvidia_nim_api_keys=normalize_api_keys("test-key"),
    )
    with fallback_client(
        small,
        large,
        settings=settings,
        extra_providers={"open_router": ControlledFallbackProvider(text="ok")},
    ) as client:
        manager = provider_manager_for_app(client.app)
        manager.cache_model_infos(
            "nvidia_nim",
            {
                ProviderModelInfo("small-model", context_window_tokens=8_000),
                ProviderModelInfo("large-model", context_window_tokens=400_000),
            },
        )
        payload = _payload("e2e-discovered", [_user("tolong perbaiki typo di README")])
        payload.pop("tools")
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200, response.text
    assert small.stream_models == ["small-model"]
    assert large.stream_models == []


def test_context_overflow_escalates_next_request_in_same_turn() -> None:
    light = ControlledFallbackProvider(
        failure=context_window_exceeded_provider_failure()
    )
    standard = ControlledFallbackProvider(text="ok")
    settings = Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=True,
        auto_light_models=LIGHT_REF,
        auto_standard_models=STANDARD_REF,
        auto_heavy_models=HEAVY_REF,
    )
    with fallback_client(
        light,
        ControlledFallbackProvider(text="ok"),
        settings=settings,
        extra_providers={"open_router": standard},
    ) as client:
        first = _payload("e2e-overflow", [_user("tolong perbaiki typo di README")])
        first.pop("tools")
        overflow = client.post("/v1/messages", json=first)
        continuation = _payload(
            "e2e-overflow",
            [
                _user("tolong perbaiki typo di README"),
                _tool_use(),
                _tool_result(),
            ],
        )
        retried = client.post("/v1/messages", json=continuation)

    assert overflow.status_code == 400
    assert "prompt is too long" in overflow.text
    assert retried.status_code == 200, retried.text
    assert light.stream_models == ["light-model"]
    assert standard.stream_models == ["standard-model"]


TEXT_ONLY_REF = "nvidia_nim/text-model"
VISION_REF = "groq/vision-model"
CANDIDATES = f"{TEXT_ONLY_REF},{VISION_REF}"
IMAGE_BLOCK = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
}


def _info(
    model_id: str,
    *,
    images: bool,
    context_window: int | None,
) -> ProviderModelInfo:
    modalities = {ModelInputModality.TEXT}
    if images:
        modalities.add(ModelInputModality.IMAGE)
    return ProviderModelInfo(
        model_id=model_id,
        supports_thinking=None,
        input_modalities=frozenset(modalities),
        context_window_tokens=context_window,
        max_output_tokens=None,
        reasoning_capability=ReasoningCapability.UNKNOWN,
    )


def _metadata_patch(
    infos: dict[str, ProviderModelInfo],
) -> AbstractContextManager[object]:
    def model_info(
        _lease: ProviderGenerationLease, provider_id: str, model_id: str
    ) -> ProviderModelInfo | None:
        return infos.get(f"{provider_id}/{model_id}")

    return patch.object(ProviderGenerationLease, "model_info", model_info)


def test_image_request_skips_text_only_model_in_tier() -> None:
    settings = Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=True,
        auto_light_models=CANDIDATES,
        auto_standard_models=CANDIDATES,
        auto_heavy_models=CANDIDATES,
    )
    text_only = ControlledFallbackProvider(text="ok")
    vision = ControlledFallbackProvider(text="ok")
    infos = {
        TEXT_ONLY_REF: _info("text-model", images=False, context_window=None),
        VISION_REF: _info("vision-model", images=True, context_window=None),
    }
    message = {
        "role": "user",
        "content": [
            IMAGE_BLOCK,
            {"type": "text", "text": "tolong jelaskan gambar ini"},
        ],
    }
    with (
        _metadata_patch(infos),
        fallback_client(
            text_only,
            ControlledFallbackProvider(text="ok"),
            settings=settings,
            extra_providers={"groq": vision},
        ) as client,
    ):
        response = client.post("/v1/messages", json=_payload("e2e-image", [message]))

    assert response.status_code == 200, response.text
    assert text_only.stream_models == []
    assert vision.stream_models == ["vision-model"]


def test_mid_session_switch_light_to_heavy_replays_tool_use_history() -> None:
    light, heavy = _providers()
    with fallback_client(light, heavy, settings=_settings(enabled=True)) as client:
        client.post(
            "/v1/messages",
            json=_payload("e2e-switch", [_user("tolong perbaiki typo di README")]),
        )
        history = [
            _user("tolong perbaiki typo di README"),
            _tool_use(),
            _tool_result(),
            _user("debug a race condition that shows up in the worker queue"),
        ]
        response = client.post("/v1/messages", json=_payload("e2e-switch", history))

    assert response.status_code == 200, response.text
    assert light.stream_models == ["light-model"]
    assert heavy.stream_models == ["heavy-model"]
    first = heavy.requests[0]
    assert isinstance(first, MessagesRequest)
    assistant_turn = first.messages[1].content
    assert isinstance(assistant_turn, list)
    tool_use = assistant_turn[0]
    assert isinstance(tool_use, ContentBlockToolUse)
    assert tool_use.id == "t1"


def test_oversized_request_skips_small_context_model() -> None:
    small = ControlledFallbackProvider(text="ok")
    large = ControlledFallbackProvider(text="ok")
    settings = Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=True,
        auto_light_models=CANDIDATES,
        auto_standard_models=CANDIDATES,
        auto_heavy_models=CANDIDATES,
    )
    infos = {
        TEXT_ONLY_REF: _info("text-model", images=False, context_window=100),
        VISION_REF: _info("vision-model", images=False, context_window=1_000_000),
    }
    long_text = "tolong perbaiki typo di README " + "x" * 4000
    with (
        _metadata_patch(infos),
        fallback_client(
            small,
            ControlledFallbackProvider(text="ok"),
            settings=settings,
            extra_providers={"groq": large},
        ) as client,
    ):
        response = client.post(
            "/v1/messages", json=_payload("e2e-big", [_user(long_text)])
        )

    assert response.status_code == 200, response.text
    assert small.stream_models == []
    assert large.stream_models == ["vision-model"]


class ChatProviderDouble:
    """Provider that serves the Chat wire (classifier) and the Messages wire."""

    def __init__(self, *, chat_text: str, messages_text: str = "ok") -> None:
        self._chat_text = chat_text
        self._messages_text = messages_text
        self.chat_models: list[str] = []
        self.messages_models: list[str] = []

    async def stream_chat(
        self, request: ChatRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self.chat_models.append(request.model)
        output = ChatOutput(call.response_model or request.model)
        frames = (
            *output.start(),
            *output.text(self._chat_text),
            *output.finish("stop"),
        )
        yield StreamOutput(frames)

    async def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self.messages_models.append(request.model)
        for chunk in text_stream(
            self._messages_text, model=call.response_model or request.model
        ):
            yield StreamOutput((chunk,))


def _ambiguous_payload(session: str) -> dict[str, Any]:
    """Tool-less multi-message turn: ``needs_second_opinion`` is True."""
    payload = _payload(
        session,
        [
            _user("halo"),
            {"role": "assistant", "content": "hai"},
            _user("please update the widget"),
        ],
    )
    payload.pop("tools")
    return payload


def test_classifier_second_opinion_locks_the_locked_tier_to_heavy() -> None:
    light, heavy = _providers()
    classifier = ChatProviderDouble(chat_text='{"tier": "heavy", "reason": "apply"}')
    settings = Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=True,
        auto_light_models=LIGHT_REF,
        auto_standard_models=LIGHT_REF,
        auto_heavy_models=HEAVY_REF,
        auto_llm_classifier_enabled=True,
        auto_llm_classifier_model=CLASSIFIER_REF,
    )
    with fallback_client(
        light,
        heavy,
        settings=settings,
        extra_providers={CLASSIFIER_PROVIDER: classifier},
    ) as client:
        response = client.post("/v1/messages", json=_ambiguous_payload("e2e-llm"))

    assert response.status_code == 200, response.text
    assert len(classifier.chat_models) == 1
    assert heavy.stream_models == ["heavy-model"]
    assert light.stream_models == []
