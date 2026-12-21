import pytest
from pydantic import BaseModel, ValidationError
from pydantic.json_schema import JsonSchemaMode

from free_claude_code.core.anthropic.conversion import (
    OpenAIConversionError,
    build_base_request_body,
)
from free_claude_code.core.anthropic.models import (
    ContentBlockDocument,
    ContentBlockWebFetchToolResult,
    Message,
    MessagesRequest,
    TokenCountRequest,
    Tool,
)
from free_claude_code.core.json_types import JsonObject
from tests.wire_payload import object_payload


def test_messages_request_parses_without_model_mapping_side_effects() -> None:
    request = MessagesRequest(
        model="claude-3-opus",
        max_tokens=100,
        messages=[Message(role="user", content="hello")],
    )

    assert request.model == "claude-3-opus"
    assert request.stream is False


@pytest.mark.parametrize("fields", [{}, {"tools": None}, {"tools": []}])
def test_reading_listed_tools_preserves_wire_presence(fields: JsonObject) -> None:
    body: JsonObject = {"model": "m", "messages": [], **fields}
    request = MessagesRequest.model_validate(body)
    assert list(request.listed_tools) == []
    assert request.model_dump(exclude_unset=True) == body


def test_messages_request_rejects_null_stream() -> None:
    with pytest.raises(ValidationError):
        _ = MessagesRequest.model_validate(
            {
                "model": "claude-3-opus",
                "max_tokens": 100,
                "messages": [{"role": "user", "content": "hello"}],
                "stream": None,
            }
        )


@pytest.mark.parametrize("model", [MessagesRequest, TokenCountRequest])
@pytest.mark.parametrize("position", [0, 1])
def test_system_role_messages_are_rejected(
    model: type[BaseModel], position: int
) -> None:
    messages = [{"role": "user", "content": "hello"}]
    messages.insert(position, {"role": "system", "content": "message system"})

    with pytest.raises(ValidationError):
        _ = model.model_validate(
            {"model": "claude-3-opus", "max_tokens": 100, "messages": messages}
        )


def test_messages_request_preserves_system_block_metadata() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "claude-3-opus",
            "max_tokens": 100,
            "system": [
                {
                    "type": "text",
                    "text": "existing system",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": "hello"}],
        }
    )

    assert isinstance(request.system, list)
    assert [block.text for block in request.system] == ["existing system"]
    assert request.system[0].model_dump()["cache_control"] == {"type": "ephemeral"}


def test_messages_request_ignores_internal_routing_fields_when_supplied() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "target-model",
            "original_model": "claude-3-opus",
            "resolved_provider_model": "nvidia_nim/target-model",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hello"}],
        }
    )

    assert request.model == "target-model"
    assert "original_model" not in request.model_dump()
    assert "resolved_provider_model" not in request.model_dump()


def test_token_count_request_parses_without_model_mapping_side_effects() -> None:
    request = TokenCountRequest(
        model="claude-3-sonnet", messages=[Message(role="user", content="hello")]
    )

    assert request.model == "claude-3-sonnet"


def test_messages_request_preserves_thinking_signature() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "claude-3-opus",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "signed thought",
                            "signature": "sig_123",
                        }
                    ],
                }
            ],
        }
    )

    dumped = request.model_dump(exclude_none=True)

    assert dumped["messages"][0]["content"][0]["signature"] == "sig_123"


def test_messages_request_preserves_native_thinking_budget() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "claude-3-opus",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "think hard"}],
            "thinking": {"type": "enabled", "budget_tokens": 4096},
        }
    )

    dumped = request.model_dump(exclude_none=True)

    assert dumped["thinking"]["type"] == "enabled"
    assert dumped["thinking"]["budget_tokens"] == 4096


def test_messages_request_accepts_adaptive_thinking_type() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "claude-3-opus",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hello"}],
            "thinking": {"type": "adaptive"},
        }
    )

    dumped = request.model_dump(exclude_none=True)

    assert dumped["thinking"]["type"] == "adaptive"


def test_messages_request_accepts_anthropic_server_tool_without_input_schema() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "claude-opus-4-7",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "search"}],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        }
    )

    dumped = request.model_dump(exclude_none=True)

    assert dumped["tools"] == [{"name": "web_search", "type": "web_search_20250305"}]


def test_messages_request_accepts_redacted_thinking_blocks() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "claude-3-opus",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "redacted_thinking", "data": "opaque"}],
                }
            ],
        }
    )

    dumped = request.model_dump(exclude_none=True)

    assert dumped["messages"][0]["content"][0] == {
        "type": "redacted_thinking",
        "data": "opaque",
    }


def test_document_and_web_fetch_blocks_preserve_protocol_extensions() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "model",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "document",
                            "source": {"type": "base64", "data": "encoded"},
                            "cache_control": {"type": "ephemeral"},
                        },
                        {
                            "type": "web_fetch_tool_result",
                            "tool_use_id": "srvtoolu_1",
                            "content": {"url": "https://example.com"},
                            "provider_extension": True,
                        },
                    ],
                }
            ],
        }
    )

    content = request.messages[0].content
    assert isinstance(content, list)
    assert isinstance(content[0], ContentBlockDocument)
    assert content[0].model_dump()["cache_control"] == {"type": "ephemeral"}
    assert isinstance(content[1], ContentBlockWebFetchToolResult)
    assert content[1].model_dump()["provider_extension"] is True


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_tool_schema_can_be_generated_on_its_own(mode: JsonSchemaMode) -> None:
    schema: JsonObject = Tool.model_json_schema(mode=mode)
    assert "input_schema" in object_payload(schema["properties"])


def test_content_block_descriptions_remain_in_the_public_schema() -> None:
    schema: JsonObject = MessagesRequest.model_json_schema()
    definitions = object_payload(schema["$defs"])

    assert object_payload(definitions["ContentBlockDocument"])["description"] == (
        "Anthropic document block (e.g. PDF files via the Files API)."
    )
    assert object_payload(definitions["ContentBlockServerToolUse"])["description"] == (
        "Anthropic server-side tool invocation (e.g. ``web_search``, ``web_fetch``)."
    )


def test_messages_request_dump_preserves_public_defaults_and_excludes_internal_fields() -> (
    None
):
    request = MessagesRequest.model_validate(
        {
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking": {"type": "adaptive"},
            "original_model": "original",
            "resolved_provider_model": "provider/model",
            "betas": ["feature-beta"],
            "client_extension": {"enabled": True},
        }
    )

    dumped = request.model_dump(exclude_none=True)

    assert dumped == {
        "model": "model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
        "thinking": {"enabled": True, "type": "adaptive"},
        "client_extension": {"enabled": True},
    }


def test_token_count_request_accepts_extras_but_excludes_internal_fields() -> None:
    request = TokenCountRequest.model_validate(
        {
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "original_model": "original",
            "resolved_provider_model": "provider/model",
            "betas": ["feature-beta"],
            "client_extension": "accepted",
        }
    )

    assert request.model_extra == {"client_extension": "accepted"}
    assert request.model_dump(exclude_none=True) == {
        "model": "model",
        "messages": [{"role": "user", "content": "hello"}],
        "client_extension": "accepted",
    }


def test_openai_conversion_rejects_unknown_top_level_anthropic_extensions() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "client_extension": True,
        }
    )

    with pytest.raises(OpenAIConversionError, match="client_extension"):
        _ = build_base_request_body(request)


# Each property adds two objects. 49 still fits the JSON serializer's depth limit.
@pytest.mark.parametrize(("depth", "mode"), [(150, "python"), (49, "json")])
def test_nested_request_objects_survive_validation_and_dumping(
    depth: int, mode: str
) -> None:
    schema: JsonObject = {"type": "object"}
    for _ in range(depth):
        schema = {"type": "object", "properties": {"child": schema}}

    body: JsonObject = {
        "model": "m",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"name": "nested", "input_schema": schema}],
        "metadata": schema,
        "extra_body": schema,
    }
    request = MessagesRequest.model_validate(body)

    assert request.listed_tools[0].input_schema == schema
    assert request.model_dump(mode=mode, exclude_unset=True) == body
