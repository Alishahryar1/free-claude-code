"""Request construction for native GenerateContent, without a Chat intermediate."""

from collections.abc import Mapping
from copy import deepcopy

from ..anthropic.image_sources import portable_anthropic_image_url
from ..anthropic.models import MessagesRequest
from ..anthropic.request_serialization import (
    dump_messages_request,
    is_noop_context_management,
)
from ..chat_completions.request import (
    ChatRequest,
    content_parts,
    function_calls,
    tool_arguments,
    translated_body,
    validate_message_fields,
)
from ..history_replay import (
    decode_replay,
    is_replay,
    protected_reasoning,
    readable_reasoning,
    resolve_messages_replay,
)
from ..json_types import (
    JsonObject,
    JsonValue,
    json_array,
    json_object,
    json_object_or_empty,
    json_objects,
    json_objects_or_empty,
    json_text,
)
from ..openai_request_hints import OPENAI_REQUEST_HINTS
from ..openai_responses import OpenAIResponsesRequest
from ..reasoning import ReasoningControl, ReasoningEffort, ReasoningPolicy
from .errors import GeminiConversionError
from .models import GeminiRequest, InlineData, ThinkingConfig
from .web_search_replay import restore_web_search_history


def _image(url: str) -> JsonObject:
    if not url.startswith("data:") or ";base64," not in url:
        raise GeminiConversionError("Native Gemini requires inline base64 images")
    media, data = url[5:].split(";base64,", 1)
    image = InlineData.model_validate({"mimeType": media, "data": data})
    return {"inlineData": image.model_dump(by_alias=True)}


def _text_parts(value: JsonValue, *, responses: bool = False) -> list[JsonObject]:
    parts: list[JsonObject] = []
    for part in content_parts(value):
        kind = part.get("type")
        if kind in ("text", "input_text", "output_text"):
            if not isinstance(part.get("text"), str):
                raise GeminiConversionError("Text content requires a string")
            parts.append({"text": part["text"]})
        elif kind in ("image_url", "input_image"):
            image = part.get("image_url")
            url = (
                image
                if responses
                else image.get("url")
                if isinstance(image, dict)
                else None
            )
            detail = (
                part.get("detail")
                if responses
                else image.get("detail")
                if isinstance(image, dict)
                else None
            )
            if detail not in (None, "auto"):
                raise GeminiConversionError(
                    "Native Gemini cannot represent image detail"
                )
            if not isinstance(url, str):
                raise GeminiConversionError("Image requires a data URL")
            parts.append(_image(url))
        else:
            raise GeminiConversionError(
                f"Native Gemini cannot represent content {kind!r}"
            )
    return parts


def _append(contents: list[JsonObject], role: str, parts: list[JsonObject]) -> None:
    if len(parts) == 0:
        return
    if len(contents) > 0 and contents[-1]["role"] == role:
        json_array(contents[-1]["parts"]).extend(parts)
    else:
        contents.append({"role": role, "parts": parts})


def _reasoning(item: Mapping[str, JsonValue]) -> list[JsonObject]:
    carrier = item.get("encrypted_content")
    if not bool(carrier):
        carrier = item.get("signature")
    if not bool(carrier):
        carrier = item.get("data")
    if bool(carrier):
        if not is_replay(carrier):
            # Foreign provider native state is never a Google thought signature.
            raise GeminiConversionError(
                "Native Gemini cannot replay another provider's protected reasoning"
            )
        record = decode_replay(carrier)
        if not protected_reasoning(record.native):
            return [
                {"text": text, "thought": True}
                for text, _ in readable_reasoning(record.native)
            ]
        return [{"thoughtSignature": carrier}]
    return [{"text": text, "thought": True} for text, _ in readable_reasoning(item)]


def apply_reasoning(
    body: JsonObject, policy: ReasoningPolicy, *, native: bool = False
) -> None:
    config = json_object(body.setdefault("generationConfig", {}))
    if native and policy == ReasoningPolicy.provider_default():
        return
    thinking = json_object(config.setdefault("thinkingConfig", {}))
    if (
        native
        and policy.control is not ReasoningControl.OFF
        and policy == ThinkingConfig.model_validate(thinking).policy()
    ):
        return
    # Visibility is a separate native choice. Cross-protocol callers request
    # summaries whenever reasoning output is allowed.
    if not native:
        thinking["includeThoughts"] = policy.output_enabled
    if policy.control is ReasoningControl.OFF:
        _ = thinking.pop("thinkingLevel", None)
        thinking.update(thinkingBudget=0, includeThoughts=False)
    elif (budget := policy.numeric_budget_tokens) is not None:
        _ = thinking.pop("thinkingLevel", None)
        thinking["thinkingBudget"] = budget
    if "thinkingBudget" in thinking and str(body["model"]).removeprefix(
        "models/"
    ).startswith("gemma-4"):
        # Gemma 4 rejects budgets. Its thinking is only on (HIGH) or off (MINIMAL).
        del thinking["thinkingBudget"]
        thinking["thinkingLevel"] = (
            "MINIMAL"
            if policy.control is ReasoningControl.OFF
            or (
                policy.effort is ReasoningEffort.MINIMAL
                and policy.budget_tokens is None
            )
            else "HIGH"
        )


def _tool_config(choice: JsonValue, *, responses: bool = False) -> JsonObject:
    if isinstance(choice, str):
        mode = {"auto": "AUTO", "none": "NONE", "required": "ANY", "any": "ANY"}.get(
            choice
        )
        if mode is None:
            raise GeminiConversionError("Unsupported tool_choice")
        return {"functionCallingConfig": {"mode": mode}}
    if isinstance(choice, dict):
        name = (
            choice.get("name")
            if responses
            else json_object(choice.get("function", {})).get("name")
        )
        if isinstance(name, str):
            return {
                "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [name]}
            }
    raise GeminiConversionError("Unsupported tool_choice")


def _format(config: JsonObject, format_: JsonValue) -> None:
    if not isinstance(format_, dict):
        raise GeminiConversionError("Structured output format must be an object")
    kind = format_.get("type")
    if kind == "text":
        return
    if kind == "json_object":
        config["responseMimeType"] = "application/json"
    elif kind == "json_schema":
        schema_config = format_.get("json_schema", format_)
        if not isinstance(schema_config, dict) or not isinstance(
            schema := schema_config.get("schema"), dict
        ):
            raise GeminiConversionError(
                "Structured output requires a JSON schema object"
            )
        config.update(
            responseMimeType="application/json",
            responseJsonSchema=deepcopy(schema),
        )
    else:
        raise GeminiConversionError("Unsupported structured output format")


def _function_result(
    call_id: str, name: str, value: JsonValue, *, responses: bool = False
) -> JsonObject:
    parts = _text_parts(value, responses=responses)
    text = "\n".join(json_text(part["text"]) for part in parts if "text" in part)
    result: JsonObject = {"id": call_id, "name": name, "response": {"output": text}}
    images = [part for part in parts if "inlineData" in part]
    if len(images) > 0:
        result["parts"] = images
    return {"functionResponse": result}


def chat_to_gemini(
    request: ChatRequest, *, allow_pending_calls: bool = False
) -> JsonObject:
    body = translated_body(
        request,
        supported={
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "stop",
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "reasoning_effort",
            "response_format",
        },
    )
    contents: list[JsonObject] = []
    system: list[JsonObject] = []
    calls: dict[str, str] = {}
    results: dict[str, JsonObject] = {}

    def flush_results() -> None:
        if len(results) == 0:
            return
        # Signed Gemini calls can lack IDs. Restore call order before replay
        # removes the temporary Chat IDs that pair each result with its call.
        _append(contents, "user", [results[key] for key in calls if key in results])
        for key in results:
            del calls[key]
        results.clear()

    for message in json_objects(body["messages"]):
        validate_message_fields(message)
        role = json_text(message["role"])
        if role in {"system", "developer"}:
            parts = _text_parts(message.get("content"))
            if any("text" not in part for part in parts):
                raise GeminiConversionError("System instructions must contain text")
            system.extend(parts)
            continue
        if role == "tool":
            call_id = message.get("tool_call_id")
            if (
                not isinstance(call_id, str)
                or call_id not in calls
                or call_id in results
            ):
                raise GeminiConversionError("Orphaned tool response")
            results[call_id] = _function_result(
                call_id, calls[call_id], message.get("content")
            )
            continue
        flush_results()
        parts = []
        if role == "assistant":
            reasoning = {
                key: value for key, value in message.items() if key != "content"
            }
            parts.extend(_reasoning(reasoning))
            for detail in json_objects_or_empty(message.get("reasoning_details")):
                if detail.get("type") == "reasoning.encrypted":
                    parts.extend(_reasoning(detail))
                elif detail.get("type") not in (
                    "reasoning.text",
                    "reasoning.summary",
                ) or bool(detail.get("signature")):
                    raise GeminiConversionError(
                        "Unsupported protected reasoning detail"
                    )
        parts.extend(_text_parts(message.get("content")))
        if bool(message.get("refusal")):
            parts.append({"text": message["refusal"]})
        for call in function_calls(message):
            name = json_text(json_object(call["function"])["name"])
            call_id = json_text(call["id"])
            if call_id in calls:
                raise GeminiConversionError("Duplicate function call ID")
            calls[call_id] = name
            parts.append(
                {
                    "functionCall": {
                        "id": call_id,
                        "name": name,
                        "args": tool_arguments(call),
                    }
                }
            )
        _append(contents, "model" if role == "assistant" else "user", parts)
    flush_results()
    if len(calls) > 0 and not allow_pending_calls:
        raise GeminiConversionError("Unresolved tool calls in history")
    config: JsonObject = {}
    for source, target in {
        "temperature": "temperature",
        "top_p": "topP",
        "seed": "seed",
        "presence_penalty": "presencePenalty",
        "frequency_penalty": "frequencyPenalty",
    }.items():
        if body.get(source) is not None:
            config[target] = body[source]
    if (limit := request.output_token_limit) is not None:
        config["maxOutputTokens"] = limit
    if body.get("stop") is not None:
        config["stopSequences"] = (
            [body["stop"]] if isinstance(body["stop"], str) else body["stop"]
        )
    if bool(fmt := body.get("response_format")):
        _format(config, fmt)
    result: JsonObject = {
        "model": request.model,
        "contents": contents,
        "generationConfig": config,
    }
    if len(system) > 0:
        result["systemInstruction"] = {"parts": system}
    declarations = []
    for tool in json_objects_or_empty(body.get("tools")):
        if tool.get("type") != "function":
            raise GeminiConversionError("Native Gemini supports function tools only")
        function = json_object(tool["function"])
        if bool(function.get("strict")):
            raise GeminiConversionError(
                "Native Gemini cannot enforce strict function tools"
            )
        if not {"name", "description", "parameters", "strict"}.issuperset(function):
            raise GeminiConversionError("Unsupported function declaration fields")
        declarations.append(
            {
                "name": function["name"],
                "parametersJsonSchema": function.get("parameters", {"type": "object"}),
                **(
                    {"description": function["description"]}
                    if "description" in function
                    else {}
                ),
            }
        )
    if len(declarations) > 0:
        result["tools"] = [{"functionDeclarations": declarations}]
    if (choice := body.get("tool_choice")) is not None:
        result["toolConfig"] = _tool_config(choice)
    if body.get("parallel_tool_calls") is False:
        raise GeminiConversionError(
            "Native Gemini cannot enforce parallel_tool_calls=false"
        )
    return result


def messages_to_gemini(
    request: MessagesRequest, *, allow_pending_calls: bool = False
) -> JsonObject:
    body = dump_messages_request(request)
    unsupported = set(request.model_extra) if request.model_extra is not None else set()
    unsupported.update(
        key for key in ("mcp_servers", "extra_body") if bool(body.get(key))
    )
    if not is_noop_context_management(request.context_management):
        unsupported.add("context_management")
    if len(unsupported) > 0:
        raise GeminiConversionError(
            f"Native Gemini cannot represent Messages fields: {sorted(unsupported)}"
        )
    contents: list[JsonObject] = []
    system: list[JsonObject] = []
    if bool(body.get("system")):
        system = [{"text": part["text"]} for part in content_parts(body["system"])]
    calls: dict[str, str] = {}
    result_parts: list[JsonObject] | None = None
    result_order: dict[str, int] = {}
    for message in restore_web_search_history(json_objects(body["messages"])):
        role = json_text(message["role"])
        parts: list[JsonObject] = []
        if bool(message.get("reasoning_content")):
            parts.append({"text": message["reasoning_content"], "thought": True})
        for block in resolve_messages_replay(content_parts(message.get("content"))):
            if not isinstance(block, dict):
                raise GeminiConversionError("Invalid Messages content")
            kind = block.get("type")
            if kind == "text":
                parts.append({"text": block["text"]})
            elif kind == "image":
                parts.append(_image(portable_anthropic_image_url(block["source"])))
            elif kind in ("thinking", "redacted_thinking"):
                parts.extend(_reasoning(block))
            elif kind == "tool_use":
                if bool(block.get("extra_content")):
                    raise GeminiConversionError(
                        "Saved compatibility tool metadata cannot be replayed on native Gemini; start a fresh conversation"
                    )
                call_id, name = str(block["id"]), str(block["name"])
                calls[call_id] = name
                parts.append(
                    {
                        "functionCall": {
                            "id": call_id,
                            "name": name,
                            "args": block["input"],
                        }
                    }
                )
            elif kind == "tool_result":
                call_id = str(block["tool_use_id"])
                if call_id not in calls:
                    raise GeminiConversionError("Orphaned tool result")
                if len(parts) > 0:
                    raise GeminiConversionError(
                        "Tool results must precede other user content"
                    )
                if result_parts is None:
                    result_order = {
                        pending: index for index, pending in enumerate(calls)
                    }
                    result_parts = []
                    contents.append({"role": "user", "parts": result_parts})
                elif contents[-1]["parts"] is not result_parts:
                    raise GeminiConversionError(
                        "Parallel tool results must be consecutive"
                    )
                value = block.get("content")
                output_parts: list[JsonObject] = (
                    [] if isinstance(value, dict) else content_parts(value)
                )
                text = (
                    deepcopy(value)
                    if isinstance(value, dict)
                    else "\n".join(
                        json_text(part["text"])
                        for part in output_parts
                        if part.get("type") == "text"
                    )
                )
                result: JsonObject = {
                    "id": call_id,
                    "name": calls.pop(call_id),
                    "response": {
                        "error" if bool(block.get("is_error")) else "output": text
                    },
                }
                images = [
                    _image(portable_anthropic_image_url(part["source"]))
                    for part in output_parts
                    if part.get("type") == "image"
                ]
                if any(
                    part.get("type") not in ("image", "text") for part in output_parts
                ):
                    raise GeminiConversionError("Unsupported tool result content")
                if len(images) > 0:
                    result["parts"] = images
                result_parts.append({"functionResponse": result})
            else:
                raise GeminiConversionError(f"Unsupported Messages content {kind!r}")
        if result_parts is not None:
            result_parts.sort(
                key=lambda part: result_order[
                    json_text(json_object(part["functionResponse"])["id"])
                ]
            )
        if len(parts) > 0:
            if role == "user" and len(calls) > 0:
                raise GeminiConversionError(
                    "Unresolved tool calls before user follow-up"
                )
            # A tool result and a later user prompt are distinct Gemini turns.
            contents.append(
                {"role": "model" if role == "assistant" else "user", "parts": parts}
            )
        if len(calls) == 0:
            result_parts = None
    if len(calls) > 0 and not allow_pending_calls:
        raise GeminiConversionError("Unresolved tool calls in history")
    config: JsonObject = {}
    for source, target in {
        "max_tokens": "maxOutputTokens",
        "temperature": "temperature",
        "top_p": "topP",
        "top_k": "topK",
        "stop_sequences": "stopSequences",
    }.items():
        if body.get(source) is not None:
            config[target] = body[source]
    output = json_object_or_empty(body.get("output_config"))
    if not {"effort", "format"}.issuperset(output):
        raise GeminiConversionError("Unsupported Messages output_config")
    if bool(fmt := output.get("format")):
        _format(config, fmt)
    result: JsonObject = {
        "model": request.model,
        "contents": contents,
        "generationConfig": config,
    }
    if len(system) > 0:
        result["systemInstruction"] = {"parts": system}
    if bool(body.get("tools")):
        declarations = []
        for tool in json_objects(body["tools"]):
            if bool(tool.get("strict")):
                raise GeminiConversionError(
                    "Native Gemini cannot enforce strict function tools"
                )
            if tool.get("type") not in (None, "custom"):
                raise GeminiConversionError(
                    "Native Gemini cannot execute provider-hosted tools"
                )
            declarations.append(
                {
                    "name": tool["name"],
                    "parametersJsonSchema": tool.get(
                        "input_schema", {"type": "object"}
                    ),
                    **(
                        {"description": tool["description"]}
                        if bool(tool.get("description"))
                        else {}
                    ),
                }
            )
        result["tools"] = [{"functionDeclarations": declarations}]
    if bool(body.get("tools")) and bool(body.get("tool_choice")):
        choice = json_object(body["tool_choice"])
        if bool(choice.get("disable_parallel_tool_use")):
            raise GeminiConversionError(
                "Native Gemini cannot enforce disable_parallel_tool_use"
            )
        result["toolConfig"] = _tool_config(
            choice if choice.get("type") == "tool" else choice["type"], responses=True
        )
    return result


def responses_to_gemini(
    request: OpenAIResponsesRequest, *, allow_pending_calls: bool = False
) -> JsonObject:
    body: JsonObject = request.model_dump(mode="json", exclude_none=True)
    supported = {
        "model",
        "input",
        "instructions",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "stream",
        "temperature",
        "top_p",
        "max_output_tokens",
        "reasoning",
        "store",
        "include",
        "text",
        "metadata",
    }
    if len(unsupported := set(body) - supported - OPENAI_REQUEST_HINTS) > 0:
        raise GeminiConversionError(
            f"Native Gemini cannot represent Responses fields: {sorted(unsupported)}"
        )
    if bool(body.get("store")) or body.get("parallel_tool_calls") is False:
        raise GeminiConversionError(
            "Native Gemini cannot enforce storage or serial tool controls"
        )
    value = body.get("input")
    items = (
        [{"role": "user", "content": value}]
        if isinstance(value, str)
        else value
        if isinstance(value, list)
        else [value]
    )
    contents: list[JsonObject] = []
    system: list[JsonObject] = (
        [{"text": body["instructions"]}] if bool(body.get("instructions")) else []
    )
    calls: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            raise GeminiConversionError("Responses input requires messages or items")
        kind = item.get("type", "message")
        if kind == "message":
            role = item.get("role", "user")
            parts = _text_parts(item.get("content"), responses=True)
            if role in ("system", "developer"):
                if any("text" not in part for part in parts):
                    raise GeminiConversionError("System instructions must be text")
                system.extend(parts)
            elif role in ("assistant", "user"):
                _append(contents, "model" if role == "assistant" else "user", parts)
            else:
                raise GeminiConversionError("Unsupported Responses role")
        elif kind == "reasoning":
            _append(contents, "model", _reasoning(item))
        elif kind == "function_call":
            if bool(item.get("extra_content")):
                raise GeminiConversionError(
                    "Saved compatibility tool metadata cannot be replayed on native Gemini; start a fresh conversation"
                )
            if any(
                not isinstance(item.get(key), str) or not bool(item[key])
                for key in ("call_id", "name", "arguments")
            ):
                raise GeminiConversionError(
                    "Function calls require an ID, name, and arguments"
                )
            call_id, name = json_text(item["call_id"]), json_text(item["name"])
            calls[call_id] = name
            args = tool_arguments({"function": {"arguments": item["arguments"]}})
            _append(
                contents,
                "model",
                [{"functionCall": {"id": call_id, "name": name, "args": args}}],
            )
        elif kind == "function_call_output":
            if not isinstance(item.get("call_id"), str) or item["call_id"] == "":
                raise GeminiConversionError("Function output requires a call ID")
            call_id = item["call_id"]
            if call_id not in calls:
                raise GeminiConversionError("Orphaned function_call_output")
            _append(
                contents,
                "user",
                [
                    _function_result(
                        call_id, calls.pop(call_id), item.get("output"), responses=True
                    )
                ],
            )
        else:
            raise GeminiConversionError(f"Unsupported Responses input item {kind!r}")
    if len(calls) > 0 and not allow_pending_calls:
        raise GeminiConversionError("Unresolved function calls in history")
    config: JsonObject = {}
    for source, target in {
        "temperature": "temperature",
        "top_p": "topP",
        "max_output_tokens": "maxOutputTokens",
    }.items():
        if body.get(source) is not None:
            config[target] = body[source]
    if (text := body.get("text")) is not None:
        if not isinstance(text, dict) or not {"format"}.issuperset(text):
            raise GeminiConversionError(
                "Native Gemini cannot represent Responses text controls"
            )
        if (fmt := text.get("format")) is not None:
            _format(config, fmt)
    result: JsonObject = {
        "model": request.model,
        "contents": contents,
        "generationConfig": config,
    }
    if len(system) > 0:
        result["systemInstruction"] = {"parts": system}
    declarations = []
    for tool in json_objects_or_empty(body.get("tools")):
        if tool.get("type") != "function":
            raise GeminiConversionError("Native Gemini supports function tools only")
        if bool(tool.get("strict")):
            raise GeminiConversionError(
                "Native Gemini cannot enforce strict function tools"
            )
        if not isinstance(tool.get("name"), str) or tool["name"] == "":
            raise GeminiConversionError("Function declarations require a name")
        if not {"type", "name", "description", "parameters", "strict"}.issuperset(tool):
            raise GeminiConversionError("Unsupported function declaration fields")
        declarations.append(
            {
                "name": tool["name"],
                "parametersJsonSchema": tool.get("parameters", {"type": "object"}),
                **(
                    {"description": tool["description"]}
                    if bool(tool.get("description"))
                    else {}
                ),
            }
        )
    if len(declarations) > 0:
        result["tools"] = [{"functionDeclarations": declarations}]
    if (choice := body.get("tool_choice")) is not None:
        result["toolConfig"] = _tool_config(choice, responses=True)
    return result


def native_gemini_body(request: GeminiRequest) -> JsonObject:
    body: JsonObject = request.model_dump(
        mode="json", by_alias=True, exclude_unset=True
    )
    return body
