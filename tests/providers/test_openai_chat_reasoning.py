from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.providers.openai_chat.reasoning import (
    ChatTemplateReasoning,
    LlamaCppReasoning,
    ModelPrefixReasoning,
    NamedEffortReasoning,
    ReasoningObject,
    SplitReasoningOutput,
    ThinkingObjectReasoning,
)

_EFFORTS = (
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.HIGH, "high"),
)


def test_named_effort_encoder_translates_only_documented_values() -> None:
    body: JsonObject = {}
    encoder = NamedEffortReasoning(
        _EFFORTS,
        disabled_value="none",
        enabled_value="high",
    )

    encoder.encode(body, ReasoningPolicy.on(effort=ReasoningEffort.HIGH))

    assert body == {"reasoning_effort": "high"}


def test_named_effort_encoder_uses_exact_budget_only_with_budget_field() -> None:
    unsupported_body: JsonObject = {}
    supported_body: JsonObject = {}
    policy = ReasoningPolicy.on(budget_tokens=2048)

    NamedEffortReasoning(_EFFORTS, enabled_value="high").encode(
        unsupported_body, policy
    )
    NamedEffortReasoning(
        _EFFORTS,
        enabled_value="high",
        budget_field="reasoning_tokens",
    ).encode(supported_body, policy)

    assert unsupported_body == {"reasoning_effort": "high"}
    assert supported_body == {"reasoning_tokens": 2048}


def test_reasoning_object_keeps_effort_budget_and_disable_shapes_exclusive() -> None:
    effort_body: JsonObject = {}
    budget_body: JsonObject = {}
    off_body: JsonObject = {}
    encoder = ReasoningObject(_EFFORTS)

    encoder.encode(
        effort_body,
        ReasoningPolicy.on(effort=ReasoningEffort.HIGH),
    )
    encoder.encode(budget_body, ReasoningPolicy.on(budget_tokens=512))
    encoder.encode(off_body, ReasoningPolicy.off())

    assert effort_body == {"extra_body": {"reasoning": {"effort": "high"}}}
    assert budget_body == {"extra_body": {"reasoning": {"max_tokens": 512}}}
    assert off_body == {"extra_body": {"reasoning": {"enabled": False}}}


def test_thinking_object_leaves_provider_default_unmodified() -> None:
    body: JsonObject = {}
    encoder = ThinkingObjectReasoning(
        enabled={"type": "enabled"},
        disabled={"type": "disabled"},
    )

    encoder.encode(body, ReasoningPolicy.provider_default())

    assert body == {}


def test_chat_template_encoder_maps_named_effort_to_boolean_capability() -> None:
    body: JsonObject = {}

    ChatTemplateReasoning().encode(
        body,
        ReasoningPolicy(
            effort=ReasoningEffort.MEDIUM,
        ),
    )

    assert body == {"extra_body": {"chat_template_kwargs": {"thinking": True}}}


def test_llamacpp_encoder_maps_effort_preserves_exact_budget_and_disables() -> None:
    effort_body: JsonObject = {}
    budget_body: JsonObject = {}
    off_body: JsonObject = {}
    encoder = LlamaCppReasoning()

    encoder.encode(effort_body, ReasoningPolicy.on(effort=ReasoningEffort.HIGH))
    encoder.encode(budget_body, ReasoningPolicy.on(budget_tokens=256))
    encoder.encode(off_body, ReasoningPolicy.off())

    assert effort_body == {"extra_body": {"thinking_budget_tokens": 2048}}
    assert budget_body == {"extra_body": {"thinking_budget_tokens": 256}}
    assert off_body == {"extra_body": {"thinking_budget_tokens": 0}}


def test_split_reasoning_output_does_not_invent_compute_control() -> None:
    body: JsonObject = {}

    SplitReasoningOutput().encode(body, ReasoningPolicy.off())

    assert body == {"extra_body": {"reasoning_split": True}}


def test_named_effort_without_disabled_value_clears_existing_field_on_off() -> None:
    stale_high: JsonObject = {"model": "vendor/model", "reasoning_effort": "high"}
    client_none: JsonObject = {"model": "vendor/model", "reasoning_effort": "none"}
    extra_disabled: JsonObject = {
        "model": "vendor/model",
        "extra_body": {"enable_thinking": False},
    }

    NamedEffortReasoning(_EFFORTS, enabled_value="high").encode(
        stale_high, ReasoningPolicy.off()
    )
    NamedEffortReasoning(_EFFORTS, enabled_value="high").encode(
        client_none, ReasoningPolicy.off()
    )
    NamedEffortReasoning(
        (),
        enabled_value=True,
        field="enable_thinking",
        use_extra_body=True,
    ).encode(extra_disabled, ReasoningPolicy.off())

    assert stale_high == {"model": "vendor/model"}
    assert client_none == {"model": "vendor/model"}
    assert extra_disabled == {"model": "vendor/model"}


def test_named_effort_preserves_client_disabled_value_only_when_opted_in() -> None:
    body: JsonObject = {"model": "vendor/model", "reasoning_effort": "none"}
    stale_body: JsonObject = {"model": "vendor/model", "reasoning_effort": "high"}
    extra_disabled_body: JsonObject = {
        "model": "vendor/model",
        "extra_body": {"enable_thinking": False},
    }
    extra_stale_body: JsonObject = {
        "model": "vendor/model",
        "extra_body": {"enable_thinking": True},
    }

    encoder = NamedEffortReasoning(
        _EFFORTS, enabled_value="high", preserve_client_disabled=True
    )
    encoder.encode(body, ReasoningPolicy.off())
    encoder.encode(stale_body, ReasoningPolicy.off())
    extra_encoder = NamedEffortReasoning(
        (),
        enabled_value=True,
        field="enable_thinking",
        use_extra_body=True,
        preserve_client_disabled=True,
    )
    extra_encoder.encode(extra_disabled_body, ReasoningPolicy.off())
    extra_encoder.encode(extra_stale_body, ReasoningPolicy.off())

    assert body == {"model": "vendor/model", "reasoning_effort": "none"}
    assert stale_body == {"model": "vendor/model"}
    assert extra_disabled_body == {
        "model": "vendor/model",
        "extra_body": {"enable_thinking": False},
    }
    assert extra_stale_body == {"model": "vendor/model"}


def test_model_prefix_reasoning_routes_encoding_and_off_field_by_prefix() -> None:
    encoder = ModelPrefixReasoning(
        routes=(
            (
                ("deepseek/", "qwen/"),
                NamedEffortReasoning(
                    _EFFORTS,
                    disabled_value="none",
                    enabled_value="high",
                ),
            ),
        ),
        default=NamedEffortReasoning(_EFFORTS, enabled_value="high"),
    )

    assert encoder.off_field is None
    assert encoder.off_field_for_model("DeepSeek/v4") == ("reasoning_effort",)
    assert encoder.off_field_for_model("qwen/qwen4") == ("reasoning_effort",)
    assert encoder.off_field_for_model("zai-org/glm-5.3") is None
    assert encoder.off_field_for_model(None) is None

    deepseek_body: JsonObject = {"model": "DeepSeek/v4"}
    glm_high_body: JsonObject = {"model": "zai-org/glm-5.3", "reasoning_effort": "high"}
    glm_none_body: JsonObject = {"model": "zai-org/glm-5.3", "reasoning_effort": "none"}
    encoder.encode(deepseek_body, ReasoningPolicy.off())
    encoder.encode(glm_high_body, ReasoningPolicy.off())
    encoder.encode(glm_none_body, ReasoningPolicy.off())

    assert deepseek_body == {"model": "DeepSeek/v4", "reasoning_effort": "none"}
    assert glm_high_body == {"model": "zai-org/glm-5.3"}
    assert glm_none_body == {"model": "zai-org/glm-5.3"}
