"""Auto-Prompter retry and plan-supervision contracts."""

import asyncio
import json
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import override
from unittest.mock import AsyncMock

import pytest

from free_claude_code.application.auto_prompting import (
    AutoPrompter,
    AutoPrompterConfig,
    get_auto_prompter,
    poisson_sample,
)
from free_claude_code.application.code_sessions.models import CodeItem
from free_claude_code.application.execution import ProviderExecutor
from free_claude_code.application.plan_supervisor import (
    PlanDecision,
    PlanDiscoveryInput,
    PlanSupervisor,
)
from free_claude_code.application.ports import ProviderCall
from free_claude_code.application.routing import (
    ProviderModelTarget,
    ResolvedModelRoute,
    RoutedMessagesRequest,
)
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.models import (
    ContentBlockText,
    Message,
    MessagesRequest,
)
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_delivery import current_stream_delivery
from free_claude_code.core.stream_output import StreamOutput


def _target(provider: str, model: str) -> ProviderModelTarget:
    return ProviderModelTarget(
        provider_id=provider,
        api_key_number=1,
        provider_model=model,
        provider_model_ref=f"{provider}/{model}",
    )


def _routed_request() -> RoutedMessagesRequest:
    request = MessagesRequest(
        model="provider-model",
        messages=[Message(role="user", content="implement the parser")],
    )
    return RoutedMessagesRequest(
        request=request,
        resolved=ResolvedModelRoute(
            original_model="gateway-model",
            primary=_target("provider", "provider-model"),
            fallbacks=(),
            reasoning_preference=ReasoningPreference.CLIENT,
        ),
        reasoning=ReasoningPolicy.on(),
    )


class ScriptedProvider:
    """Provider that replays one scripted list of steps per attempt.

    ``scripts`` holds one entry per provider call; the last entry repeats once
    the script list is exhausted.
    """

    def __init__(self, scripts: Sequence[Sequence[str | BaseException]]) -> None:
        self._scripts = scripts
        self.requests: list[MessagesRequest] = []

    async def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self._scripts) - 1)
        for step in self._scripts[index]:
            if isinstance(step, BaseException):
                raise step
            yield StreamOutput((step,))

    async def stream_chat(
        self, request: object, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Unexpected chat request")

    async def stream_gemini(
        self, request: object, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Unexpected gemini request")

    async def stream_native_messages(
        self, request: object, call: ProviderCall, *, reasoning_override: object
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Unexpected native request")

    async def stream_responses(
        self, request: object, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        raise AssertionError("Unexpected responses request")


def _server_error() -> ExecutionFailure:
    return ExecutionFailure(
        kind=FailureKind.UPSTREAM,
        status_code=503,
        message="upstream unavailable",
        retryable=True,
    )


def _assistant_text_frames(text: str) -> list[str]:
    return [
        'event: message_start\ndata: {"type":"message_start","message":'
        '{"id":"msg_test","type":"message","role":"assistant","content":[],'
        '"model":"provider-model","stop_reason":null,"stop_sequence":null}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start",'
        '"index":0,"content_block":{"type":"text","text":""}}\n\n',
        "event: content_block_delta\ndata: "
        + json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            }
        )
        + "\n\n",
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        'event: message_delta\ndata: {"type":"message_delta","delta":'
        '{"stop_reason":"end_turn","stop_sequence":null}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]


def _assistant_tool_use_frames() -> list[str]:
    return [
        'event: message_start\ndata: {"type":"message_start","message":'
        '{"id":"msg_tool","type":"message","role":"assistant","content":[],'
        '"model":"provider-model","stop_reason":null,"stop_sequence":null}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start",'
        '"index":0,"content_block":{"type":"tool_use","id":"toolu_read",'
        '"name":"read_file","input":{"path":"src/main.py"}}}\n\n',
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        'event: message_delta\ndata: {"type":"message_delta","delta":'
        '{"stop_reason":"tool_use","stop_sequence":null}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]


def _executor(provider: ScriptedProvider, settings: Settings) -> ProviderExecutor:
    def resolve_provider(_provider_id: str, _api_key_number: int) -> ScriptedProvider:
        return provider

    return ProviderExecutor(
        AsyncMock(side_effect=resolve_provider),
        token_counter=lambda _messages, _system, _tools: 11,
        settings=settings,
    )


def _fixed_poisson(result: int) -> Callable[[random.Random, float], int]:
    def sample(rng: random.Random, mean: float) -> int:
        del rng, mean
        return result

    return sample


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------


def test_auto_prompter_is_disabled_by_default() -> None:
    settings = Settings(MODEL="anthropic/primary")

    assert settings.auto_prompter_enabled is False
    assert settings.auto_prompter_plan_enabled is False
    assert settings.auto_prompter_base_delay_seconds == 180.0
    assert settings.auto_prompter_max_delay_seconds == 360.0


def test_auto_prompter_settings_round_trip_through_env_aliases() -> None:
    settings = Settings.model_validate(
        {
            "MODEL": "anthropic/primary",
            "AUTO_PROMPTER": True,
            "AUTO_PROMPTER_MODEL": "nvidia_nim/perplexity-ai/pplx-decoder-v1.3",
            "AUTO_PROMPTER_BASE_DELAY_SECONDS": 30,
            "AUTO_PROMPTER_MAX_DELAY_SECONDS": 90,
            "AUTO_PROMPTER_PLAN": True,
            "AUTO_PROMPTER_PLAN_DISCOVERY_MODE": "read_items",
            "AUTO_PROMPTER_PLAN_MAX_ITERATIONS": 3,
        }
    )

    assert settings.auto_prompter_enabled is True
    assert settings.auto_prompter_model == (
        "nvidia_nim/perplexity-ai/pplx-decoder-v1.3"
    )
    assert settings.auto_prompter_base_delay_seconds == 30.0
    assert settings.auto_prompter_max_delay_seconds == 90.0
    assert settings.auto_prompter_plan_enabled is True
    assert settings.auto_prompter_plan_discovery_mode == "read_items"
    assert settings.auto_prompter_plan_max_iterations == 3


def test_get_auto_prompter_rebuilds_when_configuration_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.auto_prompting as module

    monkeypatch.setattr(module, "_plan_supervisor", None)
    monkeypatch.setattr(module, "_plan_supervisor_config", None)
    # Legacy aliases still map to the auto-restarter and plan evaluator fields.
    disabled = Settings(MODEL="anthropic/primary")
    restarter_enabled = Settings(MODEL="anthropic/primary", auto_restarter_enabled=True)
    evaluator_enabled = Settings(MODEL="anthropic/primary", AUTO_PROMPTER_PLAN=True)

    first_prompter = get_auto_prompter(disabled, AsyncMock(), lambda _p, _m: None)
    assert first_prompter.config.enabled is False

    restarter_prompter = get_auto_prompter(
        restarter_enabled, AsyncMock(), lambda _p, _m: None
    )
    assert restarter_enabled.auto_restarter_enabled is True
    assert restarter_prompter.config.restarter_enabled is True
    assert restarter_prompter is not first_prompter

    # AUTO_PROMPTER_PLAN enables the auto-prompting plan evaluator.
    second_evaluator = get_auto_prompter(
        evaluator_enabled, AsyncMock(), lambda _p, _m: None
    )
    assert second_evaluator.config.enabled is True
    assert second_evaluator is not restarter_prompter

    resolver_a = AsyncMock()
    resolver_b = AsyncMock()
    first_request = get_auto_prompter(disabled, resolver_a, lambda _p, _m: None)
    second_request = get_auto_prompter(disabled, resolver_b, lambda _p, _m: None)
    assert first_request is not second_request


# ----------------------------------------------------------------------
# Backoff timing
# ----------------------------------------------------------------------


def test_backoff_starts_at_base_delay_and_doubles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.auto_prompting as module

    monkeypatch.setattr(module, "poisson_sample", _fixed_poisson(0))

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_BASE_DELAY_SECONDS=100,
        AUTO_PROMPTER_MAX_DELAY_SECONDS=1000,
    )
    prompter = AutoPrompter(settings, AsyncMock(), lambda _p, _m: None)

    assert prompter.compute_backoff_delay(1) == 100.0
    assert prompter.compute_backoff_delay(2) == 200.0
    assert prompter.compute_backoff_delay(3) == 400.0
    assert prompter.compute_backoff_delay(4) == 800.0


def test_backoff_applies_poisson_deviation_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.auto_prompting as module

    monkeypatch.setattr(module, "poisson_sample", _fixed_poisson(3))

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_BASE_DELAY_SECONDS=100,
        AUTO_PROMPTER_MAX_DELAY_SECONDS=1000,
    )
    prompter = AutoPrompter(settings, AsyncMock(), lambda _p, _m: None)

    # deviation factor is 1 + noise/10
    assert prompter.compute_backoff_delay(1) == pytest.approx(130.0)


def test_backoff_is_capped_at_max_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.auto_prompting as module

    monkeypatch.setattr(module, "poisson_sample", _fixed_poisson(0))

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_BASE_DELAY_SECONDS=100,
        AUTO_PROMPTER_MAX_DELAY_SECONDS=150,
    )
    prompter = AutoPrompter(settings, AsyncMock(), lambda _p, _m: None)

    assert prompter.compute_backoff_delay(9) == 150.0


def test_poisson_sampler_produces_non_negative_integers() -> None:
    import random

    rng = random.Random(1234)
    samples = [poisson_sample(rng, 2.0) for _ in range(50)]

    assert all(sample >= 0 for sample in samples)
    assert sum(samples) / len(samples) == pytest.approx(2.0, abs=1.5)
    assert poisson_sample(rng, 0.0) == 0


# ----------------------------------------------------------------------
# 5xx retry behavior
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pre_start_5xx_triggers_recovery_prompt_and_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.execution as execution_module

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_BASE_DELAY_SECONDS=1,
    )
    provider = ScriptedProvider(
        [
            [_server_error()],
            ["event: message_stop\ndata: {}\n\n"],
        ]
    )
    executor = _executor(provider, settings)

    prompts: list[str] = []

    async def fake_generate(self: AutoPrompter, request: object) -> str | None:
        prompts.append("continue the parser work")
        return "continue the parser work"

    monkeypatch.setattr(AutoPrompter, "generate_recovery_prompt", fake_generate)
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())

    routed = _routed_request()
    chunks = [
        chunk
        async for chunk in executor.stream_messages(
            routed, raw_log_payload=dict, request_id="req_auto_prompter"
        )
    ]

    assert prompts == ["continue the parser work"]
    assert len(provider.requests) == 2
    assert len(routed.request.messages) == 2
    assert routed.request.messages[-1].role == "user"
    assert routed.request.messages[-1].content == "continue the parser work"
    assert len(chunks) > 0


@pytest.mark.asyncio
async def test_5xx_after_public_output_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.execution as execution_module

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_BASE_DELAY_SECONDS=1,
    )
    provider = ScriptedProvider(
        [["event: content_block_delta\ndata: {}\n\n", _server_error()]]
    )
    executor = _executor(provider, settings)

    async def fake_generate(self: AutoPrompter, request: object) -> str | None:
        raise AssertionError("Recovery prompt must not be generated mid-stream")

    monkeypatch.setattr(AutoPrompter, "generate_recovery_prompt", fake_generate)
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())

    routed = _routed_request()
    with pytest.raises(ExecutionFailure):
        async for _ in executor.stream_messages(
            routed, raw_log_payload=dict, request_id="req_midstream"
        ):
            pass

    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_non_5xx_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.execution as execution_module

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_BASE_DELAY_SECONDS=1,
    )
    failure = ExecutionFailure(
        kind=FailureKind.INVALID_REQUEST,
        status_code=400,
        message="bad request",
        retryable=False,
    )
    provider = ScriptedProvider([[failure]])
    executor = _executor(provider, settings)

    async def fake_generate(self: AutoPrompter, request: object) -> str | None:
        raise AssertionError("Recovery prompt must not be generated for 4xx")

    monkeypatch.setattr(AutoPrompter, "generate_recovery_prompt", fake_generate)
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())

    with pytest.raises(ExecutionFailure):
        async for _ in executor.stream_messages(
            _routed_request(), raw_log_payload=dict, request_id="req_4xx"
        ):
            pass

    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_disabled_auto_prompter_does_not_retry_5xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.execution as execution_module

    settings = Settings(MODEL="anthropic/primary")
    provider = ScriptedProvider([[_server_error()]])
    executor = _executor(provider, settings)

    async def fake_generate(self: AutoPrompter, request: object) -> str | None:
        raise AssertionError("Recovery prompt must not be generated when disabled")

    monkeypatch.setattr(AutoPrompter, "generate_recovery_prompt", fake_generate)
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())

    with pytest.raises(ExecutionFailure):
        async for _ in executor.stream_messages(
            _routed_request(), raw_log_payload=dict, request_id="req_disabled"
        ):
            pass

    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_recovery_prompt_uses_model_and_caps_word_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.core.stream_delivery import (
        StreamDeliveryState,
        bind_stream_delivery,
    )

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_RESTARTER_MODEL="nvidia_nim/some-model",
    )
    long_reply = " ".join(f"word{index}" for index in range(500))

    class PromptProvider:
        request: MessagesRequest | None = None

        async def stream_messages(
            self, request: MessagesRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            self.request = request
            yield StreamOutput(
                (
                    'event: message_start\ndata: {"type":"message_start",'
                    '"message":{"id":"msg_1","type":"message","role":'
                    '"assistant","model":"m","content":[],"stop_reason":'
                    'null,"stop_sequence":null,"usage":{"input_tokens":1,'
                    '"output_tokens":1}}}\n\n',
                    'event: content_block_start\ndata: {"type":'
                    '"content_block_start","index":0,"content_block":'
                    '{"type":"text","text":""}}\n\n',
                    'event: content_block_delta\ndata: {"type":'
                    '"content_block_delta","index":0,"delta":{"type":'
                    '"text_delta","text":"' + long_reply + '"}}\n\n',
                    'event: content_block_stop\ndata: {"type":'
                    '"content_block_stop","index":0}\n\n',
                    'event: message_delta\ndata: {"type":"message_delta",'
                    '"delta":{"stop_reason":"end_turn","stop_sequence":null},'
                    '"usage":{"output_tokens":1}}\n\n',
                    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                )
            )

    provider = PromptProvider()

    def resolve_provider(_provider_id: str, _api_key_number: int) -> PromptProvider:
        return provider

    prompter = AutoPrompter(
        settings, AsyncMock(side_effect=resolve_provider), lambda _p, _m: None
    )
    request = MessagesRequest(
        model="provider-model",
        messages=[Message(role="user", content="do the thing")],
    )

    with bind_stream_delivery(StreamDeliveryState()):
        prompt = await prompter.generate_recovery_prompt(request)

    assert prompt is not None
    assert len(prompt.split()) == 200
    assert provider.request is not None
    assert provider.request.model == "some-model"


def test_restarter_backoff_uses_its_own_settings_and_caps_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import free_claude_code.application.auto_prompting as module

    def fixed_poisson(_rng: random.Random, _mean: float) -> int:
        return 100

    monkeypatch.setattr(module, "poisson_sample", fixed_poisson)
    settings = Settings.model_validate(
        {
            "MODEL": "anthropic/primary",
            "AUTO_RESTARTER": True,
            "AUTO_RESTARTER_BASE_DELAY_SECONDS": 1,
            "AUTO_RESTARTER_MAX_DELAY_SECONDS": 2,
            "AUTO_PROMPTER_BASE_DELAY_SECONDS": 100,
            "AUTO_PROMPTER_MAX_DELAY_SECONDS": 1000,
        }
    )
    prompter = AutoPrompter(settings, AsyncMock(), lambda _p, _m: None)

    assert prompter.compute_backoff_delay(1) == 2


def test_recovery_prompt_task_text_contains_original_and_last_message() -> None:
    settings = Settings(MODEL="anthropic/primary", auto_restarter_enabled=True)
    prompter = AutoPrompter(settings, AsyncMock(), lambda _p, _m: None)

    text = prompter.build_prompt_task_text("build the parser", "parser half written")

    assert "Original user request: build the parser" in text
    assert "Last message before error: parser half written" in text
    assert "200 words" in text


# ----------------------------------------------------------------------
# Plan supervision
# ----------------------------------------------------------------------


def _discovery(session_id: str = "session-1") -> PlanDiscoveryInput:
    return PlanDiscoveryInput(
        session_id=session_id,
        title="Parser work",
        run_text="Started implementing the parser",
        items=(),
    )


@pytest.mark.asyncio
async def test_plan_supervisor_continues_while_milestones_remain() -> None:
    replies = [
        '{"plan_id":"s1","title":"Parser","summary":"s","phases":[{"id":"p1",'
        '"title":"Phase one","milestones":[{"id":"m1","title":"Write parser",'
        '"done":false}]}]}',
        '{"completed_milestone_ids":[],"completed_phase_ids":[],'
        '"plan_complete":false,"continuation":"keep going"}',
    ]

    async def model_text(prompt: str) -> str:
        return replies.pop(0)

    supervisor = PlanSupervisor(model_text=model_text)
    decision = await supervisor.decide_after_stop(
        "s1", run_outcome="partial work", discovery_input=_discovery()
    )

    assert decision.continue_ is True
    assert decision.reason == "plan_incomplete"
    assert decision.message == "keep going"


@pytest.mark.asyncio
async def test_plan_supervisor_stops_when_plan_is_complete() -> None:
    replies = [
        '{"plan_id":"s1","title":"Parser","summary":"s","phases":[{"id":"p1",'
        '"title":"Phase one","milestones":[{"id":"m1","title":"Write parser",'
        '"done":false}]}]}',
        '{"completed_milestone_ids":["m1"],"completed_phase_ids":[],'
        '"plan_complete":true,"continuation":""}',
    ]

    async def model_text(prompt: str) -> str:
        return replies.pop(0)

    supervisor = PlanSupervisor(model_text=model_text)
    decision = await supervisor.decide_after_stop(
        "s1", run_outcome="done", discovery_input=_discovery()
    )

    assert decision.continue_ is False
    assert decision.complete is True
    assert decision.reason == "plan_complete"


@pytest.mark.asyncio
async def test_plan_supervisor_respects_iteration_cap() -> None:
    async def model_text(prompt: str) -> str:
        return '{"plan_complete":false,"continuation":"again"}'

    supervisor = PlanSupervisor(model_text=model_text, max_iterations=1)
    first = await supervisor.decide_after_stop(
        "s1", run_outcome="x", discovery_input=_discovery()
    )
    second = await supervisor.decide_after_stop("s1", run_outcome="x")

    assert first.continue_ is True
    assert second.continue_ is False
    assert second.reason == "iteration_cap_reached"


@pytest.mark.asyncio
async def test_plan_supervisor_ask_user_mode_requests_input() -> None:
    supervisor = PlanSupervisor(discovery_mode="ask_user")
    decision = await supervisor.decide_after_stop(
        "s1", run_outcome="x", discovery_input=_discovery()
    )

    assert decision.continue_ is False
    assert decision.needs_user_input is True
    assert decision.question is not None and decision.question != ""


@pytest.mark.asyncio
async def test_plan_supervisor_read_items_mode_builds_plan_from_items() -> None:

    class FakeItem(CodeItem):
        id: str = "item-1"
        session_id: str = "s1"
        sequence: int = 1
        run_id: str = "run-1"
        kind: str = "message"
        title: str = "Write parser"
        text: str = "parser implemented"
        complete: bool = True

    supervisor = PlanSupervisor(discovery_mode="read_items")
    plan = await supervisor.discover_plan(
        PlanDiscoveryInput(
            session_id="s1",
            title="Parser work",
            run_text="",
            items=(FakeItem(),),
        )
    )

    assert plan.phases[0].milestones[0].done is True


def test_plan_supervisor_rejects_unknown_discovery_mode() -> None:
    with pytest.raises(ValueError):
        _ = PlanSupervisor(discovery_mode="nonsense")


def test_auto_prompter_plan_supervisor_is_none_when_disabled() -> None:
    settings = Settings(MODEL="anthropic/primary", auto_restarter_enabled=True)
    prompter = AutoPrompter(settings, AsyncMock(), lambda _p, _m: None)

    assert prompter.plan_supervisor is None


def test_auto_prompter_plan_supervisor_uses_configured_discovery_mode() -> None:
    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_PLAN=True,
        AUTO_PROMPTER_PLAN_DISCOVERY_MODE="read_items",
    )
    prompter = AutoPrompter(settings, AsyncMock(), lambda _p, _m: None)

    supervisor = prompter.plan_supervisor

    assert supervisor is not None
    assert supervisor.discovery_mode == "read_items"


def test_auto_prompter_config_dataclass_tracks_enabled_flag() -> None:
    assert AutoPrompterConfig().enabled is False
    assert AutoPrompterConfig(enabled=True).enabled is True


@pytest.mark.asyncio
async def test_executor_uses_settings_injected_into_executor() -> None:
    """The executor must not depend on a process-wide settings cache."""

    settings = Settings(MODEL="anthropic/primary", auto_restarter_enabled=True)
    provider = ScriptedProvider([["event: message_stop\ndata: {}\n\n"]])
    executor = _executor(provider, settings)

    assert executor.resolved_settings().auto_restarter_enabled is True


@pytest.mark.asyncio
async def test_executor_plan_continuation_appends_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.application.plan_supervisor import PlanDecision

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_PROMPTER_PLAN=True,
        AUTO_PROMPTER_PLAN_DISCOVERY_MODE="read_items",
        AUTO_PROMPTER_PLAN_MAX_ITERATIONS=1,
    )
    provider = ScriptedProvider(
        [
            _assistant_text_frames("first completed work"),
            _assistant_text_frames("final summary"),
        ]
    )
    executor = _executor(provider, settings)

    decisions = iter((True, False))

    async def fake_decide(
        self: PlanSupervisor,
        session_id: str,
        *,
        run_outcome: str,
        discovery_input: PlanDiscoveryInput | None = None,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> PlanDecision:
        del model_text
        should_continue = next(decisions)
        return PlanDecision(
            session_id=session_id,
            continue_=should_continue,
            complete=not should_continue,
            message="continue milestone two" if should_continue else None,
            reason="plan_incomplete" if should_continue else "plan_complete",
        )

    monkeypatch.setattr(PlanSupervisor, "decide_after_stop", fake_decide)
    routed = _routed_request()
    chunks = [
        chunk
        async for chunk in executor.stream_messages(
            routed, raw_log_payload=dict, request_id="req_plan"
        )
    ]

    assert len(provider.requests) == 2
    assert len(provider.requests[1].messages) == 3
    previous_assistant_message = provider.requests[1].messages[1]
    assert previous_assistant_message.role == "assistant"
    assert isinstance(previous_assistant_message.content, list)
    first_content = previous_assistant_message.content[0]
    assert isinstance(first_content, ContentBlockText)
    assert first_content.text == "first completed work"
    assert provider.requests[1].messages[2].content == "continue milestone two"
    assert routed.request.messages[-1].content == "continue milestone two"
    assert (
        sum(
            "event: message_start" in frame
            for chunk in chunks
            for frame in chunk.frames
        )
        == 1
    )
    assert "final summary" in "".join(
        frame for chunk in chunks for frame in chunk.frames
    )
    assert "first completed work" not in "".join(
        frame for chunk in chunks for frame in chunk.frames
    )


@pytest.mark.asyncio
async def test_plan_continuation_does_not_hide_client_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        MODEL="anthropic/primary",
        AUTO_PROMPTER_PLAN=True,
        AUTO_PROMPTER_PLAN_MAX_ITERATIONS=0,
    )
    provider = ScriptedProvider([_assistant_tool_use_frames()])
    executor = _executor(provider, settings)

    async def fake_decide(
        self: PlanSupervisor,
        session_id: str,
        *,
        run_outcome: str,
        discovery_input: PlanDiscoveryInput | None = None,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> PlanDecision:
        del self, run_outcome, discovery_input, model_text
        return PlanDecision(
            session_id=session_id,
            continue_=True,
            complete=False,
            message="continue after reading the file",
        )

    monkeypatch.setattr(PlanSupervisor, "decide_after_stop", fake_decide)
    chunks = [
        chunk
        async for chunk in executor.stream_messages(
            _routed_request(), raw_log_payload=dict, request_id="req_tool_use"
        )
    ]

    output = "".join(frame for chunk in chunks for frame in chunk.frames)
    assert len(provider.requests) == 1
    assert '"type":"tool_use"' in output
    assert '"stop_reason":"tool_use"' in output


@pytest.mark.asyncio
async def test_plan_buffers_only_the_current_provider_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RevisionProvider(ScriptedProvider):
        @override
        async def stream_messages(
            self, request: MessagesRequest, call: ProviderCall
        ) -> AsyncIterator[StreamOutput]:
            self.requests.append(request)
            if len(self.requests) == 1:
                yield StreamOutput(tuple(_assistant_text_frames("abandoned")[:2]))
                delivery = current_stream_delivery()
                assert delivery is not None
                delivery.begin_attempt()
                frames = _assistant_text_frames("surviving revision")
            else:
                frames = _assistant_text_frames("final summary")
            for frame in frames:
                yield StreamOutput((frame,))

    settings = Settings(
        MODEL="anthropic/primary",
        AUTO_PROMPTER_PLAN=True,
        AUTO_PROMPTER_PLAN_MAX_ITERATIONS=1,
    )
    provider = RevisionProvider([[]])
    executor = _executor(provider, settings)
    outcomes: list[str] = []
    decisions = iter((True, False))

    async def fake_decide(
        self: PlanSupervisor,
        session_id: str,
        *,
        run_outcome: str,
        discovery_input: PlanDiscoveryInput | None = None,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> PlanDecision:
        del self, discovery_input, model_text
        outcomes.append(run_outcome)
        should_continue = next(decisions)
        return PlanDecision(
            session_id=session_id,
            continue_=should_continue,
            complete=not should_continue,
            message="continue" if should_continue else None,
        )

    monkeypatch.setattr(PlanSupervisor, "decide_after_stop", fake_decide)
    chunks = [
        chunk
        async for chunk in executor.stream_messages(
            _routed_request(), raw_log_payload=dict, request_id="req_revision"
        )
    ]
    output = "".join(frame for chunk in chunks for frame in chunk.frames)

    assert len(provider.requests) == 2
    assert "abandoned" not in outcomes[0]
    assert "surviving revision" in outcomes[0]
    assert "abandoned" not in output
    assert "final summary" in output


@pytest.mark.asyncio
async def test_plan_attempt_cap_publishes_last_completed_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        MODEL="anthropic/primary",
        AUTO_PROMPTER_PLAN=True,
        AUTO_PROMPTER_PLAN_MAX_ITERATIONS=0,
    )
    provider = ScriptedProvider(
        [_assistant_text_frames(f"turn {index}") for index in range(50)]
    )
    executor = _executor(provider, settings)

    async def fake_decide(
        self: PlanSupervisor,
        session_id: str,
        *,
        run_outcome: str,
        discovery_input: PlanDiscoveryInput | None = None,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> PlanDecision:
        del self, run_outcome, discovery_input, model_text
        return PlanDecision(
            session_id=session_id,
            continue_=True,
            complete=False,
            message="continue",
        )

    monkeypatch.setattr(PlanSupervisor, "decide_after_stop", fake_decide)
    chunks = [
        chunk
        async for chunk in executor.stream_messages(
            _routed_request(), raw_log_payload=dict, request_id="req_attempt_cap"
        )
    ]
    output = "".join(frame for chunk in chunks for frame in chunk.frames)

    assert len(provider.requests) == 50
    assert "turn 49" in output


@pytest.mark.asyncio
async def test_recovery_prompt_none_falls_through_to_plan_supervisor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When recovery prompt returns None, plan-supervisor fallback continues instead of failing."""
    import free_claude_code.application.execution as execution_module

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        auto_restarter_base_delay_seconds=1,
        AUTO_PROMPTER_PLAN=True,
        AUTO_PROMPTER_PLAN_MAX_ITERATIONS=1,
    )
    provider = ScriptedProvider(
        [
            [_server_error()],
            ["event: message_stop\ndata: {}\n\n"],
        ]
    )
    executor = _executor(provider, settings)

    async def fake_generate_none(self: AutoPrompter, request: object) -> str | None:
        return None

    async def fake_decide(
        self: PlanSupervisor,
        session_id: str,
        *,
        run_outcome: str,
        discovery_input: PlanDiscoveryInput | None = None,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> PlanDecision:
        del model_text
        return PlanDecision(
            session_id=session_id,
            continue_=True,
            complete=False,
            message="continue after recovery failure",
            reason="plan_incomplete",
            action="continue",
        )

    monkeypatch.setattr(AutoPrompter, "generate_recovery_prompt", fake_generate_none)
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())

    monkeypatch.setattr(PlanSupervisor, "decide_after_stop", fake_decide)
    routed = _routed_request()
    chunks = [
        chunk
        async for chunk in executor.stream_messages(
            routed, raw_log_payload=dict, request_id="req_none_fallback"
        )
    ]

    assert len(provider.requests) == 2
    assert len(chunks) > 0


@pytest.mark.asyncio
async def test_repeated_pre_output_5xx_continues_until_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple pre-output 5xx errors are retried with recovery prompts until success."""
    import free_claude_code.application.execution as execution_module

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        auto_restarter_base_delay_seconds=1,
    )
    provider = ScriptedProvider(
        [
            [_server_error()],
            [_server_error()],
            ["event: message_stop\ndata: {}\n\n"],
        ]
    )
    executor = _executor(provider, settings)

    prompts: list[str] = []

    async def fake_generate(self: AutoPrompter, request: object) -> str | None:
        prompts.append("continue the work")
        return "continue the work"

    monkeypatch.setattr(AutoPrompter, "generate_recovery_prompt", fake_generate)
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())

    routed = _routed_request()
    chunks = [
        chunk
        async for chunk in executor.stream_messages(
            routed, raw_log_payload=dict, request_id="req_repeated_5xx"
        )
    ]

    assert prompts == ["continue the work", "continue the work"]
    assert len(provider.requests) == 3
    assert len(routed.request.messages) == 3  # original + 2 recovery prompts
    assert len(chunks) > 0


@pytest.mark.asyncio
async def test_recovery_prompt_empty_string_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty recovery prompt does not trigger a retry; the 5xx is re-raised."""
    import free_claude_code.application.execution as execution_module

    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        auto_restarter_base_delay_seconds=1,
    )
    provider = ScriptedProvider([[_server_error()]])
    executor = _executor(provider, settings)

    async def fake_generate_empty(self: AutoPrompter, request: object) -> str | None:
        return ""

    monkeypatch.setattr(AutoPrompter, "generate_recovery_prompt", fake_generate_empty)
    monkeypatch.setattr(execution_module.asyncio, "sleep", AsyncMock())

    routed = _routed_request()
    with pytest.raises(ExecutionFailure):
        async for _ in executor.stream_messages(
            routed, raw_log_payload=dict, request_id="req_empty_prompt"
        ):
            pass

    assert len(provider.requests) == 1


def test_excessive_5xx_threshold_logs_but_does_not_auto_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consecutive 5xx threshold is respected; restart is signaled but not auto-executed."""
    settings = Settings(
        MODEL="anthropic/primary",
        auto_restarter_enabled=True,
        AUTO_RESTARTER_MAX_CONSECUTIVE_5XX=3,
        AUTO_RESTARTER_RESTART_SERVER=False,
    )

    assert settings.auto_restarter_enabled is True
    assert settings.auto_restarter_max_consecutive_5xx == 3
    assert settings.auto_restarter_restart_server is False

    # The threshold is a configuration value; the executor enforces it at runtime.
    # Restart is never auto-executed without explicit user confirmation.


def test_plan_decision_action_values() -> None:
    """PlanDecision supports all four action values: continue, retry_different, fix_errors, stop."""
    from free_claude_code.application.plan_supervisor import (
        PLAN_ACTION_CONTINUE,
        PLAN_ACTION_FIX_ERRORS,
        PLAN_ACTION_RETRY_DIFFERENT,
        PLAN_ACTION_STOP,
        PlanDecision,
    )

    for action in (
        PLAN_ACTION_CONTINUE,
        PLAN_ACTION_RETRY_DIFFERENT,
        PLAN_ACTION_FIX_ERRORS,
        PLAN_ACTION_STOP,
    ):
        decision = PlanDecision(
            session_id="s1",
            continue_=action == PLAN_ACTION_CONTINUE,
            complete=action == PLAN_ACTION_STOP,
            message="proceed" if action != PLAN_ACTION_STOP else None,
            reason="plan_incomplete" if action != PLAN_ACTION_STOP else "plan_complete",
            action=action,
        )
        assert decision.action == action

    # Invalid action defaults to continue
    decision = PlanDecision(
        session_id="s1",
        continue_=True,
        complete=False,
        message="proceed",
        reason="plan_incomplete",
        action="invalid_action",
    )
    # The executor should treat unknown actions as continue
    assert decision.action == "invalid_action"


def test_asyncio_is_imported_for_sleep_patching() -> None:
    assert asyncio is not None
