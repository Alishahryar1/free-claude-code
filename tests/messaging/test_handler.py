import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, call, patch

import pytest

from free_claude_code.core.json_types import JsonObject
from free_claude_code.messaging.command_context import ReplyClearResult, StopOutcome
from free_claude_code.messaging.models import MessageScope
from free_claude_code.messaging.platforms.ports import MessagingStartupNotice
from free_claude_code.messaging.trees import (
    CancellationReason,
    CancellationResult,
    CancellationUiOwner,
    FailureResult,
    MessageReferenceKind,
    MessageState,
    MessageSubtreeRemovalResult,
    NodeClaim,
    NodeUiTarget,
    QueueEntry,
    ReplyTarget,
    TreeIdentity,
    TreeQueueManager,
    TreeSnapshot,
)
from free_claude_code.messaging.trees.transitions import CancellationEffect
from free_claude_code.messaging.voice import VoiceCancellationResult
from free_claude_code.messaging.workflow import MessagingWorkflow
from tests.assertions import cancel_pending
from tests.fixture_types import IncomingMessageFactory, MessagingStoreFactory
from tests.messaging.doubles import (
    MockCliManager,
    MockCliSession,
    MockMessagingStore,
    MockPlatform,
)

_SCOPE = MessageScope(platform="telegram", chat_id="chat_1")
_OTHER_SCOPE = MessageScope(platform="telegram", chat_id="other_chat")


def _stop_outcome(
    cancelled_count: int,
    *,
    scopes: frozenset[MessageScope] = frozenset({_SCOPE}),
    fallback_required: bool = False,
) -> StopOutcome:
    return StopOutcome(cancelled_count, scopes, fallback_required)


def _startup_notice(chat_id: str = _SCOPE.chat_id) -> MessagingStartupNotice:
    return MessagingStartupNotice(chat_id=chat_id, transport_label="Bot API")


async def _event_stream(
    events: Sequence[JsonObject | Exception],
) -> AsyncIterator[JsonObject]:
    for event in events:
        await asyncio.sleep(0)
        if isinstance(event, Exception):
            raise event
        yield event


def _claim(
    node_id: str = "node_1",
    *,
    prompt: str = "hello",
    parent_session_id: str | None = None,
    image_path: Path | None = None,
) -> NodeClaim:
    return NodeClaim(
        identity=TreeIdentity(scope=_SCOPE, root_id="root_1"),
        claim_id="claim_1",
        node=NodeUiTarget(
            scope=_SCOPE,
            node_id=node_id,
            status_message_id="status_1",
        ),
        prompt=prompt,
        image_path=image_path,
        parent_session_id=parent_session_id,
    )


def _snapshot(root_id: str = "root_1") -> TreeSnapshot:
    return TreeSnapshot(scope=_SCOPE, root_id=root_id, nodes={})


def _session(events: Sequence[JsonObject | Exception]) -> MockCliSession:
    session = MockCliSession()
    session.start_task.return_value = _event_stream(events)
    return session


async def _wait_for_idle(workflow: MessagingWorkflow) -> None:
    await asyncio.wait_for(workflow.tree_queue.wait_idle(), timeout=5)


@pytest.fixture
def handler(
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    mock_session_store: MockMessagingStore,
) -> MessagingWorkflow:
    default_session = _session([{"type": "exit", "code": 0}])
    mock_cli_manager.get_or_create_session.return_value = (
        default_session,
        "session_1",
        False,
    )
    return MessagingWorkflow(
        mock_platform,
        mock_cli_manager,
        mock_session_store,
        platform_name="telegram",
        voice_cancellation=mock_platform,
    )


@pytest.mark.asyncio
async def test_handle_message_turn_trace_always_includes_full_message_text(
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    text = "user-message-content-visible-in-trace"
    workflow = MessagingWorkflow(
        mock_platform,
        mock_cli_manager,
        mock_session_store,
    )
    incoming = incoming_message_factory(text=text)
    with (
        patch.object(workflow.turn_intake, "handle_message", new_callable=AsyncMock),
        patch("free_claude_code.messaging.workflow.trace_event") as trace_mock,
    ):
        await workflow.handle_message(incoming)

    assert trace_mock.call_args.kwargs["event"] == "turn.received"
    assert trace_mock.call_args.kwargs["message_text"] == text


@pytest.mark.asyncio
async def test_user_prompt_and_status_are_recorded_for_global_clear(
    handler: MessagingWorkflow,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(text="keep me", message_id="user-prompt")

    await handler.handle_message(incoming)
    await _wait_for_idle(handler)

    mock_session_store.record_message_id.assert_has_calls(
        [
            call(
                incoming.platform,
                incoming.chat_id,
                "user-prompt",
                "in",
                "prompt",
            ),
            call(
                incoming.platform,
                incoming.chat_id,
                "msg_123",
                "out",
                "status",
            ),
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "position", "expected"),
    [
        (None, None, "Launching"),
        (MessageReferenceKind.PROMPT, None, "Continuing"),
        (MessageReferenceKind.STATUS, None, "Continuing"),
        (MessageReferenceKind.PROMPT, 3, "Queued"),
        (MessageReferenceKind.STATUS, 3, "Queued"),
    ],
)
async def test_initial_status_uses_reply_advice(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
    kind: MessageReferenceKind | None,
    position: int | None,
    expected: str,
) -> None:
    target = None
    if kind is not None:
        target = ReplyTarget(
            node_id="parent",
            reference_id="parent"
            if kind is MessageReferenceKind.PROMPT
            else "status-parent",
            reference_kind=kind,
            queue_position=position,
        )
    incoming = incoming_message_factory(
        reply_to_message_id=target.reference_id if target is not None else None
    )
    mock_platform.queue_send_message.return_value = None
    with patch.object(handler.tree_queue, "resolve_reply", return_value=target):
        await handler.handle_message(incoming)

    mock_platform.queue_send_message.assert_awaited_once()
    assert expected in mock_platform.last_sent_text
    if position is not None:
        assert f"position {position}" in mock_platform.last_sent_text


@pytest.mark.asyncio
async def test_global_stop_success_uses_existing_status_without_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(text="/stop")
    mock_stop_all_tasks = AsyncMock(return_value=_stop_outcome(5))
    monkeypatch.setattr(handler, "stop_all_tasks", mock_stop_all_tasks)

    await handler.handle_message(incoming)

    mock_stop_all_tasks.assert_awaited_once()
    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_feedback_scopes",
    (
        frozenset({_OTHER_SCOPE}),
        frozenset({_SCOPE, _OTHER_SCOPE}),
    ),
    ids=("remote-only", "mixed-local-and-remote"),
)
async def test_global_stop_reports_cross_chat_work(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
    status_feedback_scopes: frozenset[MessageScope],
) -> None:
    incoming = incoming_message_factory(text="/stop")
    monkeypatch.setattr(
        handler,
        "stop_all_tasks",
        AsyncMock(return_value=_stop_outcome(2, scopes=status_feedback_scopes)),
    )

    await handler.handle_message(incoming)

    assert "Cancelled 2 pending or active requests" in mock_platform.last_sent_text


@pytest.mark.asyncio
async def test_global_stop_noop_reports_nothing_to_stop(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(text="/stop")
    monkeypatch.setattr(
        handler,
        "stop_all_tasks",
        AsyncMock(return_value=_stop_outcome(0, scopes=frozenset())),
    )

    await handler.handle_message(incoming)

    mock_platform.queue_send_message.assert_awaited_once_with(
        incoming.chat_id,
        "⏹ *Stopped\\.* Nothing to stop\\.",
        fire_and_forget=False,
        message_thread_id=None,
    )


@pytest.mark.asyncio
async def test_global_stop_without_status_target_sends_fallback_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(text="/stop")
    monkeypatch.setattr(
        handler,
        "stop_all_tasks",
        AsyncMock(
            return_value=_stop_outcome(
                1,
                scopes=frozenset(),
                fallback_required=True,
            )
        ),
    )

    await handler.handle_message(incoming)

    assert "Cancelled 1 pending or active request" in mock_platform.last_sent_text


@pytest.mark.asyncio
async def test_failed_global_stop_never_reports_success(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(text="/stop")
    monkeypatch.setattr(
        handler,
        "stop_all_tasks",
        AsyncMock(side_effect=RuntimeError("Failed to stop 1 managed Claude session.")),
    )

    with pytest.raises(RuntimeError, match="Failed to stop"):
        await handler.handle_message(incoming)

    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_stop_resolves_and_stops_only_target(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_stop_reply = AsyncMock(return_value=_stop_outcome(1))
    monkeypatch.setattr(handler, "stop_reply", mock_stop_reply)
    mock_stop_all_tasks_next = AsyncMock(return_value=_stop_outcome(999))
    monkeypatch.setattr(handler, "stop_all_tasks", mock_stop_all_tasks_next)
    incoming = incoming_message_factory(
        text="/stop",
        message_id="stop_msg",
        reply_to_message_id="status_root",
    )

    await handler.handle_message(incoming)

    mock_stop_reply.assert_awaited_once_with(incoming.scope, "status_root")
    mock_stop_all_tasks_next.assert_not_awaited()
    mock_cli_manager.stop_all.assert_not_awaited()
    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_stop_unknown_does_not_stop_all(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_stop_reply_next = AsyncMock(return_value=_stop_outcome(0, scopes=frozenset()))
    monkeypatch.setattr(handler, "stop_reply", mock_stop_reply_next)
    mock_stop_all_tasks_next_next = AsyncMock(return_value=_stop_outcome(5))
    monkeypatch.setattr(handler, "stop_all_tasks", mock_stop_all_tasks_next_next)
    incoming = incoming_message_factory(
        text="/stop",
        message_id="stop_msg",
        reply_to_message_id="unknown_msg",
    )

    await handler.handle_message(incoming)

    mock_stop_reply_next.assert_awaited_once_with(incoming.scope, "unknown_msg")
    mock_stop_all_tasks_next_next.assert_not_awaited()
    mock_cli_manager.stop_all.assert_not_awaited()
    assert "Nothing to stop for that message" in mock_platform.last_sent_text


@pytest.mark.asyncio
async def test_reply_stop_cancels_voice_when_no_tree_was_admitted(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_platform.cancel_pending_voice.return_value = VoiceCancellationResult(
        scope=_SCOPE,
        voice_message_id="voice",
        status_message_id="voice_status",
        delete_message_ids=frozenset({"voice", "voice_status"}),
    )
    incoming = incoming_message_factory(
        text="/stop",
        message_id="stop_msg",
        reply_to_message_id="voice",
    )

    await handler.handle_message(incoming)
    await asyncio.sleep(0)

    mock_platform.queue_send_message.assert_not_awaited()
    assert mock_platform.queue_edit_message.call_args.args[1] == "voice_status"
    assert "Stopped" in mock_platform.last_edit_text


@pytest.mark.asyncio
async def test_reply_stop_without_voice_status_sends_fallback_confirmation(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_platform.cancel_pending_voice.return_value = VoiceCancellationResult(
        scope=_SCOPE,
        voice_message_id="voice",
        status_message_id=None,
        delete_message_ids=frozenset({"voice"}),
    )
    incoming = incoming_message_factory(
        text="/stop",
        message_id="stop_msg",
        reply_to_message_id="voice",
    )

    await handler.handle_message(incoming)

    assert "Cancelled 1 request" in mock_platform.last_sent_text
    mock_platform.queue_edit_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_stop_resolves_tree_after_joining_voice_handoff(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    events: list[str] = []

    async def cancel_voice(*_args) -> VoiceCancellationResult:
        events.append("voice")
        return VoiceCancellationResult(
            scope=_SCOPE,
            voice_message_id="voice",
            status_message_id="voice_status",
            delete_message_ids=frozenset({"voice", "voice_status"}),
        )

    async def resolve_tree(*_args: object) -> str:
        events.append("tree")
        return "voice"

    mock_platform.cancel_pending_voice.side_effect = cancel_voice
    cancellation = CancellationResult(
        effects=(
            CancellationEffect(
                node=NodeUiTarget(
                    scope=_SCOPE,
                    node_id="voice",
                    status_message_id="voice_status",
                ),
                ui_owner=CancellationUiOwner.WORKFLOW,
            ),
        )
    )
    incoming = incoming_message_factory(
        text="/stop",
        message_id="stop_msg",
        reply_to_message_id="voice",
    )

    with (
        patch.object(
            handler.tree_queue,
            "resolve_node_id",
            side_effect=resolve_tree,
        ),
        patch.object(
            handler.tree_queue,
            "cancel_node",
            new_callable=AsyncMock,
            return_value=cancellation,
        ) as cancel_node,
    ):
        await handler.handle_message(incoming)

    cancel_node.assert_awaited_once_with(
        incoming.scope,
        "voice",
        reason=CancellationReason.STOP,
    )
    assert events == ["voice", "tree"]
    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_stop_port_failure_prevents_tree_transition(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
) -> None:
    mock_platform.cancel_pending_voice.side_effect = RuntimeError("voice port failed")
    with (
        patch.object(
            handler.tree_queue,
            "resolve_node_id",
            new_callable=AsyncMock,
        ) as resolve,
        pytest.raises(RuntimeError, match="voice port failed"),
    ):
        await handler.stop_reply(_SCOPE, "voice")

    resolve.assert_not_awaited()
    mock_platform.queue_edit_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_stop_renders_voice_before_resolve_failure(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
) -> None:
    mock_platform.cancel_pending_voice.return_value = VoiceCancellationResult(
        scope=_SCOPE,
        voice_message_id="voice",
        status_message_id="voice_status",
        delete_message_ids=frozenset({"voice", "voice_status"}),
    )
    with (
        patch.object(
            handler.tree_queue,
            "resolve_node_id",
            AsyncMock(side_effect=RuntimeError("resolve failed")),
        ),
        pytest.raises(RuntimeError, match="resolve failed"),
    ):
        await handler.stop_reply(_SCOPE, "voice")
    await asyncio.sleep(0)

    mock_platform.queue_edit_message.assert_awaited_once()
    assert mock_platform.queue_edit_message.call_args.args[1] == "voice_status"


@pytest.mark.asyncio
async def test_cancelled_reply_stop_finishes_after_voice_join_and_lock_wait(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
) -> None:
    voice_returned = asyncio.Event()

    async def cancel_voice(*_args) -> VoiceCancellationResult:
        voice_returned.set()
        return VoiceCancellationResult(
            scope=_SCOPE,
            voice_message_id="voice",
            status_message_id="voice_status",
            delete_message_ids=frozenset({"voice", "voice_status"}),
        )

    mock_platform.cancel_pending_voice.side_effect = cancel_voice
    resolve = AsyncMock(return_value=None)
    with patch.object(handler.tree_queue, "resolve_node_id", resolve):
        async with handler._state_lock:
            stop_task = asyncio.create_task(handler.stop_reply(_SCOPE, "voice"))
            await voice_returned.wait()
            await asyncio.sleep(0)
            cancel_pending(stop_task)
            cancel_pending(stop_task)
            await asyncio.sleep(0)

            assert not stop_task.done()
        with pytest.raises(asyncio.CancelledError):
            await stop_task
    await asyncio.sleep(0)

    assert stop_task.cancelling() == 2
    resolve.assert_awaited_once_with(_SCOPE, "voice")
    mock_platform.queue_edit_message.assert_awaited_once()
    assert mock_platform.queue_edit_message.call_args.args[1] == "voice_status"


@pytest.mark.asyncio
async def test_cancelled_reply_stop_preserves_later_operation_failure(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
) -> None:
    voice_returned = asyncio.Event()
    failure = RuntimeError("resolve failed after cancellation")

    async def cancel_voice(*_args) -> None:
        voice_returned.set()

    mock_platform.cancel_pending_voice.side_effect = cancel_voice
    resolve = AsyncMock(side_effect=failure)
    with patch.object(handler.tree_queue, "resolve_node_id", resolve):
        async with handler._state_lock:
            stop_task = asyncio.create_task(handler.stop_reply(_SCOPE, "voice"))
            await voice_returned.wait()
            await asyncio.sleep(0)
            cancel_pending(stop_task)
            await asyncio.sleep(0)

            assert not stop_task.done()
        with pytest.raises(RuntimeError) as raised:
            await stop_task

    assert raised.value is failure
    assert stop_task.cancelling() == 1
    resolve.assert_awaited_once_with(_SCOPE, "voice")


@pytest.mark.asyncio
async def test_stats_command_reports_cli_and_tree_counts(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_cli_manager.get_stats.return_value = {"active_sessions": 2}

    await handler.handle_message(incoming_message_factory(text="/stats"))

    text = mock_platform.last_sent_text
    assert "Active CLI: 2" in text
    assert "Message Trees: 0" in text
    assert mock_platform.queue_send_message.call_args.kwargs["fire_and_forget"] is False


@pytest.mark.asyncio
async def test_status_echo_is_filtered(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    await handler.handle_message(incoming_message_factory(text="⏳ Thinking..."))

    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_turn_uses_public_admission_and_persists_exact_snapshot(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(text="hello", message_id="node_1")
    mock_platform.queue_send_message.return_value = "status_123"

    await handler.handle_message(incoming)
    await _wait_for_idle(handler)

    assert "Launching" in mock_platform.last_sent_text
    view = await handler.tree_queue.get_node(incoming.scope, "node_1")
    assert view is not None
    assert view.state is MessageState.COMPLETED


@pytest.mark.asyncio
async def test_duplicate_delivery_removes_its_provisional_status(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(text="hello", message_id="duplicate")
    mock_platform.queue_send_message.side_effect = ["status-first", "status-rejected"]

    await handler.handle_message(incoming)
    await _wait_for_idle(handler)
    await handler.handle_message(incoming)

    mock_platform.queue_delete_messages.assert_awaited_once_with(
        incoming.chat_id,
        ["status-rejected"],
        fire_and_forget=False,
    )
    mock_session_store.forget_tracked_message_ids.assert_called_once_with(
        incoming.platform,
        incoming.chat_id,
        {"status-rejected"},
    )


@pytest.mark.asyncio
async def test_pre_sent_status_is_edited_in_place(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(
        text="hello",
        message_id="node_1",
        status_message_id="existing_status",
    )

    await handler.handle_message(incoming)
    await _wait_for_idle(handler)

    first_edit = mock_platform.queue_edit_message.call_args_list[0]
    assert first_edit.args[1] == "existing_status"
    assert "Launching" in first_edit.args[2]
    assert first_edit.kwargs["fire_and_forget"] is False
    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_busy_reply_is_rendered_with_atomic_queue_position(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    started = asyncio.Event()

    async def blocking_start(
        *args: object, **kwargs: object
    ) -> AsyncIterator[JsonObject]:
        started.set()
        await asyncio.sleep(60)
        if False:
            yield {}

    session = MagicMock()
    session.start_task = blocking_start
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    mock_platform.queue_send_message.side_effect = ["status_root", "status_child"]

    root = incoming_message_factory(text="root", message_id="root")
    await handler.handle_message(root)
    await started.wait()
    child = incoming_message_factory(
        text="child",
        message_id="child",
        reply_to_message_id="status_root",
    )
    await handler.handle_message(child)

    assert "position 1" in mock_platform.last_sent_text
    queued_edit = mock_platform.queue_edit_message.call_args_list[-1]
    assert queued_edit.args[1] == "status_child"
    assert "position 1" in queued_edit.args[2]

    await handler.stop_all_tasks()


@pytest.mark.asyncio
async def test_queue_position_callback_consumes_immutable_entries(
    handler: MessagingWorkflow, mock_platform: MockPlatform
) -> None:
    queue = (
        QueueEntry(
            node=NodeUiTarget(
                scope=_SCOPE,
                node_id="child_1",
                status_message_id="status_1",
            ),
            position=1,
        ),
        QueueEntry(
            node=NodeUiTarget(
                scope=_SCOPE,
                node_id="child_2",
                status_message_id="status_2",
            ),
            position=2,
        ),
    )

    await handler.turn_intake.update_queue_positions(queue)
    await asyncio.sleep(0)

    calls = mock_platform.queue_edit_message.call_args_list
    assert [call.args[1] for call in calls] == ["status_1", "status_2"]
    assert "position 1" in calls[0].args[2]
    assert "position 2" in calls[1].args[2]


@pytest.mark.asyncio
async def test_claim_started_callback_renders_processing(
    handler: MessagingWorkflow, mock_platform: MockPlatform
) -> None:
    claim = _claim()

    await handler.turn_intake.mark_node_processing(claim)
    await asyncio.sleep(0)

    edit = mock_platform.queue_edit_message.call_args
    assert edit.args[0:2] == ("chat_1", "status_1")
    assert "Processing" in mock_platform.last_edit_text
    assert edit.kwargs["parse_mode"] == "MarkdownV2"


@pytest.mark.asyncio
async def test_stop_all_applies_immutable_ui_ownership_and_snapshots(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    workflow_owned = CancellationEffect(
        node=NodeUiTarget(
            scope=_SCOPE,
            node_id="queued",
            status_message_id="status_queued",
        ),
        ui_owner=CancellationUiOwner.WORKFLOW,
    )
    runner_owned = CancellationEffect(
        node=NodeUiTarget(
            scope=_SCOPE,
            node_id="active",
            status_message_id="status_active",
        ),
        ui_owner=CancellationUiOwner.RUNNER,
    )
    snapshot = _snapshot()
    result = CancellationResult(
        effects=(workflow_owned, runner_owned),
        snapshots=(snapshot,),
    )

    async def commit_cancel(
        *, reason: object, on_committed: Callable[[], None]
    ) -> CancellationResult:
        on_committed()
        return result

    with patch.object(
        handler.tree_queue,
        "cancel_all",
        AsyncMock(side_effect=commit_cancel),
    ) as cancel_all:
        outcome = await handler.stop_all_tasks()
    await asyncio.sleep(0)

    assert outcome == _stop_outcome(2)
    cancel_all.assert_awaited_once_with(
        reason=CancellationReason.STOP, on_committed=ANY
    )
    mock_cli_manager.stop_all.assert_awaited_once()
    assert mock_platform.fire_and_forget.call_count == 1
    assert mock_platform.queue_edit_message.call_args.args[1] == "status_queued"


@pytest.mark.asyncio
async def test_stop_all_joins_voices_before_tree_transaction_and_deduplicates(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
) -> None:
    events: list[str] = []
    voice = VoiceCancellationResult(
        scope=_SCOPE,
        voice_message_id="voice",
        status_message_id=None,
        delete_message_ids=frozenset({"voice"}),
    )
    tree_result = CancellationResult(
        effects=(
            CancellationEffect(
                node=NodeUiTarget(
                    scope=_SCOPE,
                    node_id="voice",
                    status_message_id="voice_status",
                ),
                ui_owner=CancellationUiOwner.WORKFLOW,
            ),
        )
    )

    async def cancel_voices() -> tuple[VoiceCancellationResult, ...]:
        assert not handler._state_lock.locked()
        events.append("voices")
        return (voice,)

    async def cancel_trees(
        *, reason: CancellationReason, on_committed: Callable[[], None]
    ) -> CancellationResult:
        assert reason is CancellationReason.STOP
        assert handler._state_lock.locked()
        events.append("trees")
        on_committed()
        return tree_result

    mock_platform.cancel_all_pending_voices.side_effect = cancel_voices
    with patch.object(handler.tree_queue, "cancel_all", side_effect=cancel_trees):
        outcome = await handler.stop_all_tasks()
    await asyncio.sleep(0)

    assert outcome == _stop_outcome(1)
    assert events == ["voices", "trees"]
    mock_cli_manager.stop_all.assert_awaited_once()
    mock_platform.queue_edit_message.assert_awaited_once()
    assert mock_platform.queue_edit_message.call_args.args[1] == "voice_status"


@pytest.mark.asyncio
async def test_stop_all_voice_join_failure_prevents_false_transition(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
) -> None:
    mock_platform.cancel_all_pending_voices.side_effect = RuntimeError(
        "voice handoff cleanup failed"
    )

    with (
        patch.object(
            handler.tree_queue, "cancel_all", new_callable=AsyncMock
        ) as cancel,
        pytest.raises(RuntimeError, match="voice handoff cleanup failed"),
    ):
        await handler.stop_all_tasks()

    cancel.assert_not_awaited()
    mock_cli_manager.stop_all.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_all_persists_committed_transition_before_cli_shutdown(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_session_store: MockMessagingStore,
) -> None:
    shutdown_started = asyncio.Event()
    release_shutdown = asyncio.Event()
    snapshot = _snapshot()
    result = CancellationResult(snapshots=(snapshot,))

    async def block_shutdown() -> None:
        shutdown_started.set()
        await release_shutdown.wait()

    async def commit_cancel(
        *, reason: object, on_committed: Callable[[], None]
    ) -> CancellationResult:
        on_committed()
        return result

    mock_cli_manager.stop_all.side_effect = block_shutdown
    with patch.object(
        handler.tree_queue,
        "cancel_all",
        AsyncMock(side_effect=commit_cancel),
    ):
        stop_task = asyncio.create_task(handler.stop_all_tasks())
        await shutdown_started.wait()

        cancel_pending(stop_task)
        cancel_pending(stop_task)
        await asyncio.sleep(0)
        assert not stop_task.done()
        release_shutdown.set()
        with pytest.raises(asyncio.CancelledError):
            await stop_task
        assert stop_task.cancelling() == 2


@pytest.mark.asyncio
async def test_terminal_close_waits_past_interactive_drain_timeout(
    monkeypatch: pytest.MonkeyPatch,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    monkeypatch.setattr(
        "free_claude_code.messaging.trees.manager.CANCEL_TASK_DRAIN_TIMEOUT_S",
        0.01,
    )
    runner_started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release_cleanup = asyncio.Event()
    cli_stop_seen = asyncio.Event()

    async def cancellation_delayed_runner(_claim: NodeClaim) -> None:
        runner_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release_cleanup.wait()
            raise

    async def stop_cli() -> None:
        cli_stop_seen.set()

    mock_platform.queue_send_message.return_value = "status_1"
    mock_cli_manager.stop_all.side_effect = stop_cli
    workflow = MessagingWorkflow(
        mock_platform,
        mock_cli_manager,
        mock_session_store,
        platform_name="telegram",
    )
    workflow._tree_queue = TreeQueueManager(
        cancellation_delayed_runner, store=AsyncMock()
    )
    await workflow.handle_message(
        incoming_message_factory(text="work", message_id="work_1")
    )
    await runner_started.wait()

    close_task = asyncio.create_task(workflow.close())
    try:
        await asyncio.wait_for(cancellation_seen.wait(), timeout=1)
        await asyncio.wait_for(cli_stop_seen.wait(), timeout=1)

        mock_cli_manager.stop_all.assert_awaited_once()
        assert close_task.done() is False
        assert workflow.tree_queue.task_count() == 1

        release_cleanup.set()
        await asyncio.wait_for(close_task, timeout=1)

        assert workflow.tree_queue.task_count() == 0
    finally:
        release_cleanup.set()
        if not close_task.done():
            await asyncio.wait_for(close_task, timeout=1)


@pytest.mark.asyncio
async def test_node_runner_success_uses_claim_and_semantic_completion(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    claim = _claim(prompt="say hello")
    session = _session(
        [
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": "Let me think"},
                        {"type": "text", "text": "Hello world"},
                    ]
                },
            },
            {"type": "exit", "code": 0},
        ]
    )
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    snapshot = _snapshot()
    with patch.object(
        handler.tree_queue,
        "complete_claim",
        AsyncMock(return_value=snapshot),
    ) as complete_claim:
        await handler.node_runner.process_node(claim)

    complete_claim.assert_awaited_once_with(claim, "session_1")
    rendered = mock_platform.last_edit_text
    assert "✅ *Complete*" in rendered
    assert "Hello world" in rendered
    mock_cli_manager.get_or_create_session.assert_awaited_once_with(session_id=None)
    assert session.start_task.call_args.args == ("say hello",)
    assert session.start_task.call_args.kwargs == {
        "session_id": None,
        "fork_session": False,
        "image_path": None,
    }


@pytest.mark.asyncio
async def test_node_runner_uses_claim_parent_session_for_fork(
    handler: MessagingWorkflow, mock_cli_manager: MockCliManager
) -> None:
    claim = _claim(parent_session_id="parent_session")
    session = _session([{"type": "exit", "code": 0}])
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "child_session",
        False,
    )

    await handler.node_runner.process_node(claim)

    mock_cli_manager.get_or_create_session.assert_awaited_once_with(
        session_id="parent_session"
    )
    assert session.start_task.call_args.kwargs == {
        "session_id": "parent_session",
        "fork_session": True,
        "image_path": None,
    }


@pytest.mark.asyncio
async def test_node_runner_passes_image_path_to_start_task(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    tmp_path: Path,
) -> None:
    image_file = tmp_path / "test.png"
    _ = image_file.write_bytes(b"fake image data")
    claim = _claim(prompt="describe this", image_path=image_file)
    session = _session([{"type": "exit", "code": 0}])
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )

    await handler.node_runner.process_node(claim)

    assert session.start_task.call_args.kwargs["image_path"] == image_file


@pytest.mark.asyncio
async def test_session_info_records_real_session_through_manager(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_session_store: MockMessagingStore,
) -> None:
    claim = _claim()
    session = _session(
        [
            {"type": "session_info", "session_id": "real_session"},
            {"type": "exit", "code": 0},
        ]
    )
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "temporary_session",
        True,
    )
    record_snapshot = _snapshot("record")
    complete_snapshot = _snapshot("complete")
    with (
        patch.object(
            handler.tree_queue,
            "record_session",
            AsyncMock(return_value=record_snapshot),
        ) as record_session,
        patch.object(
            handler.tree_queue,
            "complete_claim",
            AsyncMock(return_value=complete_snapshot),
        ) as complete_claim,
    ):
        await handler.node_runner.process_node(claim)

    mock_cli_manager.register_real_session_id.assert_awaited_once_with(
        "temporary_session", "real_session"
    )
    record_session.assert_awaited_once_with(claim, "real_session")
    complete_claim.assert_awaited_once_with(claim, "real_session")


@pytest.mark.asyncio
async def test_session_info_rejects_unregistered_real_session_without_recording_it(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
) -> None:
    from free_claude_code.messaging.node_event_pipeline import (
        handle_session_info_event,
    )

    claim = _claim()
    record_session = AsyncMock()
    mock_cli_manager.register_real_session_id.return_value = False

    with pytest.raises(
        RuntimeError,
        match=r"^Managed Claude session registration failed\.$",
    ) as raised:
        await handle_session_info_event(
            {"type": "session_info", "session_id": "real_session"},
            claim,
            None,
            "temporary_session",
            cli_manager=mock_cli_manager,
            record_session=record_session,
        )

    assert "real_session" not in str(raised.value)
    assert "temporary_session" not in str(raised.value)
    record_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_limit_failure_uses_non_propagating_claim_failure(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
) -> None:
    claim = _claim()
    mock_cli_manager.get_or_create_session.side_effect = RuntimeError("session limit")
    result = FailureResult(
        affected=(claim.node,),
        queue_update=None,
        snapshot=_snapshot(),
    )
    with patch.object(
        handler.tree_queue,
        "fail_claim",
        AsyncMock(return_value=result),
    ) as fail_claim:
        await handler.node_runner.process_node(claim)

    fail_claim.assert_awaited_once_with(claim, propagate=False)
    rendered = mock_platform.last_edit_text
    assert "Session limit reached" in rendered


@pytest.mark.asyncio
async def test_non_exit_error_defers_child_failure_until_stream_ends(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    claim = _claim()
    session = _session([{"type": "error", "error": {"message": "CLI crashed"}}])
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    child = NodeUiTarget(
        scope=_SCOPE,
        node_id="child",
        status_message_id="status_child",
    )
    snapshot = _snapshot()
    result = FailureResult(
        affected=(claim.node, child),
        queue_update=None,
        snapshot=snapshot,
    )
    with patch.object(
        handler.tree_queue,
        "fail_claim",
        AsyncMock(return_value=result),
    ) as fail_claim:
        await handler.node_runner.process_node(claim)
    await asyncio.sleep(0)

    assert fail_claim.await_args_list == [
        call(claim, propagate=False),
        call(claim, propagate=True),
    ]
    rendered = "\n".join(mock_platform.edit_texts)
    assert "❌ *Error*" in rendered
    assert "CLI crashed" in rendered
    assert "Parent task failed" in rendered


@pytest.mark.asyncio
async def test_provider_error_exit_does_not_mask_or_complete(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
) -> None:
    claim = _claim()
    provider_error = "API Error: Request rejected (429)\nProvider rate limit reached."
    session = _session(
        [
            {"type": "error", "error": {"message": provider_error}},
            {"type": "exit", "code": 1},
        ]
    )
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    failure = FailureResult(
        affected=(claim.node,),
        queue_update=None,
        snapshot=_snapshot(),
    )
    with (
        patch.object(
            handler.tree_queue,
            "fail_claim",
            AsyncMock(return_value=failure),
        ) as fail_claim,
        patch.object(
            handler.tree_queue,
            "complete_claim",
            AsyncMock(),
        ) as complete_claim,
    ):
        await handler.node_runner.process_node(claim)

    assert fail_claim.await_args_list == [
        call(claim, propagate=False),
        call(claim, propagate=True),
    ]
    complete_claim.assert_not_awaited()
    rendered = mock_platform.last_edit_text
    assert "API Error: Request rejected" in rendered
    assert "Process exited with code" not in rendered
    assert "✅ *Complete*" not in rendered


@pytest.mark.asyncio
async def test_success_exit_still_renders_complete_after_non_exit_error(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
) -> None:
    claim = _claim()
    session = _session(
        [
            {"type": "error", "error": {"message": "recoverable warning"}},
            {"type": "exit", "code": 0},
        ]
    )
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    failure = FailureResult(
        affected=(claim.node,),
        queue_update=None,
        snapshot=_snapshot(),
    )
    with (
        patch.object(
            handler.tree_queue,
            "fail_claim",
            AsyncMock(return_value=failure),
        ) as fail_claim,
        patch.object(
            handler.tree_queue,
            "complete_claim",
            AsyncMock(return_value=_snapshot()),
        ) as complete_claim,
    ):
        await handler.node_runner.process_node(claim)

    fail_claim.assert_awaited_once_with(
        claim,
        propagate=False,
    )
    complete_claim.assert_awaited_once_with(claim, "session_1")
    assert "✅ *Complete*" in mock_platform.last_edit_text


@pytest.mark.asyncio
async def test_unexpected_runner_exception_uses_detailed_task_failed_ui(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
) -> None:
    claim = _claim()

    session = _session([ValueError("runner exploded")])
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    failure = FailureResult(
        affected=(claim.node,),
        queue_update=None,
        snapshot=_snapshot(),
    )
    with patch.object(
        handler.tree_queue,
        "fail_claim",
        AsyncMock(return_value=failure),
    ) as fail_claim:
        await handler.node_runner.process_node(claim)

    fail_claim.assert_awaited_once_with(
        claim,
        propagate=True,
    )
    rendered = mock_platform.last_edit_text
    assert "Task Failed" in rendered
    assert "runner exploded" in rendered


@pytest.mark.asyncio
async def test_stop_cancellation_preserves_partial_transcript(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_platform: MockPlatform,
) -> None:
    claim = _claim(prompt="work")
    started = asyncio.Event()

    async def start_task(*args: object, **kwargs: object) -> AsyncIterator[JsonObject]:
        yield {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "partial answer"}]},
        }
        started.set()
        await asyncio.sleep(60)

    session = MagicMock()
    session.start_task = start_task
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    failure = FailureResult(
        affected=(claim.node,),
        queue_update=None,
        snapshot=_snapshot(),
    )
    with patch.object(
        handler.tree_queue,
        "fail_claim",
        AsyncMock(return_value=failure),
    ) as fail_claim:
        task = asyncio.create_task(handler.node_runner.process_node(claim))
        await started.wait()
        cancel_pending(task, CancellationReason.STOP)
        await task

    fail_claim.assert_awaited_once_with(
        claim,
        propagate=False,
    )
    rendered = mock_platform.last_edit_text
    assert "partial answer" in rendered
    assert "⏹ *Stopped\\.*" in rendered
    assert rendered.index("partial answer") < rendered.index("⏹ *Stopped\\.*")


@pytest.mark.asyncio
async def test_global_clear_command_deletes_returned_ids(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_clear_chat = AsyncMock(return_value=frozenset({"100", "101"}))
    monkeypatch.setattr(handler, "clear_chat", mock_clear_chat)
    incoming = incoming_message_factory(
        text="/clear",
        chat_id="chat_1",
        message_id="150",
    )

    await handler.handle_message(incoming)

    mock_clear_chat.assert_awaited_once_with("telegram", "chat_1")
    mock_platform.queue_delete_messages.assert_awaited_once_with(
        "chat_1",
        ["150", "101", "100"],
        fire_and_forget=False,
    )
    mock_platform.queue_send_message.assert_not_awaited()
    record_message_id = handler.session_store.record_message_id
    assert isinstance(record_message_id, Mock)
    record_message_id.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    (RuntimeError("clear failed"), asyncio.CancelledError()),
    ids=("failure", "cancellation"),
)
async def test_interrupted_global_clear_records_its_deferred_command_id(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
    failure: BaseException,
) -> None:
    monkeypatch.setattr(handler, "clear_chat", AsyncMock(side_effect=failure))
    incoming = incoming_message_factory(
        text="/clear",
        chat_id="chat_1",
        message_id="150",
    )

    with pytest.raises(type(failure)):
        await handler.handle_message(incoming)

    mock_session_store.record_message_id.assert_called_once_with(
        incoming.platform,
        incoming.chat_id,
        incoming.message_id,
        "in",
        "command",
    )
    mock_platform.queue_delete_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_notice_is_published_and_recorded_for_clear(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    mock_platform.queue_send_message.return_value = "startup_1"

    await handler.publish_startup_notice(_startup_notice())

    mock_platform.queue_send_message.assert_awaited_once_with(
        _SCOPE.chat_id,
        "🚀 *Claude Code Proxy is online\\!* \\(Bot API\\)",
        parse_mode="MarkdownV2",
        fire_and_forget=False,
    )
    mock_session_store.record_message_id.assert_called_once_with(
        _SCOPE.platform,
        _SCOPE.chat_id,
        "startup_1",
        "out",
        "startup",
    )
    mock_platform.queue_delete_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_notice_failure_is_nonfatal_and_records_nothing(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    mock_platform.queue_send_message.side_effect = RuntimeError("unavailable")

    await handler.publish_startup_notice(_startup_notice())

    mock_session_store.record_message_id.assert_not_called()
    mock_platform.queue_delete_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_notice_without_delivery_receipt_records_nothing(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    mock_platform.queue_send_message.return_value = None

    await handler.publish_startup_notice(_startup_notice())

    mock_session_store.record_message_id.assert_not_called()
    mock_platform.queue_delete_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_notice_record_failure_is_compensated_outside_state_lock(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    mock_platform.queue_send_message.return_value = "startup_1"
    mock_session_store.record_message_id.side_effect = OSError("store unavailable")

    async def delete_notice(*args: object, **kwargs: object) -> None:
        assert not handler._state_lock.locked()

    mock_platform.queue_delete_messages.side_effect = delete_notice

    await handler.publish_startup_notice(_startup_notice())

    mock_session_store.record_message_id.assert_called_once_with(
        _SCOPE.platform,
        _SCOPE.chat_id,
        "startup_1",
        "out",
        "startup",
    )
    mock_platform.queue_delete_messages.assert_awaited_once_with(
        _SCOPE.chat_id,
        ["startup_1"],
        fire_and_forget=False,
    )
    mock_session_store.forget_tracked_message_ids.assert_called_once_with(
        _SCOPE.platform,
        _SCOPE.chat_id,
        {"startup_1"},
    )


@pytest.mark.asyncio
async def test_failed_startup_notice_compensation_restores_clear_ownership(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    mock_platform.queue_send_message.return_value = "startup_1"
    mock_session_store.record_message_id.side_effect = (
        OSError("store unavailable"),
        None,
    )
    mock_platform.queue_delete_messages.side_effect = RuntimeError("delete unavailable")

    await handler.publish_startup_notice(_startup_notice())

    assert mock_session_store.record_message_id.call_count == 2
    assert mock_session_store.record_message_id.call_args_list == [
        call(
            _SCOPE.platform,
            _SCOPE.chat_id,
            "startup_1",
            "out",
            "startup",
        ),
        call(
            _SCOPE.platform,
            _SCOPE.chat_id,
            "startup_1",
            "out",
            "startup",
        ),
    ]
    mock_session_store.forget_tracked_message_ids.assert_not_called()


@pytest.mark.asyncio
async def test_startup_notice_publication_propagates_cancellation(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    send_started = asyncio.Event()
    send_cancelled = asyncio.Event()

    async def send_notice(*args: object, **kwargs: object) -> None:
        send_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            send_cancelled.set()

    mock_platform.queue_send_message.side_effect = send_notice
    task = asyncio.create_task(handler.publish_startup_notice(_startup_notice()))
    await send_started.wait()

    cancel_pending(task)

    with pytest.raises(asyncio.CancelledError):
        await task
    await send_cancelled.wait()
    mock_session_store.record_message_id.assert_not_called()
    mock_platform.queue_delete_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_notice_cancellation_after_receipt_finishes_compensation(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    send_started = asyncio.Event()
    release_send = asyncio.Event()
    finalizer_started = asyncio.Event()

    async def send_notice(*args: object, **kwargs: object) -> str:
        send_started.set()
        await release_send.wait()
        return "startup_1"

    original_finalize = handler._finalize_startup_notice

    async def finalize_notice(
        notice: MessagingStartupNotice,
        message_id: str,
        clear_generation: int,
        publisher_task: asyncio.Task[object] | None,
    ) -> None:
        finalizer_started.set()
        await original_finalize(notice, message_id, clear_generation, publisher_task)

    mock_platform.queue_send_message.side_effect = send_notice
    with patch.object(
        handler,
        "_finalize_startup_notice",
        side_effect=finalize_notice,
    ):
        task = asyncio.create_task(handler.publish_startup_notice(_startup_notice()))
        await send_started.wait()
        async with handler._state_lock:
            release_send.set()
            await finalizer_started.wait()
        cancel_pending(task)

        with pytest.raises(asyncio.CancelledError):
            await task

    mock_session_store.record_message_id.assert_not_called()
    mock_platform.queue_delete_messages.assert_awaited_once_with(
        _SCOPE.chat_id,
        ["startup_1"],
        fire_and_forget=False,
    )
    mock_session_store.forget_tracked_message_ids.assert_called_once_with(
        _SCOPE.platform,
        _SCOPE.chat_id,
        {"startup_1"},
    )


@pytest.mark.asyncio
async def test_concurrent_global_clear_does_not_wait_for_startup_delivery(
    messaging_store_factory: MessagingStoreFactory,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    tmp_path: Path,
) -> None:
    store = await messaging_store_factory(storage_path=str(tmp_path / "sessions.json"))
    workflow = MessagingWorkflow(
        mock_platform,
        mock_cli_manager,
        store,
        platform_name="telegram",
        voice_cancellation=mock_platform,
    )
    send_started = asyncio.Event()
    release_send = asyncio.Event()

    async def send_notice(*args: object, **kwargs: object) -> str:
        send_started.set()
        await release_send.wait()
        return "startup_1"

    mock_platform.queue_send_message.side_effect = send_notice
    publish_task = asyncio.create_task(
        workflow.publish_startup_notice(_startup_notice())
    )
    await send_started.wait()
    clear_task = asyncio.create_task(
        workflow.clear_chat(_SCOPE.platform, _SCOPE.chat_id)
    )
    try:
        done, _pending = await asyncio.wait({clear_task}, timeout=1)
        assert clear_task in done
        assert clear_task.result() == frozenset()
    finally:
        release_send.set()
        await asyncio.gather(publish_task, clear_task, return_exceptions=True)

    assert (
        await store.get_tracked_message_ids_for_chat(_SCOPE.platform, _SCOPE.chat_id)
    ) == []
    mock_platform.queue_delete_messages.assert_awaited_once_with(
        _SCOPE.chat_id,
        ["startup_1"],
        fire_and_forget=False,
    )


@pytest.mark.asyncio
async def test_global_stop_does_not_wait_for_or_invalidate_startup_delivery(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    send_started = asyncio.Event()
    release_send = asyncio.Event()

    async def send_notice(*args: object, **kwargs: object) -> str:
        send_started.set()
        await release_send.wait()
        return "startup_1"

    mock_platform.queue_send_message.side_effect = send_notice
    publish_task = asyncio.create_task(
        handler.publish_startup_notice(_startup_notice())
    )
    await send_started.wait()
    stop_task = asyncio.create_task(handler.stop_all_tasks())
    try:
        done, _pending = await asyncio.wait({stop_task}, timeout=1)
        assert stop_task in done
        _ = stop_task.result()
    finally:
        release_send.set()
        await asyncio.gather(publish_task, stop_task, return_exceptions=True)

    mock_session_store.record_message_id.assert_called_once_with(
        _SCOPE.platform,
        _SCOPE.chat_id,
        "startup_1",
        "out",
        "startup",
    )
    mock_platform.queue_delete_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_global_clear_precedes_concurrent_startup_notice_publication(
    messaging_store_factory: MessagingStoreFactory,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    tmp_path: Path,
) -> None:
    store = await messaging_store_factory(storage_path=str(tmp_path / "sessions.json"))
    workflow = MessagingWorkflow(
        mock_platform,
        mock_cli_manager,
        store,
        platform_name="telegram",
        voice_cancellation=mock_platform,
    )
    clear_started = asyncio.Event()
    release_clear = asyncio.Event()

    async def clear_trees(
        scope: MessageScope,
        *,
        reason: CancellationReason,
        on_committed: Callable[[], None],
    ) -> CancellationResult:
        assert reason is CancellationReason.CLEAR
        clear_started.set()
        await release_clear.wait()
        on_committed()
        return CancellationResult()

    with patch.object(workflow.tree_queue, "clear_scope", side_effect=clear_trees):
        clear_task = asyncio.create_task(
            workflow.clear_chat(_SCOPE.platform, _SCOPE.chat_id)
        )
        await clear_started.wait()
        publish_task = asyncio.create_task(
            workflow.publish_startup_notice(_startup_notice())
        )
        await asyncio.sleep(0)
        mock_platform.queue_send_message.assert_not_awaited()

        release_clear.set()

        assert await clear_task == frozenset()
        await publish_task

    assert (
        await store.get_tracked_message_ids_for_chat(_SCOPE.platform, _SCOPE.chat_id)
    ) == ["msg_123"]
    mock_platform.queue_delete_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_clear_command_cannot_evict_startup_notice_at_managed_message_cap(
    messaging_store_factory: MessagingStoreFactory,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
    tmp_path: Path,
) -> None:
    store = await messaging_store_factory(
        storage_path=str(tmp_path / "sessions.json"),
        managed_message_cap=1,
    )
    workflow = MessagingWorkflow(
        mock_platform,
        mock_cli_manager,
        store,
        platform_name="telegram",
        voice_cancellation=mock_platform,
    )
    (
        await store.record_message_id(
            _SCOPE.platform,
            _SCOPE.chat_id,
            "100",
            "out",
            "startup",
        )
    )
    incoming = incoming_message_factory(
        text="/clear",
        chat_id=_SCOPE.chat_id,
        message_id="101",
    )

    await workflow.handle_message(incoming)

    mock_platform.queue_delete_messages.assert_awaited_once_with(
        _SCOPE.chat_id,
        ["101", "100"],
        fire_and_forget=False,
    )


@pytest.mark.asyncio
async def test_clear_chat_is_fully_scoped_to_the_invoking_chat(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    root_1 = incoming_message_factory(
        text="one",
        chat_id="chat_1",
        message_id="100",
    )
    root_2 = incoming_message_factory(
        text="two",
        chat_id="chat_2",
        message_id="200",
    )
    await handler.tree_queue.admit(root_1, "101")
    await handler.tree_queue.admit(root_2, "201")
    await _wait_for_idle(handler)
    mock_session_store.get_tracked_message_ids_for_chat.return_value = ["42"]

    message_ids = await handler.clear_chat("telegram", "chat_1")

    assert message_ids == frozenset({"42", "100", "101"})
    assert "200" not in message_ids
    assert handler.get_tree_count() == 1
    assert await handler.tree_queue.get_node(root_2.scope, "200") is not None
    mock_cli_manager.stop_all.assert_not_awaited()


@pytest.mark.asyncio
async def test_global_clear_cancels_and_deletes_only_current_chat_voices(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
) -> None:
    events: list[str] = []
    current = VoiceCancellationResult(
        scope=_SCOPE,
        voice_message_id="voice",
        status_message_id="voice_status",
        delete_message_ids=frozenset({"voice", "voice_status"}),
    )

    async def cancel_voices(scope: MessageScope) -> tuple[VoiceCancellationResult, ...]:
        assert not handler._state_lock.locked()
        assert scope == _SCOPE
        events.append("voices")
        return (current,)

    async def clear_trees(
        scope: MessageScope,
        *,
        reason: CancellationReason,
        on_committed: Callable[[], None],
    ) -> CancellationResult:
        assert reason is CancellationReason.CLEAR
        assert handler._state_lock.locked()
        events.append("trees")
        on_committed()
        return CancellationResult()

    mock_platform.cancel_pending_voices_in_scope.side_effect = cancel_voices
    mock_session_store.get_tracked_message_ids_for_chat.return_value = ["stored"]
    with patch.object(handler.tree_queue, "clear_scope", side_effect=clear_trees):
        message_ids = await handler.clear_chat("telegram", "chat_1")
    await asyncio.sleep(0)

    assert events == ["voices", "trees"]
    assert message_ids == frozenset({"stored", "voice", "voice_status"})
    assert "other_voice" not in message_ids
    assert "other_status" not in message_ids
    mock_platform.queue_edit_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_global_clear_reports_transaction_failure(
    handler: MessagingWorkflow, mock_session_store: MockMessagingStore
) -> None:
    mock_session_store.commit_trees.side_effect = OSError("write failed")
    with pytest.raises(OSError, match="write failed"):
        await handler.clear_chat("telegram", "chat_1")


@pytest.mark.asyncio
async def test_cancelled_global_clear_finishes_owned_transaction_before_propagating(
    handler: MessagingWorkflow,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    root = incoming_message_factory(text="work", message_id="100")
    await handler.tree_queue.admit(root, "101")
    await _wait_for_idle(handler)
    id_read_started = asyncio.Event()
    release_id_read = asyncio.Event()

    async def block_id_read(platform: str, chat_id: str) -> set[str]:
        id_read_started.set()
        await release_id_read.wait()
        return {"100", "101"}

    with patch.object(
        handler.tree_queue,
        "get_message_ids_for_chat",
        new=block_id_read,
    ):
        clear_task = asyncio.create_task(handler.clear_chat("telegram", root.chat_id))
        await id_read_started.wait()
        cancel_pending(clear_task)
        await asyncio.sleep(0)
        assert not clear_task.done()
        release_id_read.set()
        with pytest.raises(asyncio.CancelledError):
            await clear_task

    assert handler._clear_generations[_SCOPE] == 1
    assert handler.get_tree_count() == 0
    mock_cli_manager.stop_all.assert_not_awaited()


@pytest.mark.asyncio
async def test_clear_with_mention_uses_same_global_command(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_clear_chat_next = AsyncMock(return_value=frozenset())
    monkeypatch.setattr(handler, "clear_chat", mock_clear_chat_next)
    incoming = incoming_message_factory(
        text="/clear@MyBot",
        chat_id="chat_1",
        message_id="10",
    )

    await handler.handle_message(incoming)

    mock_clear_chat_next.assert_awaited_once_with("telegram", "chat_1")
    mock_platform.queue_delete_messages.assert_awaited_once_with(
        "chat_1",
        ["10"],
        fire_and_forget=False,
    )


@pytest.mark.asyncio
async def test_clear_continues_after_platform_delete_failure(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_clear_chat_next_next = AsyncMock(return_value=frozenset({"41", "42"}))
    monkeypatch.setattr(handler, "clear_chat", mock_clear_chat_next_next)
    mock_platform.queue_delete_messages.side_effect = RuntimeError(
        "platform rejected delete"
    )

    await handler.handle_message(
        incoming_message_factory(text="/clear", message_id="150")
    )

    mock_clear_chat_next_next.assert_awaited_once()
    mock_platform.queue_delete_messages.assert_awaited_once()


@pytest.mark.asyncio
async def test_reply_clear_status_preserves_prompt_and_persists_remaining_tree(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    root = incoming_message_factory(text="root", message_id="100")
    child = incoming_message_factory(
        text="child",
        message_id="102",
        reply_to_message_id="100",
    )
    await handler.tree_queue.admit(root, "101")
    await _wait_for_idle(handler)
    await handler.tree_queue.admit(child, "103", parent_reference_id="100")
    await _wait_for_idle(handler)
    mock_session_store.record_message_id.reset_mock()
    mock_session_store.forget_tracked_message_ids.reset_mock()
    deleted_ids: list[str] = []

    async def capture_delete(
        chat_id: object, message_ids: list[str], fire_and_forget: object = True
    ) -> None:
        deleted_ids.extend(message_ids)

    mock_platform.queue_delete_messages.side_effect = capture_delete
    await handler.handle_message(
        incoming_message_factory(
            text="/clear",
            message_id="150",
            reply_to_message_id="103",
        )
    )

    assert set(deleted_ids) == {"103", "150"}
    assert "102" not in deleted_ids
    assert "100" not in deleted_ids
    assert "101" not in deleted_ids
    cleared_prompt = await handler.tree_queue.get_node(root.scope, "102")
    assert cleared_prompt is not None
    assert cleared_prompt.state is MessageState.ERROR
    assert cleared_prompt.session_id is None
    assert await handler.tree_queue.get_node(root.scope, "100") is not None
    mock_session_store.record_message_id.assert_called_once_with(
        "telegram",
        "chat_1",
        "150",
        "in",
        "command",
    )
    mock_session_store.forget_tracked_message_ids.assert_called_once_with(
        "telegram",
        "chat_1",
        {"103", "150"},
    )


@pytest.mark.asyncio
async def test_reply_clear_unknown_reports_nothing_to_clear(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_session_store: MockMessagingStore,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    incoming = incoming_message_factory(
        text="/clear",
        message_id="150",
        reply_to_message_id="999",
    )

    await handler.handle_message(incoming)

    assert "Nothing to clear" in mock_platform.last_sent_text
    mock_session_store.record_message_id.assert_any_call(
        incoming.platform,
        incoming.chat_id,
        incoming.message_id,
        "in",
        "command",
    )


@pytest.mark.asyncio
async def test_reply_clear_root_removes_tree_snapshot(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    root = incoming_message_factory(text="root", message_id="100")
    await handler.tree_queue.admit(root, "101")
    await _wait_for_idle(handler)
    deleted_ids: list[str] = []

    async def capture_delete(
        chat_id: object, message_ids: list[str], fire_and_forget: object = True
    ) -> None:
        deleted_ids.extend(message_ids)

    mock_platform.queue_delete_messages.side_effect = capture_delete
    await handler.handle_message(
        incoming_message_factory(
            text="/clear",
            message_id="150",
            reply_to_message_id="100",
        )
    )

    assert set(deleted_ids) == {"100", "101", "150"}
    assert handler.get_tree_count() == 0


@pytest.mark.asyncio
async def test_late_cancelled_runner_cannot_save_or_render_after_chat_clear(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    started = asyncio.Event()

    async def blocking_start(
        *args: object, **kwargs: object
    ) -> AsyncIterator[JsonObject]:
        started.set()
        await asyncio.sleep(60)
        if False:
            yield {}

    session = MagicMock()
    session.start_task = blocking_start
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "pending_1",
        True,
    )
    await handler.handle_message(
        incoming_message_factory(text="work", message_id="100")
    )
    await started.wait()
    mock_platform.queue_edit_message.reset_mock()

    await handler.clear_chat("telegram", "chat_1")

    mock_platform.queue_edit_message.assert_not_awaited()
    assert handler.get_tree_count() == 0


@pytest.mark.asyncio
async def test_global_clear_removes_snapshot_saved_during_detach_window(
    messaging_store_factory: MessagingStoreFactory,
    tmp_path: Path,
    mock_platform: MockPlatform,
    mock_cli_manager: MockCliManager,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    runner_started = asyncio.Event()
    release_runner = asyncio.Event()
    id_read_started = asyncio.Event()
    release_id_read = asyncio.Event()

    async def finish_after_release(
        *args: object, **kwargs: object
    ) -> AsyncIterator[JsonObject]:
        runner_started.set()
        await release_runner.wait()
        yield {"type": "exit", "code": 0}

    session = MagicMock()
    session.start_task = finish_after_release
    mock_cli_manager.get_or_create_session.return_value = (
        session,
        "session_1",
        False,
    )
    mock_platform.queue_send_message.return_value = "status-new"
    store_path = tmp_path / "sessions.json"
    store = await messaging_store_factory(storage_path=str(store_path))
    workflow = MessagingWorkflow(
        mock_platform,
        mock_cli_manager,
        store,
        platform_name="telegram",
    )
    incoming = incoming_message_factory(text="work", message_id="new")
    await workflow.handle_message(incoming)
    await runner_started.wait()

    get_ids = workflow.tree_queue.get_message_ids_for_chat

    async def block_id_read(platform: str, chat_id: str) -> set[str]:
        id_read_started.set()
        await release_id_read.wait()
        return await get_ids(platform, chat_id)

    try:
        with patch.object(
            workflow.tree_queue,
            "get_message_ids_for_chat",
            new=block_id_read,
        ):
            clear_task = asyncio.create_task(
                workflow.clear_chat("telegram", incoming.chat_id)
            )
            await id_read_started.wait()
            release_runner.set()
            await _wait_for_idle(workflow)

            assert not (await store.load_conversation_snapshot()).is_empty
            assert not (
                await (
                    await messaging_store_factory(storage_path=str(store_path))
                ).load_conversation_snapshot()
            ).is_empty
            release_id_read.set()
            await clear_task

        assert (await store.load_conversation_snapshot()).is_empty
        assert (
            await (
                await messaging_store_factory(storage_path=str(store_path))
            ).load_conversation_snapshot()
        ).is_empty
    finally:
        release_runner.set()
        release_id_read.set()
        await workflow.close()


@pytest.mark.asyncio
async def test_global_clear_invalidates_inflight_prompt_without_waiting_for_status(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    status_send_started = asyncio.Event()
    release_status_send = asyncio.Event()

    async def block_status_send(*args: object, **kwargs: object) -> str:
        status_send_started.set()
        await release_status_send.wait()
        return "status-new"

    mock_platform.queue_send_message.side_effect = block_status_send
    prompt_task = asyncio.create_task(
        handler.handle_message(
            incoming_message_factory(text="new prompt", message_id="new")
        )
    )
    await status_send_started.wait()
    clear_task = asyncio.create_task(handler.clear_chat("telegram", "chat_1"))

    try:
        await asyncio.wait_for(clear_task, timeout=1)
        release_status_send.set()
        await prompt_task
        assert handler.get_tree_count() == 0
        mock_platform.queue_delete_messages.assert_awaited_once_with(
            "chat_1",
            ["status-new"],
            fire_and_forget=False,
        )
    finally:
        release_status_send.set()
        if not prompt_task.done():
            _ = prompt_task.cancel()
        if not clear_task.done():
            _ = clear_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_message_id", "expected_deleted_ids"),
    [
        ("101", {"100", "101", "150"}),
        (None, {"100", "150"}),
    ],
)
async def test_reply_clear_pending_voice_cancels_and_reports(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
    status_message_id: str | None,
    expected_deleted_ids: set[str],
) -> None:
    delete_message_ids = {"100"}
    if status_message_id is not None:
        delete_message_ids.add(status_message_id)
    mock_clear_reply = AsyncMock(
        return_value=ReplyClearResult(
            delete_message_ids=frozenset(delete_message_ids),
            tree_matched=False,
        )
    )
    monkeypatch.setattr(handler, "clear_reply", mock_clear_reply)
    deleted_ids: list[str] = []

    async def capture_delete(
        chat_id: object, message_ids: list[str], fire_and_forget: object = True
    ) -> None:
        deleted_ids.extend(message_ids)

    mock_platform.queue_delete_messages.side_effect = capture_delete
    incoming = incoming_message_factory(
        text="/clear",
        message_id="150",
        reply_to_message_id="100",
    )

    await handler.handle_message(incoming)

    mock_clear_reply.assert_awaited_once_with(incoming.scope, "100")
    assert set(deleted_ids) == expected_deleted_ids
    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_clear_deletes_owned_result_ids(
    monkeypatch: pytest.MonkeyPatch,
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
    incoming_message_factory: IncomingMessageFactory,
) -> None:
    mock_clear_reply_next = AsyncMock(
        return_value=ReplyClearResult(
            delete_message_ids=frozenset({"tree_status"}),
            tree_matched=True,
        )
    )
    monkeypatch.setattr(handler, "clear_reply", mock_clear_reply_next)
    deleted_ids: list[str] = []

    async def capture_delete(
        _chat_id, message_ids: list[str], fire_and_forget: object = True
    ) -> None:
        deleted_ids.extend(message_ids)

    mock_platform.queue_delete_messages.side_effect = capture_delete
    incoming = incoming_message_factory(
        text="/clear",
        message_id="clear",
        reply_to_message_id="voice",
    )

    await handler.handle_message(incoming)

    mock_clear_reply_next.assert_awaited_once_with(incoming.scope, "voice")
    assert set(deleted_ids) == {
        "tree_status",
        "clear",
    }
    assert "voice" not in deleted_ids
    mock_platform.queue_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_clear_joins_voice_then_unions_authoritative_branch_ids(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
) -> None:
    events: list[str] = []

    async def cancel_voice(*_args) -> VoiceCancellationResult:
        events.append("voice")
        return VoiceCancellationResult(
            scope=_SCOPE,
            voice_message_id="voice",
            status_message_id="voice_status",
            delete_message_ids=frozenset({"voice", "voice_status"}),
        )

    branch = MessageSubtreeRemovalResult(
        cancellation=CancellationResult(),
        removed_tree_identity=None,
        delete_message_ids=frozenset({"tree_status"}),
        tree_matched=True,
    )
    mock_platform.cancel_pending_voice.side_effect = cancel_voice
    with patch.object(
        handler.tree_queue,
        "remove_message_subtree",
        new_callable=AsyncMock,
        return_value=branch,
    ) as remove_message_subtree:
        result = await handler.clear_reply(_SCOPE, "voice")
    await asyncio.sleep(0)

    assert result == ReplyClearResult(
        delete_message_ids=frozenset({"voice", "voice_status", "tree_status"}),
        tree_matched=True,
    )
    assert events == ["voice"]
    remove_message_subtree.assert_awaited_once_with(
        _SCOPE,
        "voice",
        reason=CancellationReason.CLEAR,
    )
    mock_platform.queue_edit_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancelled_reply_clear_finishes_voice_only_owner_after_lock_wait(
    handler: MessagingWorkflow,
    mock_platform: MockPlatform,
) -> None:
    voice_returned = asyncio.Event()

    async def cancel_voice(*_args) -> VoiceCancellationResult:
        voice_returned.set()
        return VoiceCancellationResult(
            scope=_SCOPE,
            voice_message_id="voice",
            status_message_id="voice_status",
            delete_message_ids=frozenset({"voice", "voice_status"}),
        )

    mock_platform.cancel_pending_voice.side_effect = cancel_voice
    remove_subtree = AsyncMock(
        return_value=MessageSubtreeRemovalResult(
            cancellation=CancellationResult(),
            removed_tree_identity=None,
            delete_message_ids=frozenset(),
            tree_matched=False,
        )
    )
    with patch.object(
        handler.tree_queue,
        "remove_message_subtree",
        remove_subtree,
    ):
        async with handler._state_lock:
            clear_task = asyncio.create_task(handler.clear_reply(_SCOPE, "voice"))
            await voice_returned.wait()
            await asyncio.sleep(0)
            cancel_pending(clear_task)
            await asyncio.sleep(0)

            assert not clear_task.done()
        with pytest.raises(asyncio.CancelledError):
            await clear_task
    await asyncio.sleep(0)

    remove_subtree.assert_awaited_once_with(
        _SCOPE,
        "voice",
        reason=CancellationReason.CLEAR,
    )
    mock_platform.queue_edit_message.assert_not_awaited()
