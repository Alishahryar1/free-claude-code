"""Messaging test doubles with independently observable calls."""

import asyncio
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, Mock

from free_claude_code.messaging.trees import ConversationSnapshot


class MockCliSession:
    def __init__(self) -> None:
        self.start_task = Mock()
        self.is_busy = False


class MockCliManager:
    def __init__(self) -> None:
        self.get_or_create_session = AsyncMock()
        self.register_real_session_id = AsyncMock(return_value=True)
        self.stop_all = AsyncMock(return_value=None)
        self.remove_session = AsyncMock(return_value=True)
        self.get_stats = Mock(return_value={"active_sessions": 0})


class MockPlatform:
    def __init__(self) -> None:
        self.queue_send_message = AsyncMock(return_value="msg_123")
        self.queue_edit_message = AsyncMock(return_value=None)
        self.queue_delete_messages = AsyncMock(return_value=None)
        self.cancel_pending_voice = AsyncMock(return_value=None)
        self.cancel_all_pending_voices = AsyncMock(return_value=())
        self.cancel_pending_voices_in_scope = AsyncMock(return_value=())
        self.fire_and_forget = Mock(side_effect=asyncio.ensure_future)

    @property
    def last_sent_text(self) -> str:
        text: object = self.queue_send_message.call_args.args[1]
        assert isinstance(text, str)
        return text

    @property
    def edit_texts(self) -> list[str]:
        texts: list[str] = []
        for call in self.queue_edit_message.call_args_list:
            text: object = call.args[2]
            assert isinstance(text, str)
            texts.append(text)
        return texts

    @property
    def last_edit_text(self) -> str:
        text: object = self.queue_edit_message.call_args.args[2]
        assert isinstance(text, str)
        return text


class MockMessagingStore:
    def __init__(self) -> None:
        self.load_conversation_snapshot = AsyncMock(return_value=ConversationSnapshot())
        self.commit_trees = AsyncMock(return_value=None)
        self.record_message_id = AsyncMock(return_value=None)
        self.get_tracked_message_ids_for_chat = AsyncMock(return_value=[])
        self.forget_tracked_message_ids = AsyncMock(return_value=None)


async def run_immediately[T](
    operation: Callable[[], Awaitable[T]], dedup_key: str | None = None
) -> T:
    return await operation()
