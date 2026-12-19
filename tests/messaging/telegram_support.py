"""Shared Telegram fixtures for the platform and delivery tests."""

from collections.abc import Sequence
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, Mock

from telegram import Chat, Message, PhotoSize, Update, User, Voice

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.platforms.telegram import TelegramRuntime
from free_claude_code.messaging.voice import Transcriber


class MockBot:
    def __init__(self) -> None:
        self.send_message = AsyncMock()
        self.edit_message_text = AsyncMock()
        self.delete_messages = AsyncMock()
        self.delete_message = AsyncMock()


def connected_bot(platform: TelegramRuntime) -> MockBot:
    bot = MockBot()
    platform._application = MagicMock(bot=bot)
    return bot


class MockApplicationBuilder:
    def __init__(self, application: MagicMock) -> None:
        self.token = Mock(return_value=self)
        self.request = Mock(return_value=self)
        self.get_updates_request = Mock(return_value=self)
        self.build = Mock(return_value=application)


def telegram_update(
    user_id: int,
    chat_id: int,
    *,
    message_id: int = 1,
    text: str | None = None,
    voice: Voice | None = None,
    photo: Sequence[PhotoSize] | None = None,
) -> Update:
    message = Message(
        message_id=message_id,
        date=datetime(2025, 1, 1, tzinfo=UTC),
        chat=Chat(id=chat_id, type="private"),
        from_user=User(id=user_id, first_name="Alice", is_bot=False),
        text=text,
        voice=voice,
        photo=photo,
    )
    return Update(update_id=1, message=message)


def telegram_runtime(
    bot_token: str | None = None,
    allowed_user_id: str | None = None,
    *,
    telegram_proxy_url: str | None = None,
    limiter: MagicMock | None = None,
    transcriber: Transcriber | None = None,
    log_raw_messaging_content: bool = False,
    log_api_error_tracebacks: bool = False,
) -> TelegramRuntime:
    return TelegramRuntime(
        bot_token,
        allowed_user_id,
        limiter=limiter
        if limiter is not None
        else MagicMock(spec=MessagingRateLimiter),
        transcriber=transcriber,
        telegram_proxy_url=telegram_proxy_url,
        log_raw_messaging_content=log_raw_messaging_content,
        log_api_error_tracebacks=log_api_error_tracebacks,
    )
