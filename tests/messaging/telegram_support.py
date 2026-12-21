"""Shared Telegram fixtures for the platform and delivery tests."""

from collections.abc import Sequence
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from telegram import Chat, Message, MessageEntity, PhotoSize, Update, User, Voice
from telegram.ext import BaseHandler, ContextTypes

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.platforms.telegram import TelegramRuntime
from free_claude_code.messaging.voice import Transcriber


class MockBot:
    def __init__(self) -> None:
        self.send_message = AsyncMock()
        self.edit_message_text = AsyncMock()
        self.delete_messages = AsyncMock()
        self.delete_message = AsyncMock()


async def connected_bot(platform: TelegramRuntime) -> MockBot:
    bot = MockBot()
    await start_telegram(platform, MagicMock(bot=bot, updater=None))
    return bot


type TelegramHandler = BaseHandler[Update, ContextTypes.DEFAULT_TYPE, None]


async def start_telegram(
    platform: TelegramRuntime, application: MagicMock | None = None
) -> list[TelegramHandler]:
    """Keep the SDK's real handler registrations while replacing network startup."""
    handlers: list[TelegramHandler] = []
    if application is None:
        application = MagicMock(updater=None)
    application.add_handler = handlers.append
    application.initialize = AsyncMock()
    application.start = AsyncMock()
    with (
        patch("free_claude_code.messaging.platforms.telegram.HTTPXRequest"),
        patch(
            "telegram.ext.Application.builder",
            return_value=MockApplicationBuilder(application),
        ),
    ):
        await platform.start()
    return handlers


async def dispatch(
    handlers: list[TelegramHandler], update: Update, context: MagicMock | None = None
) -> bool:
    """Match the first registered handler, like the single Telegram handler group."""
    for handler in handlers:
        match = handler.check_update(update)
        if match is not None and match is not False:
            await handler.callback(
                update, context if context is not None else MagicMock()
            )
            return True
    return False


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
    caption: str | None = None,
) -> Update:
    entities: list[MessageEntity] = []
    if text is not None and text.startswith("/"):
        entities.append(
            MessageEntity(MessageEntity.BOT_COMMAND, 0, len(text.split()[0]))
        )
    message = Message(
        entities=entities,
        message_id=message_id,
        date=datetime(2025, 1, 1, tzinfo=UTC),
        chat=Chat(id=chat_id, type="private"),
        from_user=User(id=user_id, first_name="Alice", is_bot=False),
        text=text,
        voice=voice,
        photo=photo,
        caption=caption,
    )
    if len(entities) > 0:
        message.set_bot(MagicMock(username="test_bot"))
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
