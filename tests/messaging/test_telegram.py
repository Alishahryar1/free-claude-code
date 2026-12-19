from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import Message, Voice
from telegram.error import TelegramError

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.models import IncomingMessage
from free_claude_code.messaging.platforms.telegram import TelegramRuntime
from free_claude_code.messaging.voice import Transcriber
from tests.messaging.telegram_support import (
    MockApplicationBuilder,
    telegram_runtime,
    telegram_update,
)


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


@pytest.fixture
def telegram_platform() -> TelegramRuntime:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="test_token", allowed_user_id="12345")
        return platform


def test_telegram_platform_init_no_token() -> None:
    with patch.dict("os.environ", {}, clear=True):
        platform = telegram_runtime(bot_token=None)
        assert platform.bot_token is None


@pytest.mark.asyncio
async def test_telegram_platform_start_success(
    monkeypatch: pytest.MonkeyPatch, telegram_platform: TelegramRuntime
) -> None:
    mock_send_message = AsyncMock()
    monkeypatch.setattr(telegram_platform.outbound, "send_message", mock_send_message)
    with patch("telegram.ext.Application.builder") as mock_builder:
        mock_app = MagicMock()
        mock_app.initialize = AsyncMock()
        mock_app.start = AsyncMock()
        mock_app.updater = MagicMock(start_polling=AsyncMock())

        mock_builder.return_value = MockApplicationBuilder(mock_app)

        await telegram_platform.start()

        assert telegram_platform._connected is True
        mock_app.initialize.assert_called_once()
        mock_app.start.assert_called_once()
        start = telegram_platform._limiter.start
        assert isinstance(start, MagicMock)
        start.assert_called_once_with()
        mock_send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_telegram_platform_start_with_proxy() -> None:
    limiter_start = MagicMock()
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(
            bot_token="test_token",
            allowed_user_id="12345",
            telegram_proxy_url="socks5://127.0.0.1:1080",
            limiter=MagicMock(spec=MessagingRateLimiter, start=limiter_start),
        )

    with (
        patch("telegram.ext.Application.builder") as mock_builder,
        patch(
            "free_claude_code.messaging.platforms.telegram.HTTPXRequest"
        ) as request_cls,
    ):
        mock_app = MagicMock()
        mock_app.initialize = AsyncMock()
        mock_app.start = AsyncMock()
        mock_app.updater = MagicMock(start_polling=AsyncMock())

        builder = MockApplicationBuilder(mock_app)
        mock_builder.return_value = builder
        request = MagicMock()
        update_request = MagicMock()
        request_cls.side_effect = [request, update_request]

        await platform.start()

        assert request_cls.call_count == 2
        request_cls.assert_any_call(
            connection_pool_size=8,
            connect_timeout=30.0,
            read_timeout=30.0,
            proxy="socks5://127.0.0.1:1080",
        )
        builder.request.assert_called_once_with(request)
        builder.get_updates_request.assert_called_once_with(update_request)
        assert platform._connected is True
        limiter_start.assert_called_once_with()


@pytest.mark.asyncio
async def test_telegram_platform_send_message_success(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = connected_bot(telegram_platform)
    mock_msg = MagicMock()
    mock_msg.message_id = 999
    mock_bot.send_message.return_value = mock_msg

    msg_id = await telegram_platform.outbound.send_message("chat_1", "hello")

    assert msg_id == "999"
    mock_bot.send_message.assert_called_once_with(
        chat_id="chat_1",
        text="hello",
        reply_to_message_id=None,
        parse_mode="MarkdownV2",
    )


@pytest.mark.asyncio
async def test_telegram_platform_edit_message_success(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = connected_bot(telegram_platform)

    await telegram_platform.outbound.edit_message("chat_1", "999", "new text")

    mock_bot.edit_message_text.assert_called_once_with(
        chat_id="chat_1", message_id=999, text="new text", parse_mode="MarkdownV2"
    )


@pytest.mark.asyncio
async def test_telegram_platform_delete_messages_uses_batch_api(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = connected_bot(telegram_platform)

    await telegram_platform.outbound.delete_messages("chat_1", ["1", "2", "bad"])

    mock_bot.delete_messages.assert_awaited_once_with(
        chat_id="chat_1",
        message_ids=[1, 2],
    )
    mock_bot.delete_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_telegram_platform_delete_messages_chunks_batch_api(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = connected_bot(telegram_platform)

    await telegram_platform.outbound.delete_messages(
        "chat_1",
        [str(i) for i in range(105)],
    )

    assert mock_bot.delete_messages.await_count == 2
    assert mock_bot.delete_messages.await_args_list[0].kwargs["message_ids"] == list(
        range(100)
    )
    assert mock_bot.delete_messages.await_args_list[1].kwargs["message_ids"] == list(
        range(100, 105)
    )


@pytest.mark.asyncio
async def test_telegram_platform_delete_messages_falls_back_without_batch(
    telegram_platform: TelegramRuntime,
) -> None:
    class BotWithoutBatch:
        def __init__(self) -> None:
            self.delete_message = AsyncMock()

    bot = BotWithoutBatch()
    telegram_platform._application = MagicMock(bot=bot)

    await telegram_platform.outbound.delete_messages("chat_1", ["1", "2"])

    assert bot.delete_message.await_args_list[0].kwargs == {
        "chat_id": "chat_1",
        "message_id": 1,
    }
    assert bot.delete_message.await_args_list[1].kwargs == {
        "chat_id": "chat_1",
        "message_id": 2,
    }


@pytest.mark.asyncio
async def test_telegram_platform_delete_messages_falls_back_after_batch_failure(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = connected_bot(telegram_platform)
    mock_bot.delete_messages.side_effect = RuntimeError("bulk failed")

    await telegram_platform.outbound.delete_messages("chat_1", ["1", "2"])

    mock_bot.delete_messages.assert_awaited_once_with(
        chat_id="chat_1",
        message_ids=[1, 2],
    )
    assert mock_bot.delete_message.await_args_list[0].kwargs == {
        "chat_id": "chat_1",
        "message_id": 1,
    }
    assert mock_bot.delete_message.await_args_list[1].kwargs == {
        "chat_id": "chat_1",
        "message_id": 2,
    }


@pytest.mark.asyncio
async def test_telegram_platform_delete_messages_falls_back_after_swallowed_error(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = connected_bot(telegram_platform)
    mock_bot.delete_messages.side_effect = TelegramError("message can't be deleted")

    await telegram_platform.outbound.delete_messages("chat_1", ["1", "2"])

    mock_bot.delete_messages.assert_awaited_once_with(
        chat_id="chat_1",
        message_ids=[1, 2],
    )
    assert mock_bot.delete_message.await_args_list[0].kwargs == {
        "chat_id": "chat_1",
        "message_id": 1,
    }
    assert mock_bot.delete_message.await_args_list[1].kwargs == {
        "chat_id": "chat_1",
        "message_id": 2,
    }


@pytest.mark.asyncio
async def test_telegram_platform_single_delete_still_swallows_known_error(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = connected_bot(telegram_platform)
    mock_bot.delete_message.side_effect = TelegramError("message can't be deleted")

    await telegram_platform.outbound.delete_message("chat_1", "1")

    mock_bot.delete_message.assert_awaited_once_with(
        chat_id="chat_1",
        message_id=1,
    )


@pytest.mark.asyncio
async def test_telegram_platform_queue_send_message(
    monkeypatch: pytest.MonkeyPatch, telegram_platform: TelegramRuntime
) -> None:
    mock_limiter = telegram_platform._limiter
    mock_enqueue = AsyncMock(return_value="message")
    monkeypatch.setattr(mock_limiter, "enqueue", mock_enqueue)

    await telegram_platform.outbound.queue_send_message(
        "chat_1", "hello", fire_and_forget=False
    )

    mock_enqueue.assert_called_once()


@pytest.mark.asyncio
async def test_on_telegram_message_authorized(
    telegram_platform: TelegramRuntime,
) -> None:
    handler = AsyncMock()
    telegram_platform.on_message(handler)

    mock_update = telegram_update(12345, 6789, text="hello")
    await telegram_platform._on_telegram_message(mock_update, MagicMock())

    handler.assert_called_once()
    assert handler.call_args is not None
    incoming: object = handler.call_args.args[0]
    assert isinstance(incoming, IncomingMessage)
    assert incoming.text == "hello"


@pytest.mark.asyncio
async def test_on_telegram_message_unauthorized(
    telegram_platform: TelegramRuntime,
) -> None:
    handler = AsyncMock()
    telegram_platform.on_message(handler)

    mock_update = telegram_update(99999, 6789, text="hello")
    await telegram_platform._on_telegram_message(mock_update, MagicMock())

    handler.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_user_id", [None, "", "   ", "12345"])
@pytest.mark.parametrize("transcriber", [None, MagicMock(spec=Transcriber)])
async def test_telegram_ignores_everyone_but_the_allowed_user(
    allowed_user_id: str | None, transcriber: Transcriber | None
) -> None:
    platform = telegram_runtime(
        bot_token="test_token",
        allowed_user_id=allowed_user_id,
        transcriber=transcriber,
    )
    handler = AsyncMock()
    platform.on_message(handler)
    update = telegram_update(99999, 99999, text="/start")
    voice = telegram_update(99999, 99999, voice=Voice("f1", "v1", 1))

    with (
        patch.object(Message, "reply_text", new_callable=AsyncMock) as reply_text,
        patch.object(
            platform._voice_flow, "handle", new_callable=AsyncMock
        ) as handle_voice,
    ):
        await platform._on_telegram_message(update, MagicMock())
        await platform._on_start_command(update, MagicMock())
        await platform._on_telegram_voice(voice, MagicMock())

    handler.assert_not_awaited()
    handle_voice.assert_not_awaited()
    reply_text.assert_not_awaited()
