from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import Message, PhotoSize, Voice
from telegram.error import TelegramError

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.models import IncomingMessage
from free_claude_code.messaging.platforms.telegram import TelegramRuntime
from free_claude_code.messaging.platforms.voice_flow import VoiceNoteFlow
from free_claude_code.messaging.voice import Transcriber
from tests.messaging.telegram_support import (
    MockApplicationBuilder,
    connected_bot,
    dispatch,
    start_telegram,
    telegram_runtime,
    telegram_update,
)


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
async def test_telegram_platform_start_success(monkeypatch: pytest.MonkeyPatch) -> None:
    start = MagicMock()
    telegram_platform = telegram_runtime(
        "test_token", "12345", limiter=MagicMock(spec=MessagingRateLimiter, start=start)
    )
    mock_send_message = AsyncMock()
    monkeypatch.setattr(telegram_platform.outbound, "send_message", mock_send_message)
    with patch("telegram.ext.Application.builder") as mock_builder:
        mock_app = MagicMock()
        mock_app.initialize = AsyncMock()
        mock_app.start = AsyncMock()
        mock_app.updater = MagicMock(start_polling=AsyncMock())

        mock_builder.return_value = MockApplicationBuilder(mock_app)

        await telegram_platform.start()

        assert telegram_platform.is_connected is True
        mock_app.initialize.assert_called_once()
        mock_app.start.assert_called_once()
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
        assert platform.is_connected is True
        limiter_start.assert_called_once_with()


@pytest.mark.asyncio
async def test_telegram_platform_send_message_success(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = await connected_bot(telegram_platform)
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
    mock_bot = await connected_bot(telegram_platform)

    await telegram_platform.outbound.edit_message("chat_1", "999", "new text")

    mock_bot.edit_message_text.assert_called_once_with(
        chat_id="chat_1", message_id=999, text="new text", parse_mode="MarkdownV2"
    )


@pytest.mark.asyncio
async def test_telegram_platform_delete_messages_uses_batch_api(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = await connected_bot(telegram_platform)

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
    mock_bot = await connected_bot(telegram_platform)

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
    await start_telegram(telegram_platform, MagicMock(bot=bot, updater=None))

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
    mock_bot = await connected_bot(telegram_platform)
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
    mock_bot = await connected_bot(telegram_platform)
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
    mock_bot = await connected_bot(telegram_platform)
    mock_bot.delete_message.side_effect = TelegramError("message can't be deleted")

    await telegram_platform.outbound.delete_message("chat_1", "1")

    mock_bot.delete_message.assert_awaited_once_with(
        chat_id="chat_1",
        message_id=1,
    )


@pytest.mark.asyncio
async def test_telegram_platform_queue_send_message() -> None:
    mock_enqueue = AsyncMock(return_value="message")
    telegram_platform = telegram_runtime(
        "test_token",
        "12345",
        limiter=MagicMock(spec=MessagingRateLimiter, enqueue=mock_enqueue),
    )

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
    handlers = await start_telegram(telegram_platform)
    assert await dispatch(handlers, mock_update)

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
    handlers = await start_telegram(telegram_platform)
    assert await dispatch(handlers, mock_update)

    handler.assert_not_called()


@pytest.mark.asyncio
async def test_telegram_platform_send_photo_success(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = AsyncMock()
    mock_msg = MagicMock()
    mock_msg.message_id = 42
    mock_bot.send_photo.return_value = mock_msg

    telegram_platform._application = MagicMock()
    telegram_platform._application.bot = mock_bot

    msg_id = await telegram_platform.outbound.send_photo(
        "chat_1", "file_id_123", caption="Nice pic"
    )

    assert msg_id == "42"
    mock_bot.send_photo.assert_awaited_once_with(
        chat_id="chat_1",
        photo="file_id_123",
        reply_to_message_id=None,
        caption="Nice pic",
    )


@pytest.mark.asyncio
async def test_telegram_platform_queue_send_photo(
    monkeypatch: pytest.MonkeyPatch, telegram_platform: TelegramRuntime
) -> None:
    mock_limiter = telegram_platform._limiter
    mock_enqueue = AsyncMock(return_value="photo_message")
    monkeypatch.setattr(mock_limiter, "enqueue", mock_enqueue)

    await telegram_platform.outbound.queue_send_photo(
        "chat_1", "file_id_123", fire_and_forget=False
    )

    mock_enqueue.assert_called_once()


@pytest.mark.asyncio
async def test_on_telegram_photo_authorized(
    telegram_platform: TelegramRuntime,
) -> None:
    handler = AsyncMock()
    telegram_platform.on_message(handler)

    mock_update = MagicMock()
    mock_update.message.photo = [MagicMock(file_id="file_1")]
    mock_update.message.message_id = 5
    mock_update.effective_user.id = 12345
    mock_update.effective_chat.id = 6789
    mock_update.message.reply_to_message = None

    with patch.object(
        telegram_platform._image_flow, "handle", new_callable=AsyncMock
    ) as mock_handle:
        await telegram_platform._on_telegram_photo(mock_update, MagicMock())
        mock_handle.assert_awaited_once()
        handler.assert_not_called()


@pytest.mark.asyncio
async def test_on_telegram_photo_unauthorized(
    telegram_platform: TelegramRuntime,
) -> None:
    handler = AsyncMock()
    telegram_platform.on_message(handler)

    mock_update = MagicMock()
    mock_update.message.photo = [MagicMock(file_id="file_1")]
    mock_update.effective_user.id = 99999  # Unauthorized

    await telegram_platform._on_telegram_photo(mock_update, MagicMock())

    handler.assert_not_called()


@pytest.mark.asyncio
async def test_on_telegram_photo_no_message_ignored(
    telegram_platform: TelegramRuntime,
) -> None:
    handler = AsyncMock()
    telegram_platform.on_message(handler)

    mock_update = MagicMock()
    mock_update.message = None

    await telegram_platform._on_telegram_photo(mock_update, MagicMock())

    handler.assert_not_called()


@pytest.mark.asyncio
async def test_on_telegram_photo_with_caption(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_update = MagicMock()
    mock_update.message.photo = [MagicMock(file_id="file_1")]
    mock_update.message.caption = "What is in this photo?"
    mock_update.message.message_id = 5
    mock_update.effective_user.id = 12345
    mock_update.effective_chat.id = 6789
    mock_update.message.reply_to_message = None

    received: IncomingMessage | None = None

    async def capture_handler(incoming: IncomingMessage) -> None:
        nonlocal received
        received = incoming

    telegram_platform.on_message(capture_handler)

    async def fake_handle(request, *, message_handler, **kwargs):
        await message_handler(
            IncomingMessage(
                text=request.caption or "[image]",
                chat_id=request.chat_id,
                user_id=request.user_id,
                message_id=request.message_id,
                platform=request.platform,
                image_path=None,
                image_file_id=request.file_id,
                image_mime_type=request.mime_type,
            )
        )

    with patch.object(
        telegram_platform._image_flow, "handle", new_callable=AsyncMock
    ) as mock_handle:
        mock_handle.side_effect = fake_handle
        await telegram_platform._on_telegram_photo(mock_update, MagicMock())

    assert received is not None
    assert received.text == "What is in this photo?"


@pytest.mark.asyncio
async def test_on_telegram_photo_handler_error_sends_error_message(
    telegram_platform: TelegramRuntime,
) -> None:
    update = telegram_update(12345, 6789, photo=[PhotoSize("file_1", "pf", 8, 8)])

    async def boom(_incoming: IncomingMessage) -> None:
        raise RuntimeError("boom")

    telegram_platform.on_message(boom)
    get_file = AsyncMock(return_value=MagicMock(download_to_drive=AsyncMock()))
    context = MagicMock(bot=MagicMock(get_file=get_file))
    handlers = await start_telegram(telegram_platform)
    with (
        patch.object(
            telegram_platform.outbound,
            "queue_send_message",
            new=AsyncMock(return_value="status"),
        ),
        patch.object(
            telegram_platform.outbound, "queue_delete_messages", new_callable=AsyncMock
        ) as delete_status,
        patch.object(
            telegram_platform.outbound, "send_message", new_callable=AsyncMock
        ) as send_error,
    ):
        assert await dispatch(handlers, update, context)

    get_file.assert_awaited_once_with("file_1")
    delete_status.assert_awaited_once_with("6789", ["status"])
    send_error.assert_awaited_once()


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
        patch.object(VoiceNoteFlow, "handle", new_callable=AsyncMock) as handle_voice,
    ):
        handlers = await start_telegram(platform)
        assert await dispatch(handlers, telegram_update(99999, 99999, text="hello"))
        assert await dispatch(handlers, update)
        assert await dispatch(handlers, voice)

    handler.assert_not_awaited()
    handle_voice.assert_not_awaited()
    reply_text.assert_not_awaited()
