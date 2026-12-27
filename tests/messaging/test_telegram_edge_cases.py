import asyncio
from datetime import timedelta
from typing import Never
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import Message, PhotoSize
from telegram.error import NetworkError, RetryAfter, TelegramError

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.models import IncomingMessage
from tests.messaging.doubles import run_immediately
from tests.messaging.telegram_support import (
    MockApplicationBuilder,
    connected_bot,
    dispatch,
    start_telegram,
    telegram_runtime,
    telegram_update,
)


def test_telegram_platform_init_raises_when_dependency_missing() -> None:
    with (
        patch(
            "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", False
        ),
        pytest.raises(ImportError),
    ):
        _ = telegram_runtime(bot_token="x")


@pytest.mark.asyncio
async def test_telegram_platform_start_requires_token() -> None:
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True),
    ):
        platform = telegram_runtime(bot_token=None)
        with pytest.raises(ValueError):
            await platform.start()


@pytest.mark.asyncio
async def test_telegram_platform_quiesce_and_close_without_application() -> None:
    shutdown = AsyncMock()
    platform = telegram_runtime(
        "t", limiter=MagicMock(spec=MessagingRateLimiter, shutdown=shutdown)
    )
    await platform.quiesce()
    await platform.close()
    assert not platform.is_connected
    shutdown.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_telegram_close_cleans_up_partially_initialized_application() -> None:
    shutdown = AsyncMock()
    platform = telegram_runtime(
        "t", limiter=MagicMock(spec=MessagingRateLimiter, shutdown=shutdown)
    )
    updater_stop = AsyncMock()
    app_stop = AsyncMock()
    app_shutdown = AsyncMock()
    app = MagicMock(
        running=False,
        updater=MagicMock(running=False, stop=updater_stop),
        stop=app_stop,
        shutdown=app_shutdown,
        initialize=AsyncMock(side_effect=RuntimeError("initialization failed")),
    )
    with (
        patch("free_claude_code.messaging.platforms.telegram.HTTPXRequest"),
        patch(
            "telegram.ext.Application.builder", return_value=MockApplicationBuilder(app)
        ),
        pytest.raises(RuntimeError, match="initialization failed"),
    ):
        await platform.start()
    close = AsyncMock()
    with patch.object(platform.outbound, "close", close):
        await platform.quiesce()
        await platform.close()

    updater_stop.assert_not_awaited()
    app_stop.assert_not_awaited()
    close.assert_awaited_once_with()
    shutdown.assert_awaited_once_with()
    app_shutdown.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_step",
    [
        None,
        "updater.stop",
        "application.stop",
        "outbound.close",
        "limiter.shutdown",
        "application.shutdown",
    ],
)
async def test_telegram_shutdown_attempts_all_steps_in_order(
    failing_step: str | None,
) -> None:
    order: list[str] = []

    def step(name: str) -> AsyncMock:
        async def run() -> None:
            order.append(name)
            if name == failing_step:
                raise RuntimeError(name)

        return AsyncMock(side_effect=run)

    app = MagicMock(
        running=True,
        updater=MagicMock(
            running=True, start_polling=AsyncMock(), stop=step("updater.stop")
        ),
        stop=step("application.stop"),
        shutdown=step("application.shutdown"),
    )
    platform = telegram_runtime(
        "t",
        limiter=MagicMock(spec=MessagingRateLimiter, shutdown=step("limiter.shutdown")),
    )
    await start_telegram(platform, app)
    assert platform.is_connected
    if failing_step in ("updater.stop", "application.stop"):
        with pytest.raises(RuntimeError, match=failing_step):
            await platform.quiesce()
    else:
        await platform.quiesce()
    assert not platform.is_connected
    assert order == ["updater.stop", "application.stop"]

    with patch.object(platform.outbound, "close", step("outbound.close")):
        if failing_step in (
            "outbound.close",
            "limiter.shutdown",
            "application.shutdown",
        ):
            with pytest.raises(RuntimeError, match=failing_step):
                await platform.close()
        else:
            await platform.close()
    assert order == [
        "updater.stop",
        "application.stop",
        "outbound.close",
        "limiter.shutdown",
        "application.shutdown",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        NetworkError("Message is not modified"),
        TelegramError("message to edit not found"),
    ],
)
async def test_irrelevant_edit_failure_is_not_retried(error: TelegramError) -> None:
    platform = telegram_runtime("t")
    bot = await connected_bot(platform)
    bot.edit_message_text.side_effect = error
    await platform.outbound.edit_message("c", "1", "text")
    bot.edit_message_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_telegram_honors_retry_after_timedelta() -> None:
    platform = telegram_runtime("t")
    bot = await connected_bot(platform)
    bot.send_message.side_effect = [
        RetryAfter(retry_after=timedelta(seconds=2)),
        MagicMock(message_id=32),
    ]
    sleep = AsyncMock()
    with patch("asyncio.sleep", sleep):
        assert await platform.outbound.send_message("c", "hello") == "32"
    assert bot.send_message.await_count == 2
    sleep.assert_awaited_once_with(2)


@pytest.mark.asyncio
async def test_telegram_retries_invalid_markdown_as_plain_text() -> None:
    platform = telegram_runtime("t")
    bot = await connected_bot(platform)
    bot.send_message.side_effect = [
        TelegramError("Can't parse entities: bad markdown"),
        MagicMock(message_id=21),
    ]
    assert await platform.outbound.send_message("c", "*star") == "21"
    assert [call.kwargs["parse_mode"] for call in bot.send_message.await_args_list] == [
        "MarkdownV2",
        None,
    ]


@pytest.mark.asyncio
async def test_queue_send_message_uses_required_limiter() -> None:
    enqueue = AsyncMock(side_effect=run_immediately)
    platform = telegram_runtime(
        "t", limiter=MagicMock(spec=MessagingRateLimiter, enqueue=enqueue)
    )
    bot = await connected_bot(platform)
    bot.send_message.return_value = MagicMock(message_id=1)
    assert (
        await platform.outbound.queue_send_message("c", "t", fire_and_forget=False)
        == "1"
    )
    enqueue.assert_awaited_once()
    bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_queue_edit_message_uses_required_limiter() -> None:
    enqueue = AsyncMock(side_effect=run_immediately)
    platform = telegram_runtime(
        "t", limiter=MagicMock(spec=MessagingRateLimiter, enqueue=enqueue)
    )
    bot = await connected_bot(platform)
    await platform.outbound.queue_edit_message("c", "1", "t", fire_and_forget=False)
    enqueue.assert_awaited_once()
    bot.edit_message_text.assert_awaited_once()


def test_fire_and_forget_non_coroutine_uses_ensure_future(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")

        ef = MagicMock()
        monkeypatch.setattr(asyncio, "ensure_future", ef)

        platform.outbound.fire_and_forget(MagicMock())
        ef.assert_called_once()


@pytest.mark.asyncio
async def test_on_start_command_replies_and_forwards() -> None:
    platform = telegram_runtime("t", allowed_user_id="12345")
    handler = AsyncMock()
    platform.on_message(handler)
    handlers = await start_telegram(platform)
    update = telegram_update(12345, 6789, text="/start")
    reply = AsyncMock()
    with patch.object(Message, "reply_text", reply):
        assert await dispatch(handlers, update)
    reply.assert_awaited_once()
    handler.assert_awaited_once()


@pytest.mark.asyncio
async def test_on_telegram_message_handler_error_sends_error_message() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t", allowed_user_id="123")
        with patch.object(
            platform.outbound, "send_message", new_callable=AsyncMock
        ) as mock_send:

            async def _boom(_incoming: IncomingMessage) -> Never:
                raise RuntimeError("bad")

            platform.on_message(_boom)

            update = telegram_update(123, 456, message_id=7, text="hello")
            handlers = await start_telegram(platform)
            assert await dispatch(handlers, update)
            mock_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_telegram_start_retries_on_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter_start = MagicMock()
        platform = telegram_runtime(
            bot_token="token",
            allowed_user_id=None,
            limiter=MagicMock(spec=MessagingRateLimiter, start=limiter_start),
        )

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        with patch("telegram.ext.Application.builder") as mock_builder:
            mock_app = MagicMock()
            mock_app.initialize = AsyncMock(side_effect=[NetworkError("no"), None])
            mock_app.start = AsyncMock()
            mock_app.updater = None

            mock_builder.return_value = MockApplicationBuilder(mock_app)

            await platform.start()
            assert platform.is_connected is True
            assert mock_app.initialize.await_count == 2
            mock_app.start.assert_awaited_once_with()
            limiter_start.assert_called_once_with()


@pytest.mark.asyncio
async def test_telegram_polling_retry_does_not_restart_running_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter_start = MagicMock()
        platform = telegram_runtime(
            bot_token="token",
            allowed_user_id=None,
            limiter=MagicMock(spec=MessagingRateLimiter, start=limiter_start),
        )

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        with patch("telegram.ext.Application.builder") as mock_builder:
            mock_app = MagicMock()
            mock_app.initialize = AsyncMock()
            mock_app.start = AsyncMock()
            start_polling = AsyncMock(
                side_effect=[NetworkError("temporary polling failure"), None]
            )
            mock_app.updater = MagicMock(start_polling=start_polling)
            mock_builder.return_value = MockApplicationBuilder(mock_app)

            await platform.start()

            assert platform.is_connected is True
            mock_app.initialize.assert_awaited_once_with()
            mock_app.start.assert_awaited_once_with()
            assert start_polling.await_count == 2
            limiter_start.assert_called_once_with()


@pytest.mark.asyncio
async def test_edit_message_with_text_exceeding_4096_raises() -> None:
    """edit_message with text > 4096 raises TelegramError (BadRequest)."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        bot = await connected_bot(platform)
        bot.edit_message_text.side_effect = TelegramError(
            "Bad Request: message is too long"
        )
        with pytest.raises(TelegramError):
            await platform.outbound.edit_message("c", "1", "x" * 5000)


@pytest.mark.asyncio
async def test_edit_message_empty_string() -> None:
    """edit_message with empty string - Telegram accepts (no-op edit)."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        bot = await connected_bot(platform)
        await platform.outbound.edit_message("c", "1", "")
        bot.edit_message_text.assert_awaited_once_with(
            chat_id="c", message_id=1, text="", parse_mode="MarkdownV2"
        )


@pytest.mark.asyncio
async def test_send_message_empty_string() -> None:
    """send_message with empty string - Telegram may reject; we pass through."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        bot = await connected_bot(platform)
        bot.send_message.return_value = MagicMock(message_id=1)
        msg_id = await platform.outbound.send_message("c", "")
        assert msg_id == "1"
        bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_on_telegram_message_non_text_update_ignored() -> None:
    """Update with message.photo but no text returns early without calling handler."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t", allowed_user_id="123")
        handler = AsyncMock()
        platform.on_message(handler)

        update = telegram_update(
            123, 456, message_id=7, photo=[PhotoSize("photo", "p1", 8, 8)]
        )
        handlers = await start_telegram(platform)
        assert not await dispatch(handlers, update)
        handler.assert_not_called()
