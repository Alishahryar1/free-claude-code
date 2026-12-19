import asyncio
from collections.abc import Awaitable, Callable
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
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter_shutdown = AsyncMock()
        platform = telegram_runtime(
            bot_token="t",
            limiter=MagicMock(spec=MessagingRateLimiter, shutdown=limiter_shutdown),
        )
        platform._application = None
        platform._connected = True
        await platform.quiesce()
        await platform.close()
        assert platform.is_connected is False
        limiter_shutdown.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_telegram_close_cleans_up_partially_initialized_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter_shutdown = AsyncMock()
        platform = telegram_runtime(
            bot_token="t",
            limiter=MagicMock(spec=MessagingRateLimiter, shutdown=limiter_shutdown),
        )
        updater_stop = AsyncMock()
        app_stop = AsyncMock()
        shutdown = AsyncMock()
        platform._application = MagicMock(
            running=False,
            updater=MagicMock(running=False, stop=updater_stop),
            stop=app_stop,
            shutdown=shutdown,
        )
        mock_close = AsyncMock()
        monkeypatch.setattr(platform.outbound, "close", mock_close)

        await platform.quiesce()
        await platform.close()

        updater_stop.assert_not_awaited()
        app_stop.assert_not_awaited()
        mock_close.assert_awaited_once_with()
        limiter_shutdown.assert_awaited_once_with()
        shutdown.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_telegram_two_phase_lifecycle_drains_before_delivery_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        order: list[str] = []
        platform._application = MagicMock(
            running=True,
            updater=MagicMock(
                running=True,
                stop=AsyncMock(side_effect=lambda: order.append("updater.stop")),
            ),
        )
        platform._application.stop = AsyncMock(
            side_effect=lambda: order.append("application.stop")
        )
        monkeypatch.setattr(
            platform.outbound,
            "close",
            AsyncMock(side_effect=lambda: order.append("outbound.close")),
        )
        monkeypatch.setattr(
            platform._limiter,
            "shutdown",
            AsyncMock(side_effect=lambda: order.append("limiter.shutdown")),
        )
        platform._application.shutdown = AsyncMock(
            side_effect=lambda: order.append("application.shutdown")
        )

        await platform.quiesce()
        assert order == ["updater.stop", "application.stop"]

        await platform.close()

        assert order == [
            "updater.stop",
            "application.stop",
            "outbound.close",
            "limiter.shutdown",
            "application.shutdown",
        ]
        assert platform.is_connected is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_step",
    ["updater.stop", "application.stop"],
)
async def test_telegram_quiesce_attempts_all_steps_after_failure(
    monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        order: list[str] = []

        async def record(step: str) -> None:
            order.append(step)
            if step == failing_step:
                raise RuntimeError(step)

        def action(step: str) -> Callable[[], Awaitable[None]]:
            async def run() -> None:
                await record(step)

            return run

        platform._application = MagicMock(
            running=True,
            updater=MagicMock(
                running=True, stop=AsyncMock(side_effect=action("updater.stop"))
            ),
        )
        platform._application.stop = AsyncMock(side_effect=action("application.stop"))
        monkeypatch.setattr(
            platform.outbound, "close", AsyncMock(side_effect=action("outbound.close"))
        )
        monkeypatch.setattr(
            platform._limiter,
            "shutdown",
            AsyncMock(side_effect=action("limiter.shutdown")),
        )
        platform._application.shutdown = AsyncMock(
            side_effect=action("application.shutdown")
        )

        with pytest.raises(RuntimeError, match=failing_step):
            await platform.quiesce()

        assert order == ["updater.stop", "application.stop"]
        assert platform.is_connected is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_step",
    ["outbound.close", "limiter.shutdown", "application.shutdown"],
)
async def test_telegram_close_attempts_all_steps_after_failure(
    monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        order: list[str] = []

        async def record(step: str) -> None:
            order.append(step)
            if step == failing_step:
                raise RuntimeError(step)

        def action(step: str) -> Callable[[], Awaitable[None]]:
            async def run() -> None:
                await record(step)

            return run

        platform._application = MagicMock()
        platform._application.shutdown = AsyncMock(
            side_effect=action("application.shutdown")
        )
        monkeypatch.setattr(
            platform.outbound, "close", AsyncMock(side_effect=action("outbound.close"))
        )
        monkeypatch.setattr(
            platform._limiter,
            "shutdown",
            AsyncMock(side_effect=action("limiter.shutdown")),
        )

        with pytest.raises(RuntimeError, match=failing_step):
            await platform.close()

        assert order == [
            "outbound.close",
            "limiter.shutdown",
            "application.shutdown",
        ]


@pytest.mark.asyncio
async def test_with_retry_returns_none_when_message_not_modified_network_error() -> (
    None
):
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")

        async def _f(_parse_mode: str | None = None) -> Never:
            raise NetworkError("Message is not modified")

        assert await platform.outbound._with_retry(_f) is None


@pytest.mark.asyncio
async def test_with_retry_retries_network_error_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        calls = {"n": 0}

        async def _f(_parse_mode: str | None = None) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise NetworkError("temporary")
            return "ok"

        assert await platform.outbound._with_retry(_f) == "ok"
        assert calls["n"] == 2


@pytest.mark.asyncio
async def test_with_retry_honors_retry_after_timedelta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        calls = {"n": 0}

        async def _f(_parse_mode: str | None = None) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RetryAfter(retry_after=timedelta(seconds=0.01))
            return "ok"

        assert await platform.outbound._with_retry(_f) == "ok"
        assert calls["n"] == 2


@pytest.mark.asyncio
async def test_with_retry_drops_parse_mode_on_markdown_entity_error() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")

        calls = []

        async def _f(parse_mode: str | None = None) -> str:
            calls.append(parse_mode)
            if len(calls) == 1:
                raise TelegramError("Can't parse entities: bad markdown")
            return "ok"

        assert await platform.outbound._with_retry(_f, parse_mode="MarkdownV2") == "ok"
        assert calls == ["MarkdownV2", None]


@pytest.mark.asyncio
async def test_with_retry_can_raise_known_message_errors_for_bulk_fallback() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")

        async def _f(_parse_mode: str | None = None) -> Never:
            raise TelegramError("message can't be deleted")

        with pytest.raises(TelegramError):
            await platform.outbound._with_retry(
                _f,
                suppress_known_message_errors=False,
            )


@pytest.mark.asyncio
async def test_queue_send_message_uses_required_limiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        platform._application = MagicMock()
        mock_msg = MagicMock()
        mock_msg.message_id = 1
        platform._application.bot = AsyncMock()
        platform._application.bot.send_message = AsyncMock(return_value=mock_msg)

        mock_enqueue = AsyncMock(side_effect=run_immediately)
        monkeypatch.setattr(platform._limiter, "enqueue", mock_enqueue)
        assert (
            await platform.outbound.queue_send_message("c", "t", fire_and_forget=False)
            == "1"
        )
        mock_enqueue.assert_awaited_once()
        platform._application.bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_queue_edit_message_uses_required_limiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        platform._application = MagicMock()
        platform._application.bot = AsyncMock()
        platform._application.bot.edit_message_text = AsyncMock()

        mock_enqueue_next = AsyncMock(side_effect=run_immediately)
        monkeypatch.setattr(platform._limiter, "enqueue", mock_enqueue_next)
        await platform.outbound.queue_edit_message("c", "1", "t", fire_and_forget=False)
        mock_enqueue_next.assert_awaited_once()
        platform._application.bot.edit_message_text.assert_awaited_once()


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
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t", allowed_user_id="12345")
        with patch.object(
            platform, "_on_telegram_message", new_callable=AsyncMock
        ) as mock_msg:
            update = telegram_update(12345, 6789, text="/start")
            with patch.object(
                Message, "reply_text", new_callable=AsyncMock
            ) as reply_text:
                await platform._on_start_command(update, MagicMock())
            reply_text.assert_awaited_once()
            mock_msg.assert_awaited_once()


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
            await platform._on_telegram_message(update, MagicMock())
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
        platform._application = MagicMock()
        platform._application.bot = AsyncMock()
        platform._application.bot.edit_message_text = AsyncMock(
            side_effect=TelegramError("Bad Request: message is too long")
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
        platform._application = MagicMock()
        platform._application.bot = AsyncMock()
        platform._application.bot.edit_message_text = AsyncMock()

        await platform.outbound.edit_message("c", "1", "")
        platform._application.bot.edit_message_text.assert_awaited_once_with(
            chat_id="c", message_id=1, text="", parse_mode="MarkdownV2"
        )


@pytest.mark.asyncio
async def test_send_message_empty_string() -> None:
    """send_message with empty string - Telegram may reject; we pass through."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")
        platform._application = MagicMock()
        mock_msg = MagicMock()
        mock_msg.message_id = 1
        platform._application.bot = AsyncMock()
        platform._application.bot.send_message = AsyncMock(return_value=mock_msg)

        msg_id = await platform.outbound.send_message("c", "")
        assert msg_id == "1"
        platform._application.bot.send_message.assert_awaited_once()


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
        await platform._on_telegram_message(update, MagicMock())
        handler.assert_not_called()


@pytest.mark.asyncio
async def test_with_retry_message_not_found_returns_none() -> None:
    """'message to edit not found' returns None without retry."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = telegram_runtime(bot_token="t")

        async def _f(_parse_mode: str | None = None) -> Never:
            raise TelegramError("message to edit not found")

        result = await platform.outbound._with_retry(_f)
        assert result is None
