import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import NetworkError, RetryAfter, TelegramError

from free_claude_code.messaging.voice import Transcriber
from tests.messaging.test_telegram import _mock_application_builder


def _limiter_mock() -> MagicMock:
    limiter = MagicMock()
    limiter.start = MagicMock()
    limiter.shutdown = AsyncMock()
    return limiter


def _telegram_runtime(
    bot_token: str | None = None,
    allowed_user_id: str | None = None,
    *,
    telegram_proxy_url: str | None = None,
    limiter: MagicMock | None = None,
    transcriber: Transcriber | None = None,
    log_raw_messaging_content: bool = False,
    log_api_error_tracebacks: bool = False,
):
    from free_claude_code.messaging.platforms.telegram import TelegramRuntime

    return TelegramRuntime(
        bot_token,
        allowed_user_id,
        limiter=limiter or _limiter_mock(),
        transcriber=transcriber,
        telegram_proxy_url=telegram_proxy_url,
        log_raw_messaging_content=log_raw_messaging_content,
        log_api_error_tracebacks=log_api_error_tracebacks,
    )


def test_telegram_platform_init_raises_when_dependency_missing() -> None:
    with (
        patch(
            "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", False
        ),
        pytest.raises(ImportError),
    ):
        _telegram_runtime(bot_token="x")


@pytest.mark.asyncio
async def test_telegram_platform_start_requires_token() -> None:
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True),
    ):
        platform = _telegram_runtime(bot_token=None)
        with pytest.raises(ValueError):
            await platform.start()


@pytest.mark.asyncio
async def test_telegram_platform_quiesce_and_close_without_application() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter = _limiter_mock()
        platform = _telegram_runtime(bot_token="t", limiter=limiter)
        platform._application = None
        platform._connected = True
        await platform.quiesce()
        await platform.close()
        assert platform.is_connected is False
        limiter.shutdown.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_telegram_close_cleans_up_partially_initialized_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter = _limiter_mock()
        platform = _telegram_runtime(bot_token="t", limiter=limiter)
        platform._application = MagicMock()
        platform._application.running = False
        platform._application.updater.running = False
        platform._application.updater.stop = AsyncMock()
        platform._application.stop = AsyncMock()
        platform._application.shutdown = AsyncMock()
        mock_close = AsyncMock()
        monkeypatch.setattr(platform.outbound, "close", mock_close)

        await platform.quiesce()
        await platform.close()

        platform._application.updater.stop.assert_not_awaited()
        platform._application.stop.assert_not_awaited()
        mock_close.assert_awaited_once_with()
        limiter.shutdown.assert_awaited_once_with()
        platform._application.shutdown.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_telegram_two_phase_lifecycle_drains_before_delivery_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = _telegram_runtime(bot_token="t")
        order: list[str] = []
        platform._application = MagicMock()
        platform._application.running = True
        platform._application.updater.running = True
        platform._application.updater.stop = AsyncMock(
            side_effect=lambda: order.append("updater.stop")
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
        platform = _telegram_runtime(bot_token="t")
        order: list[str] = []

        async def record(step: str) -> None:
            order.append(step)
            if step == failing_step:
                raise RuntimeError(step)

        def action(step: str):
            async def run() -> None:
                await record(step)

            return run

        platform._application = MagicMock()
        platform._application.running = True
        platform._application.updater.running = True
        platform._application.updater.stop = AsyncMock(
            side_effect=action("updater.stop")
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
        platform = _telegram_runtime(bot_token="t")
        order: list[str] = []

        async def record(step: str) -> None:
            order.append(step)
            if step == failing_step:
                raise RuntimeError(step)

        def action(step: str):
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
        platform = _telegram_runtime(bot_token="t")

        async def _f(_parse_mode: str | None = None):
            raise NetworkError("Message is not modified")

        assert await platform.outbound._with_retry(_f) is None


@pytest.mark.asyncio
async def test_with_retry_retries_network_error_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = _telegram_runtime(bot_token="t")

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        calls = {"n": 0}

        async def _f(_parse_mode: str | None = None):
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
        platform = _telegram_runtime(bot_token="t")

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        calls = {"n": 0}

        async def _f(_parse_mode: str | None = None):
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
        platform = _telegram_runtime(bot_token="t")

        calls = []

        async def _f(parse_mode: str | None = None):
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
        platform = _telegram_runtime(bot_token="t")

        async def _f(_parse_mode: str | None = None):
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
        platform = _telegram_runtime(bot_token="t")
        platform._application = MagicMock()
        mock_msg = MagicMock()
        mock_msg.message_id = 1
        platform._application.bot = AsyncMock()
        platform._application.bot.send_message = AsyncMock(return_value=mock_msg)

        async def enqueue(
            operation: Callable[[], Awaitable[object]], dedup_key: object = None
        ):
            return await operation()

        mock_enqueue = AsyncMock(side_effect=enqueue)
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
        platform = _telegram_runtime(bot_token="t")
        platform._application = MagicMock()
        platform._application.bot = AsyncMock()
        platform._application.bot.edit_message_text = AsyncMock()

        async def enqueue(
            operation: Callable[[], Awaitable[object]], dedup_key: object = None
        ):
            return await operation()

        mock_enqueue_next = AsyncMock(side_effect=enqueue)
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
        platform = _telegram_runtime(bot_token="t")

        ef = MagicMock()
        monkeypatch.setattr(asyncio, "ensure_future", ef)

        platform.outbound.fire_and_forget(MagicMock())
        ef.assert_called_once()


@pytest.mark.asyncio
async def test_on_start_command_replies_and_forwards() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = _telegram_runtime(bot_token="t")
        with patch.object(
            platform, "_on_telegram_message", new_callable=AsyncMock
        ) as mock_msg:
            update = MagicMock()
            update.message.reply_text = AsyncMock()

            await platform._on_start_command(update, MagicMock())
            update.message.reply_text.assert_awaited_once()
            mock_msg.assert_awaited_once()


@pytest.mark.asyncio
async def test_on_telegram_message_handler_error_sends_error_message() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = _telegram_runtime(bot_token="t", allowed_user_id="123")
        with patch.object(
            platform.outbound, "send_message", new_callable=AsyncMock
        ) as mock_send:

            async def _boom(_incoming):
                raise RuntimeError("bad")

            platform.on_message(_boom)

            update = MagicMock()
            update.message.text = "hello"
            update.message.message_id = 7
            update.message.reply_to_message = None
            update.effective_user.id = 123
            update.effective_chat.id = 456

            await platform._on_telegram_message(update, MagicMock())
            mock_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_telegram_start_retries_on_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter = _limiter_mock()
        platform = _telegram_runtime(
            bot_token="token", allowed_user_id=None, limiter=limiter
        )

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        with patch("telegram.ext.Application.builder") as mock_builder:
            mock_app = MagicMock()
            mock_app.initialize = AsyncMock(side_effect=[NetworkError("no"), None])
            mock_app.start = AsyncMock()
            mock_app.updater = None

            mock_builder.return_value = _mock_application_builder(mock_app)

            await platform.start()
            assert platform.is_connected is True
            assert mock_app.initialize.await_count == 2
            mock_app.start.assert_awaited_once_with()
            limiter.start.assert_called_once_with()


@pytest.mark.asyncio
async def test_telegram_polling_retry_does_not_restart_running_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        limiter = _limiter_mock()
        platform = _telegram_runtime(
            bot_token="token", allowed_user_id=None, limiter=limiter
        )

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        with patch("telegram.ext.Application.builder") as mock_builder:
            mock_app = MagicMock()
            mock_app.initialize = AsyncMock()
            mock_app.start = AsyncMock()
            mock_app.updater.start_polling = AsyncMock(
                side_effect=[NetworkError("temporary polling failure"), None]
            )
            mock_builder.return_value = _mock_application_builder(mock_app)

            await platform.start()

            assert platform.is_connected is True
            mock_app.initialize.assert_awaited_once_with()
            mock_app.start.assert_awaited_once_with()
            assert mock_app.updater.start_polling.await_count == 2
            limiter.start.assert_called_once_with()


@pytest.mark.asyncio
async def test_edit_message_with_text_exceeding_4096_raises() -> None:
    """edit_message with text > 4096 raises TelegramError (BadRequest)."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = _telegram_runtime(bot_token="t")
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
        platform = _telegram_runtime(bot_token="t")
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
        platform = _telegram_runtime(bot_token="t")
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
        platform = _telegram_runtime(bot_token="t", allowed_user_id="123")
        handler = AsyncMock()
        platform.on_message(handler)

        update = MagicMock()
        update.message.text = None
        update.message.photo = [MagicMock()]
        update.message.message_id = 7
        update.message.reply_to_message = None
        update.effective_user.id = 123
        update.effective_chat.id = 456

        await platform._on_telegram_message(update, MagicMock())
        handler.assert_not_called()


@pytest.mark.asyncio
async def test_with_retry_message_not_found_returns_none() -> None:
    """'message to edit not found' returns None without retry."""
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = _telegram_runtime(bot_token="t")

        async def _f(_parse_mode: str | None = None):
            raise TelegramError("message to edit not found")

        result = await platform.outbound._with_retry(_f)
        assert result is None


@pytest.mark.asyncio
async def test_telegram_photo_request_from_update_authorized() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        from free_claude_code.messaging.platforms.telegram_inbound import (
            telegram_photo_request_from_update,
        )

        context = MagicMock()

        update = MagicMock()
        update.message.photo = [MagicMock(file_id="small"), MagicMock(file_id="large")]
        update.message.caption = "Describe this"
        update.message.message_id = 3
        update.effective_user.id = 123
        update.effective_chat.id = 456
        update.message.reply_to_message = None

        request = telegram_photo_request_from_update(
            update, context, allowed_user_id="123"
        )

        assert request is not None
        assert request.file_id == "large"
        assert request.chat_id == "456"
        assert request.user_id == "123"
        assert request.message_id == "3"
        assert request.caption == "Describe this"
        assert request.status_text is not None
        assert request.status_parse_mode == "MarkdownV2"


@pytest.mark.asyncio
async def test_telegram_photo_request_from_update_unauthorized() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        from free_claude_code.messaging.platforms.telegram_inbound import (
            telegram_photo_request_from_update,
        )

        context = MagicMock()
        update = MagicMock()
        update.message.photo = [MagicMock(file_id="file_1")]
        update.effective_user.id = 999  # Unauthorized

        request = telegram_photo_request_from_update(
            update, context, allowed_user_id="123"
        )

        assert request is None


@pytest.mark.asyncio
async def test_telegram_photo_request_from_update_no_message() -> None:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        from free_claude_code.messaging.platforms.telegram_inbound import (
            telegram_photo_request_from_update,
        )

        context = MagicMock()
        update = MagicMock()
        update.message = None

        request = telegram_photo_request_from_update(
            update, context, allowed_user_id="123"
        )

        assert request is None


def test_image_suffix_from_metadata() -> None:
    from free_claude_code.messaging.platforms.image_flow import (
        image_suffix_from_metadata,
    )

    assert image_suffix_from_metadata(content_type="image/jpeg") == ".jpg"
    assert image_suffix_from_metadata(content_type="image/png") == ".png"
    assert image_suffix_from_metadata(content_type="image/webp") == ".webp"
    assert image_suffix_from_metadata(content_type="image/gif") == ".gif"
    assert image_suffix_from_metadata(content_type="image/bmp") == ".bmp"
    assert image_suffix_from_metadata(filename="photo.png") == ".png"
    assert image_suffix_from_metadata(filename="photo.jpg") == ".jpg"
    assert image_suffix_from_metadata() == ".jpg"


@pytest.mark.asyncio
async def test_image_flow_downloads_and_passes_to_handler() -> None:
    from free_claude_code.messaging.platforms.image_flow import ImageFlow, ImageRequest

    flow = ImageFlow(
        log_raw_messaging_content=False,
        log_api_error_tracebacks=False,
    )

    handler_called = False
    received_image = None

    async def message_handler(incoming):
        nonlocal handler_called, received_image
        handler_called = True
        received_image = incoming

    async def download_to(tmp_path):
        tmp_path.write_bytes(b"fake-image-data")

    async def send_message(*args, **kwargs):
        return "status_1"

    async def delete_messages(*args, **kwargs):
        return None

    request = ImageRequest(
        platform="telegram",
        chat_id="chat_1",
        user_id="user_1",
        message_id="msg_1",
        raw_event=None,
        file_id="file_123",
        mime_type=None,
        temp_suffix=".jpg",
        status_text="Processing image...",
        download_to=download_to,
        reply_text=AsyncMock(),
    )

    result = await flow.handle(
        request,
        message_handler=message_handler,
        queue_send_message=send_message,
        queue_delete_messages=delete_messages,
    )

    assert result is True
    assert handler_called is True
    assert received_image is not None
    assert received_image.image_path is not None
    assert received_image.image_file_id == "file_123"
    assert received_image.image_path.read_bytes() == b"fake-image-data"
    assert received_image.text == "[image]"
    assert received_image.status_message_id == "status_1"

    # Cleanup temp file
    if received_image.image_path and received_image.image_path.exists():
        received_image.image_path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_image_flow_uses_caption_as_text() -> None:
    from free_claude_code.messaging.platforms.image_flow import ImageFlow, ImageRequest

    flow = ImageFlow(
        log_raw_messaging_content=False,
        log_api_error_tracebacks=False,
    )

    received_image = None

    async def message_handler(incoming):
        nonlocal received_image
        received_image = incoming

    async def download_to(tmp_path):
        tmp_path.write_bytes(b"fake-image-data")

    async def send_message(*args, **kwargs):
        return "status_1"

    async def delete_messages(*args, **kwargs):
        return None

    request = ImageRequest(
        platform="telegram",
        chat_id="chat_1",
        user_id="user_1",
        message_id="msg_1",
        raw_event=None,
        file_id="file_123",
        mime_type=None,
        temp_suffix=".jpg",
        status_text="Processing image...",
        caption="Describe this image",
        download_to=download_to,
        reply_text=AsyncMock(),
    )

    result = await flow.handle(
        request,
        message_handler=message_handler,
        queue_send_message=send_message,
        queue_delete_messages=delete_messages,
    )

    assert result is True
    assert received_image is not None
    assert received_image.text == "Describe this image"

    # Cleanup temp file
    if received_image.image_path and received_image.image_path.exists():
        received_image.image_path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_image_flow_rejects_oversized_file() -> None:
    from free_claude_code.messaging.platforms.image_flow import ImageFlow, ImageRequest

    flow = ImageFlow(
        log_raw_messaging_content=False,
        log_api_error_tracebacks=False,
    )

    handler_called = False

    async def message_handler(incoming):
        nonlocal handler_called
        handler_called = True

    async def download_to(tmp_path):
        tmp_path.write_bytes(b"x" * (30 * 1024 * 1024))  # 30MB > 25MB limit

    async def send_message(*args, **kwargs):
        return "status_1"

    async def delete_messages(*args, **kwargs):
        return None

    request = ImageRequest(
        platform="telegram",
        chat_id="chat_1",
        user_id="user_1",
        message_id="msg_1",
        raw_event=None,
        file_id="file_123",
        mime_type=None,
        temp_suffix=".jpg",
        status_text="Processing image...",
        download_to=download_to,
        reply_text=AsyncMock(),
    )

    result = await flow.handle(
        request,
        message_handler=message_handler,
        queue_send_message=send_message,
        queue_delete_messages=delete_messages,
    )

    assert result is True
    assert handler_called is False


@pytest.mark.asyncio
async def test_image_flow_deletes_temp_file_when_handoff_fails() -> None:
    from free_claude_code.messaging.platforms.image_flow import ImageFlow, ImageRequest

    flow = ImageFlow(
        log_raw_messaging_content=False,
        log_api_error_tracebacks=False,
    )

    handler_called = False
    temp_path: Path | None = None

    async def message_handler(incoming):
        nonlocal handler_called
        handler_called = True
        raise RuntimeError("session-pool error: no Claude slots available")

    async def download_to(tmp_path):
        nonlocal temp_path
        temp_path = tmp_path
        tmp_path.write_bytes(b"fake-image-data")

    async def send_message(*args, **kwargs):
        return "status_1"

    async def delete_messages(*args, **kwargs):
        return None

    reply_text = AsyncMock()

    request = ImageRequest(
        platform="telegram",
        chat_id="chat_1",
        user_id="user_1",
        message_id="msg_1",
        raw_event=None,
        file_id="file_123",
        mime_type=None,
        temp_suffix=".jpg",
        status_text="Processing image...",
        download_to=download_to,
        reply_text=reply_text,
    )

    result = await flow.handle(
        request,
        message_handler=message_handler,
        queue_send_message=send_message,
        queue_delete_messages=delete_messages,
    )

    assert result is True
    assert handler_called is True
    # The handoff failed, so ImageFlow still owns the file and deletes it.
    assert temp_path is not None
    assert not temp_path.exists()
    # The user still gets an error reply from ImageFlow itself.
    reply_text.assert_awaited_once()
