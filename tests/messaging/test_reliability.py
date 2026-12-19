from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import NetworkError, RetryAfter, TelegramError

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.platforms.telegram import TelegramRuntime
from tests.messaging.telegram_support import connected_bot


@pytest.fixture
def telegram_platform() -> TelegramRuntime:
    with patch(
        "free_claude_code.messaging.platforms.telegram.TELEGRAM_AVAILABLE", True
    ):
        platform = TelegramRuntime(
            bot_token="test_token",
            allowed_user_id="12345",
            limiter=MagicMock(spec=MessagingRateLimiter),
            transcriber=None,
        )
        return platform


@pytest.mark.asyncio
async def test_telegram_retry_on_network_error(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = await connected_bot(telegram_platform)
    mock_msg = MagicMock()
    mock_msg.message_id = 999

    # Fail twice, then succeed
    mock_bot.send_message.side_effect = [
        NetworkError("Connection failed"),
        NetworkError("Connection failed"),
        mock_msg,
    ]

    # We need to patch asyncio.sleep to speed up the test
    with patch("asyncio.sleep", AsyncMock()) as mock_sleep:
        msg_id = await telegram_platform.outbound.send_message("chat_1", "hello")

        assert msg_id == "999"
        assert mock_bot.send_message.await_count == 3
        assert mock_sleep.await_count == 2


@pytest.mark.asyncio
async def test_telegram_retry_on_retry_after(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = await connected_bot(telegram_platform)
    mock_msg = MagicMock()
    mock_msg.message_id = 1000

    # Fail with RetryAfter, then succeed
    mock_bot.send_message.side_effect = [RetryAfter(retry_after=5), mock_msg]

    with patch("asyncio.sleep", AsyncMock()) as mock_sleep:
        msg_id = await telegram_platform.outbound.send_message("chat_1", "hello")

        assert msg_id == "1000"
        assert mock_bot.send_message.await_count == 2
        mock_sleep.assert_awaited_once_with(5)


@pytest.mark.asyncio
async def test_telegram_no_retry_on_bad_request(
    telegram_platform: TelegramRuntime,
) -> None:
    mock_bot = await connected_bot(telegram_platform)

    # Fail with generic TelegramError (should not retry unless specific conditions met)
    mock_bot.send_message.side_effect = TelegramError("Bad Request: some error")

    with pytest.raises(TelegramError):
        await telegram_platform.outbound.send_message("chat_1", "hello")

    assert mock_bot.send_message.await_count == 1


def test_handler_build_message_hardening() -> None:
    # Formatting hardening now lives in TranscriptBuffer rendering.
    from free_claude_code.messaging.rendering.markdown import TELEGRAM_MARKDOWN_V2
    from free_claude_code.messaging.transcript import RenderCtx, TranscriptBuffer

    ctx = RenderCtx(
        bold=TELEGRAM_MARKDOWN_V2.bold,
        code_inline=TELEGRAM_MARKDOWN_V2.code_inline,
        escape_code=TELEGRAM_MARKDOWN_V2.escape_code,
        escape_text=TELEGRAM_MARKDOWN_V2.escape,
        render_markdown=TELEGRAM_MARKDOWN_V2.render,
    )

    # Case 1: Empty transcript + no status => empty string.
    t = TranscriptBuffer()
    msg = t.render(ctx, limit_chars=3900, status=None)
    assert msg == ""

    # Case 2: Truncation with code block closing and status preserved.
    t.apply({"type": "thinking_chunk", "text": ("thought " * 200)})
    t.apply({"type": "text_chunk", "text": ("This is a very long message. " * 300)})

    msg = t.render(ctx, limit_chars=3900, status="Finishing...")

    assert len(msg) <= 4096
    assert "Finishing..." in msg
    if "```" in msg:
        assert msg.count("```") % 2 == 0


def test_render_output_never_exceeds_4096() -> None:
    """Transcript render with various status lengths never exceeds Telegram 4096 limit."""
    from free_claude_code.messaging.rendering.markdown import TELEGRAM_MARKDOWN_V2
    from free_claude_code.messaging.transcript import RenderCtx, TranscriptBuffer

    ctx = RenderCtx(
        bold=TELEGRAM_MARKDOWN_V2.bold,
        code_inline=TELEGRAM_MARKDOWN_V2.code_inline,
        escape_code=TELEGRAM_MARKDOWN_V2.escape_code,
        escape_text=TELEGRAM_MARKDOWN_V2.escape,
        render_markdown=TELEGRAM_MARKDOWN_V2.render,
    )

    t = TranscriptBuffer()
    t.apply({"type": "thinking_chunk", "text": "x" * 500})
    t.apply({"type": "text_chunk", "text": "y" * 3500})

    for status in [None, "Done", "✅ *Complete*", "A" * 100]:
        msg = t.render(ctx, limit_chars=3900, status=status)
        assert len(msg) <= 4096, f"status={status!r} produced len={len(msg)}"
