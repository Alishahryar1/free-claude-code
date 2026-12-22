"""Tests for Discord platform adapter."""

import asyncio
from typing import Never
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from discord import Client, HTTPException, MessageReference

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.models import IncomingMessage
from free_claude_code.messaging.platforms.discord import (
    DISCORD_AVAILABLE,
    DiscordRuntime,
)
from free_claude_code.messaging.platforms.discord_inbound import (
    discord_text_message_from_event,
    parse_allowed_channels,
)
from free_claude_code.messaging.platforms.discord_io import (
    DiscordMessenger,
    truncate_discord_message,
)
from free_claude_code.messaging.voice import Transcriber
from tests.assertions import cancel_and_assert_cancelled
from tests.messaging.discord_support import connected_discord, discord_connection
from tests.messaging.doubles import run_immediately
from tests.wire_payload import string_payload


def _discord_runtime(
    bot_token: str | None = None,
    allowed_channel_ids: str | None = None,
    *,
    limiter: MagicMock | None = None,
    transcriber: Transcriber | None = None,
    log_raw_messaging_content: bool = False,
    log_api_error_tracebacks: bool = False,
) -> DiscordRuntime:
    return DiscordRuntime(
        bot_token,
        allowed_channel_ids,
        limiter=limiter
        if limiter is not None
        else MagicMock(spec=MessagingRateLimiter),
        transcriber=transcriber,
        log_raw_messaging_content=log_raw_messaging_content,
        log_api_error_tracebacks=log_api_error_tracebacks,
    )


class TestDiscordSetup:
    def test_raises_when_discord_not_available(self) -> None:
        import free_claude_code.messaging.platforms.discord as discord_mod

        with (
            patch.object(discord_mod, "DISCORD_AVAILABLE", False),
            pytest.raises(ImportError, match=r"discord\.py is required"),
        ):
            _ = _discord_runtime(bot_token="token")


class TestParseAllowedChannels:
    """Tests for _parse_allowed_channels helper."""

    def test_empty_string_returns_empty_set(self) -> None:
        assert parse_allowed_channels("") == set()
        assert parse_allowed_channels(None) == set()

    def test_whitespace_only_returns_empty_set(self) -> None:
        assert parse_allowed_channels("   ") == set()

    def test_single_channel(self) -> None:
        assert parse_allowed_channels("123456789") == {"123456789"}

    def test_comma_separated(self) -> None:
        assert parse_allowed_channels("111,222,333") == {"111", "222", "333"}

    def test_strips_whitespace(self) -> None:
        assert parse_allowed_channels(" 111 , 222 ") == {"111", "222"}

    def test_empty_parts_ignored(self) -> None:
        assert parse_allowed_channels("111,,222,") == {"111", "222"}


def _text_message(
    content: str,
    *,
    bot: bool = False,
    channel_id: int = 123,
    message_id: int = 789,
    reply_to: int | None = None,
) -> MagicMock:
    return MagicMock(
        id=message_id,
        content=content,
        attachments=[],
        author=MagicMock(id=456, display_name="User", bot=bot),
        channel=MagicMock(id=channel_id),
        reference=MagicMock(message_id=reply_to) if reply_to is not None else None,
    )


class TestDiscordInbound:
    def test_text_message_normalizes_accepted_event(self) -> None:
        msg = _text_message("hello", reply_to=555)

        incoming = discord_text_message_from_event(
            msg,
            log_raw_messaging_content=False,
        )

        assert incoming.text == "hello"
        assert incoming.chat_id == "123"
        assert incoming.message_id == "789"
        assert incoming.platform == "discord"
        assert incoming.reply_to_message_id == "555"


@pytest.mark.skipif(not DISCORD_AVAILABLE, reason="discord.py not installed")
class TestDiscordRuntime:
    """Tests for Discord runtime and messenger behavior."""

    def test_init_with_token(self) -> None:
        platform = _discord_runtime(
            bot_token="test_token",
            allowed_channel_ids="123,456",
        )
        assert platform.bot_token == "test_token"
        assert platform.allowed_channel_ids == {"123", "456"}

    def test_init_without_allowed_channels(self) -> None:
        with patch.dict("os.environ", {"ALLOWED_DISCORD_CHANNELS": ""}, clear=False):
            platform = _discord_runtime(bot_token="token", allowed_channel_ids="")
        assert platform.allowed_channel_ids == set()

    def test_empty_allowed_channels_rejects_all_messages(self) -> None:
        """When allowed_channel_ids is empty, no channels are allowed (secure default)."""
        with patch.dict("os.environ", {"ALLOWED_DISCORD_CHANNELS": ""}, clear=False):
            platform = _discord_runtime(bot_token="token", allowed_channel_ids="")
        assert platform.allowed_channel_ids == set()
        # Empty set means: not self.allowed_channel_ids is True -> reject

    def test_truncate_long_message(self) -> None:
        long_text = "x" * 2500
        truncated = truncate_discord_message(long_text)
        assert len(truncated) == 2000
        assert truncated.endswith("...")

    def test_truncate_short_message_unchanged(self) -> None:
        short = "hello"
        assert truncate_discord_message(short) == short

    def test_truncate_exactly_at_limit_unchanged(self) -> None:
        exact = "x" * 2000
        assert truncate_discord_message(exact) == exact

    def test_truncate_one_over_limit_truncates(self) -> None:
        over = "x" * 2001
        result = truncate_discord_message(over)
        assert len(result) == 2000
        assert result.endswith("...")

    def test_truncate_empty_string(self) -> None:
        assert truncate_discord_message("") == ""

    @pytest.mark.asyncio
    async def test_send_message_returns_message_id(self) -> None:
        platform = _discord_runtime(bot_token="token")
        mock_msg = MagicMock()
        mock_msg.id = 999
        mock_channel = AsyncMock()
        mock_channel.send = AsyncMock(return_value=mock_msg)
        with patch.object(Client, "get_channel", MagicMock(return_value=mock_channel)):
            msg_id = await platform.outbound.send_message("123", "Hello")
        assert msg_id == "999"

    @pytest.mark.asyncio
    async def test_edit_message(self) -> None:
        platform = _discord_runtime(bot_token="token")
        edit = AsyncMock()
        mock_msg = MagicMock(edit=edit)
        mock_channel = AsyncMock()
        mock_channel.fetch_message = AsyncMock(return_value=mock_msg)
        with patch.object(Client, "get_channel", MagicMock(return_value=mock_channel)):
            await platform.outbound.edit_message("123", "456", "Updated text")
        edit.assert_awaited_once_with(content="Updated text")

    @pytest.mark.asyncio
    async def test_send_message_channel_not_found_raises(self) -> None:
        platform = _discord_runtime(bot_token="token")
        with (
            patch.object(Client, "get_channel", MagicMock(return_value=None)),
            pytest.raises(RuntimeError, match="Channel"),
        ):
            await platform.outbound.send_message("123", "Hello")

    @pytest.mark.asyncio
    async def test_send_message_channel_no_send_raises(self) -> None:
        platform = _discord_runtime(bot_token="token")
        mock_channel = MagicMock(spec=[])  # No send attr
        with (
            patch.object(Client, "get_channel", MagicMock(return_value=mock_channel)),
            pytest.raises(RuntimeError, match="Channel"),
        ):
            await platform.outbound.send_message("123", "Hello")

    @pytest.mark.asyncio
    async def test_queue_send_message_uses_required_limiter(self) -> None:
        mock_enqueue = AsyncMock(side_effect=run_immediately)
        platform = _discord_runtime(
            bot_token="token",
            limiter=MagicMock(spec=MessagingRateLimiter, enqueue=mock_enqueue),
        )
        mock_channel = AsyncMock()
        mock_msg = MagicMock()
        mock_msg.id = 42
        mock_channel.send = AsyncMock(return_value=mock_msg)
        with patch.object(Client, "get_channel", MagicMock(return_value=mock_channel)):
            result = await platform.outbound.queue_send_message(
                "123", "hi", fire_and_forget=False
            )
        assert result == "42"
        mock_enqueue.assert_awaited_once()
        mock_channel.send.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_queue_edit_message_uses_required_limiter(self) -> None:
        mock_enqueue_next = AsyncMock(side_effect=run_immediately)
        platform = _discord_runtime(
            bot_token="token",
            limiter=MagicMock(spec=MessagingRateLimiter, enqueue=mock_enqueue_next),
        )
        edit = AsyncMock()
        mock_msg = MagicMock(edit=edit)
        mock_channel = AsyncMock()
        mock_channel.fetch_message = AsyncMock(return_value=mock_msg)
        with patch.object(Client, "get_channel", MagicMock(return_value=mock_channel)):
            await platform.outbound.queue_edit_message(
                "123", "456", "Updated", fire_and_forget=False
            )
        mock_enqueue_next.assert_awaited_once()
        edit.assert_awaited_once_with(content="Updated")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "message",
        [
            _text_message("hello", bot=True),
            _text_message(""),
            _text_message("hello", channel_id=999),
        ],
        ids=["bot", "empty", "other-channel"],
    )
    async def test_ignored_messages_do_not_reach_handler(
        self, message: MagicMock
    ) -> None:
        handler = AsyncMock()
        async with connected_discord() as (platform, client):
            platform.on_message(handler)
            await client.on_message(message)
        handler.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_discord_message_valid_calls_handler(self) -> None:
        handler = AsyncMock()
        async with connected_discord() as (platform, client):
            platform.on_message(handler)
            await client.on_message(_text_message("hello"))
        handler.assert_awaited_once()
        awaited = handler.await_args
        assert awaited is not None
        call: object = awaited.args[0]
        assert isinstance(call, IncomingMessage)
        assert call.text == "hello"
        assert call.chat_id == "123"
        assert call.message_id == "789"
        assert call.platform == "discord"

    @pytest.mark.asyncio
    async def test_send_message_with_reply_to(self) -> None:
        platform = _discord_runtime(bot_token="token")
        mock_msg = MagicMock()
        mock_msg.id = 999
        mock_channel = AsyncMock()
        mock_channel.send = AsyncMock(return_value=mock_msg)
        with patch.object(Client, "get_channel", return_value=mock_channel):
            msg_id = await platform.outbound.send_message(
                "123", "Hello", reply_to="456"
            )
        assert msg_id == "999"
        mock_channel.send.assert_awaited_once()
        awaited = mock_channel.send.await_args
        assert awaited is not None
        reference: object = awaited.kwargs["reference"]
        assert isinstance(reference, MessageReference)
        assert reference.channel_id == 123
        assert reference.message_id == 456

    @pytest.mark.asyncio
    async def test_edit_message_not_found_returns_gracefully(self) -> None:
        import discord as discord_pkg

        platform = _discord_runtime(bot_token="token")
        mock_channel = AsyncMock()
        mock_resp = MagicMock()
        mock_resp.status = 404
        mock_channel.fetch_message = AsyncMock(
            side_effect=discord_pkg.NotFound(mock_resp, "Not found")
        )
        with patch.object(Client, "get_channel", MagicMock(return_value=mock_channel)):
            await platform.outbound.edit_message("123", "456", "Updated")
        # Should not raise - NotFound is caught and we return

    @pytest.mark.asyncio
    async def test_delete_message(self) -> None:
        platform = _discord_runtime(bot_token="token")
        delete = AsyncMock()
        mock_msg = MagicMock(delete=delete)
        mock_channel = AsyncMock()
        mock_channel.fetch_message = AsyncMock(return_value=mock_msg)
        with patch.object(Client, "get_channel", return_value=mock_channel):
            await platform.outbound.delete_message("123", "456")
        delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fire_and_forget_with_coroutine(self) -> None:
        platform = _discord_runtime(bot_token="token")
        started = asyncio.Event()
        finished = asyncio.Event()

        async def deliver() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                finished.set()

        platform.outbound.fire_and_forget(deliver())
        await started.wait()
        await platform.outbound.close()
        assert finished.is_set()

    @pytest.mark.asyncio
    async def test_start_requires_token(self) -> None:
        with patch.dict("os.environ", {"DISCORD_BOT_TOKEN": ""}, clear=False):
            platform = _discord_runtime(bot_token="")
            with pytest.raises(ValueError, match="DISCORD_BOT_TOKEN"):
                await platform.start()

    @pytest.mark.asyncio
    async def test_start_connects(self) -> None:
        limiter_start = MagicMock()
        platform, client = discord_connection(
            MagicMock(spec=MessagingRateLimiter, start=limiter_start)
        )
        await platform.start()
        assert platform.is_connected
        limiter_start.assert_called_once_with()
        await platform.quiesce()
        assert client.stopped.is_set()
        await platform.close()

    @pytest.mark.asyncio
    async def test_client_failure_after_readiness_marks_runtime_disconnected(
        self,
    ) -> None:
        platform, client = discord_connection()
        fail_client = asyncio.Event()

        async def fail_after_ready(_token: str) -> Never:
            await client.on_ready()
            await fail_client.wait()
            raise RuntimeError("connection lost")

        with patch.object(client, "start", side_effect=fail_after_ready):
            await platform.start()
            assert platform.is_connected
            fail_client.set()
            async with asyncio.timeout(1):
                while platform.is_connected:
                    await asyncio.sleep(0)
        await platform.quiesce()
        await platform.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("already_closed", [False, True])
    async def test_quiesce_closes_open_client_without_closing_delivery(
        self, already_closed: bool
    ) -> None:
        shutdown = AsyncMock()
        platform, client = discord_connection(
            MagicMock(spec=MessagingRateLimiter, shutdown=shutdown)
        )
        await platform.start()
        if already_closed:
            await client.close()
        close = AsyncMock(wraps=client.close)
        with patch.object(client, "close", close):
            await platform.quiesce()
        assert close.await_count == (0 if already_closed else 1)
        assert not platform.is_connected
        shutdown.assert_not_awaited()
        await platform.close()
        shutdown.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_quiesce_drains_start_task_when_client_close_fails(self) -> None:
        shutdown = AsyncMock()
        platform, client = discord_connection(
            MagicMock(spec=MessagingRateLimiter, shutdown=shutdown)
        )
        await platform.start()
        with (
            patch.object(client, "close", side_effect=RuntimeError("close failed")),
            pytest.raises(RuntimeError, match="close failed"),
        ):
            await platform.quiesce()
        assert client.stopped.is_set()
        shutdown.assert_not_awaited()
        assert not platform.is_connected
        await client.close()
        await platform.close()
        shutdown.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_start_propagates_client_failure_immediately(self) -> None:
        platform, client = discord_connection()
        with (
            patch.object(client, "start", side_effect=RuntimeError("invalid token")),
            pytest.raises(RuntimeError, match="invalid token"),
        ):
            await platform.start()
        assert not platform.is_connected
        await platform.quiesce()
        await platform.close()

    @pytest.mark.asyncio
    async def test_quiesce_waits_for_tracked_inbound_handler(self) -> None:
        platform, client = discord_connection()
        entered = asyncio.Event()
        release = asyncio.Event()
        delivered = []

        async def handle(message: IncomingMessage) -> None:
            entered.set()
            await release.wait()
            delivered.append(message.text)

        platform.on_message(handle)
        await platform.start()
        async with asyncio.timeout(3):
            task = asyncio.ensure_future(client.on_message(_text_message("first")))
            await entered.wait()
            closing = asyncio.create_task(platform.quiesce())
            await client.stopped.wait()
            assert not closing.done()
            release.set()
            await task
            await closing
        await client.on_message(_text_message("late"))
        assert delivered == ["first"]
        await platform.close()

    @pytest.mark.asyncio
    async def test_quiesce_preserves_caller_cancellation(self) -> None:
        platform, client = discord_connection()
        entered = asyncio.Event()

        async def close_client() -> None:
            entered.set()
            await asyncio.Event().wait()

        with (
            patch.object(
                client,
                "is_closed",
                new_callable=MagicMock,
                return_value=False,
            ),
            patch.object(client, "close", side_effect=close_client),
        ):
            quiesce_task = asyncio.create_task(platform.quiesce())
            await entered.wait()
            await cancel_and_assert_cancelled(quiesce_task)

        await platform.close()


@pytest.fixture
def discord_sleeps(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return sleep


def _messenger(channel: MagicMock) -> DiscordMessenger:
    import discord as discord_pkg

    from free_claude_code.messaging.platforms.discord_io import DiscordMessenger

    client = MagicMock()
    client.get_channel = MagicMock(return_value=channel)
    return DiscordMessenger(
        client=client,
        discord=discord_pkg,
        limiter=MagicMock(spec=MessagingRateLimiter),
    )


def _http_exception(status: int) -> HTTPException:
    import discord as discord_pkg

    response = MagicMock()
    response.status = status
    response.reason = "error"
    return discord_pkg.HTTPException(response, "rejected")


class TestDiscordDeliveryRetry:
    """Network failures discord.py does not retry are retried by the messenger."""

    @pytest.mark.asyncio
    async def test_edit_is_delivered_after_a_linux_connection_reset(
        self, discord_sleeps: AsyncMock
    ) -> None:
        import aiohttp

        msg = AsyncMock()
        msg.edit = AsyncMock(
            side_effect=[aiohttp.ClientOSError(104, "Connection reset by peer"), None]
        )
        channel = AsyncMock()
        channel.fetch_message = AsyncMock(return_value=msg)

        await _messenger(channel).edit_message("123", "456", "Stopped.")

        assert msg.edit.await_count == 2
        msg.edit.assert_awaited_with(content="Stopped.")

    @pytest.mark.asyncio
    async def test_send_is_retried_with_the_same_nonce(
        self, discord_sleeps: AsyncMock
    ) -> None:
        import aiohttp

        sent = MagicMock()
        sent.id = 999
        channel = AsyncMock()
        channel.send = AsyncMock(side_effect=[aiohttp.ServerDisconnectedError(), sent])

        msg_id = await _messenger(channel).send_message("123", "Hello")

        assert msg_id == "999"
        nonces = [call.kwargs.get("nonce") for call in channel.send.await_args_list]
        assert len(nonces) == 2
        assert string_payload(nonces[0]) != ""
        assert nonces[0] == nonces[1]

    @pytest.mark.asyncio
    async def test_rejected_edit_is_not_retried(
        self, discord_sleeps: AsyncMock
    ) -> None:
        msg = AsyncMock()
        msg.edit = AsyncMock(side_effect=_http_exception(400))
        channel = AsyncMock()
        channel.fetch_message = AsyncMock(return_value=msg)

        with pytest.raises(Exception, match="rejected"):
            await _messenger(channel).edit_message("123", "456", "text")

        assert msg.edit.await_count == 1
        discord_sleeps.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_network_failures_stop_after_the_attempt_budget(
        self, discord_sleeps: AsyncMock
    ) -> None:
        import aiohttp

        from free_claude_code.messaging.delivery_failures import MAX_ATTEMPTS

        msg = AsyncMock()
        msg.edit = AsyncMock(
            side_effect=aiohttp.ClientOSError(104, "Connection reset by peer")
        )
        channel = AsyncMock()
        channel.fetch_message = AsyncMock(return_value=msg)

        with pytest.raises(aiohttp.ClientOSError):
            await _messenger(channel).edit_message("123", "456", "text")

        assert msg.edit.await_count == MAX_ATTEMPTS

    @pytest.mark.asyncio
    async def test_edit_is_delivered_after_a_truncated_response(
        self, discord_sleeps: AsyncMock
    ) -> None:
        import aiohttp

        edit = AsyncMock()
        channel = AsyncMock()
        channel.fetch_message = AsyncMock(
            side_effect=[
                aiohttp.ClientPayloadError("Response payload is not completed"),
                MagicMock(edit=edit),
            ]
        )

        await _messenger(channel).edit_message("123", "456", "Stopped.")

        assert channel.fetch_message.await_count == 2
        edit.assert_awaited_once_with(content="Stopped.")

    @pytest.mark.asyncio
    async def test_certificate_failure_is_not_retried(
        self, discord_sleeps: AsyncMock
    ) -> None:
        import aiohttp

        channel = AsyncMock()
        channel.send = AsyncMock(
            side_effect=aiohttp.ClientConnectorCertificateError(
                MagicMock(), Exception("hostname mismatch")
            )
        )

        with pytest.raises(aiohttp.ClientConnectorCertificateError):
            await _messenger(channel).send_message("123", "Hello")

        assert channel.send.await_count == 1
        discord_sleeps.assert_not_awaited()


@pytest.mark.skipif(not DISCORD_AVAILABLE, reason="discord.py not installed")
@pytest.mark.asyncio
async def test_handler_error_reply_uses_the_shared_error_status() -> None:
    async with connected_discord() as (platform, client):
        platform.on_message(AsyncMock(side_effect=RuntimeError("boom")))
        send = AsyncMock()
        with patch.object(platform.outbound, "send_message", send):
            await client.on_message(_text_message("hello", message_id=7))
    assert send.await_args is not None
    assert send.await_args.args[1] == "❌ **Error:** boom"
