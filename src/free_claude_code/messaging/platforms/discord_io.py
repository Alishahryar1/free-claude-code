"""Discord outbound delivery."""

import asyncio
import os
import secrets
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING, Protocol, cast

import aiohttp
from loguru import logger

from ..delivery_failures import (
    MAX_ATTEMPTS,
    CallState,
    DeliveryFailure,
    FailureKind,
    Retry,
    decide,
)
from ..limiter import MessagingRateLimiter
from .file_delivery import (
    DEFAULT_MAX_FILE_BYTES,
    resolve_outbound_file,
)
from .outbox import PlatformOutbox

DISCORD_MESSAGE_LIMIT = 2000

if TYPE_CHECKING:
    from discord import Client, Forbidden, Intents, Message, MessageReference, NotFound
    from discord.abc import Messageable


class DiscordLibrary(Protocol):
    Intents: type[Intents]
    MessageReference: type[MessageReference]
    NotFound: type[NotFound]
    Forbidden: type[Forbidden]
    File: Callable[..., object]


type ClientGetter = Callable[[], Client]
type DiscordGetter = Callable[[], DiscordLibrary]


def truncate_discord_message(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> str:
    """Return text that fits Discord's message limit."""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _failure(error: BaseException) -> DeliveryFailure:
    """Read a failed Discord call as a platform-neutral delivery failure.

    discord.py already retries rate limits, server errors and the macOS and
    Windows connection resets, so only connection failures it lets through
    and responses cut off midway count as lost calls. A failed certificate
    check fails the same way on every attempt.
    """
    if isinstance(error, aiohttp.ClientConnectorCertificateError):
        return DeliveryFailure(FailureKind.REJECTED)
    if isinstance(
        error,
        aiohttp.ClientConnectionError | aiohttp.ClientPayloadError | TimeoutError,
    ):
        return DeliveryFailure(FailureKind.NETWORK)
    return DeliveryFailure(FailureKind.REJECTED)


class DiscordMessenger:
    """Owns Discord sends, edits, deletes, and queued delivery."""

    def __init__(
        self,
        *,
        get_client: ClientGetter,
        get_discord: DiscordGetter,
        limiter: MessagingRateLimiter,
        allowed_roots: Callable[[], Iterable[str]] | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        self._get_client = get_client
        self._get_discord = get_discord
        self._allowed_roots = allowed_roots or (lambda: ())
        self._max_file_bytes = max_file_bytes
        self._outbox = PlatformOutbox(
            limiter=limiter,
            send=self.send_message,
            edit=self.edit_message,
            delete_many=self.delete_messages,
            send_file=self.send_file,
        )

    async def _with_retry[T](self, func: Callable[[], Awaitable[T]]) -> T:
        """Run one Discord operation, retrying calls lost on the network."""
        attempts = 1
        while True:
            try:
                return await func()
            except Exception as e:
                failure = _failure(e)
                state = CallState(
                    attempts=attempts, formatted=False, suppress_known=True
                )
                match decide(failure, state):
                    case Retry(delay=delay):
                        logger.warning(
                            "Discord API network error (attempt {}/{}): {}. Retrying in {}s...",
                            attempts,
                            MAX_ATTEMPTS,
                            type(e).__name__,
                            delay,
                        )
                        attempts += 1
                        await asyncio.sleep(delay)
                    case _:
                        if failure.kind is FailureKind.NETWORK:
                            logger.error(
                                "Discord API failed after {} attempts: {}",
                                attempts,
                                type(e).__name__,
                            )
                        raise

    async def send_message(
        self,
        chat_id: str,
        text: str,
        reply_to: str | None = None,
        parse_mode: str | None = None,
        message_thread_id: str | None = None,
    ) -> str:
        """Send a Discord message immediately."""
        client = self._get_client()
        channel = client.get_channel(int(chat_id))
        if not channel or not hasattr(channel, "send"):
            raise RuntimeError(f"Channel {chat_id} not found")

        text = truncate_discord_message(text)
        message_channel = cast("Messageable", channel)
        # Discord returns the existing message when a nonce is reused, so a
        # retried send whose response was lost does not post twice.
        nonce = secrets.token_hex(12)

        if reply_to:
            discord = self._get_discord()
            ref = discord.MessageReference(
                message_id=int(reply_to),
                channel_id=int(chat_id),
            )

            async def _send() -> Message:
                return await message_channel.send(
                    content=text, reference=ref, nonce=nonce
                )
        else:

            async def _send() -> Message:
                return await message_channel.send(content=text, nonce=nonce)

        msg = await self._with_retry(_send)
        return str(msg.id)

    async def send_file(
        self,
        chat_id: str,
        path: str,
        caption: str | None = None,
        reply_to: str | None = None,
        message_thread_id: str | None = None,
    ) -> str:
        """Upload one validated host file to a Discord channel."""
        client = self._get_client()
        channel = client.get_channel(int(chat_id))
        if not channel or not hasattr(channel, "send"):
            raise RuntimeError(f"Channel {chat_id} not found")

        resolved = resolve_outbound_file(
            path,
            roots=self._allowed_roots(),
            max_bytes=self._max_file_bytes,
        )

        discord = self._get_discord()
        message_channel = cast("Messageable", channel)
        nonce = secrets.token_hex(12)
        content = truncate_discord_message(caption) if caption else None

        # Upload the descriptor that was validated. It stays open for every
        # retry attempt, and each attempt rewinds it to the start.
        reference = (
            discord.MessageReference(
                message_id=int(reply_to),
                channel_id=int(chat_id),
            )
            if reply_to
            else None
        )

        async def _send_file() -> Message:
            fd, _size = resolved.open()
            file = discord.File(os.fdopen(fd, "rb"), filename=resolved.name)
            try:
                kwargs: dict[str, object] = {
                    "content": content or "",
                    "file": file,
                    "nonce": nonce,
                }
                if reference is not None:
                    kwargs["reference"] = reference
                return await message_channel.send(**kwargs)  # type: ignore[arg-type]
            finally:
                file.close()

        try:
            msg = await self._with_retry(_send_file)
        finally:
            resolved.close()
        return str(msg.id)

    async def queue_send_file(
        self,
        chat_id: str,
        path: str,
        caption: str | None = None,
        reply_to: str | None = None,
        fire_and_forget: bool = True,
        message_thread_id: str | None = None,
        caption_parse_mode: str | None = None,
    ) -> str | None:
        """Queue a Discord file upload."""
        return await self._outbox.queue_send_file(
            chat_id,
            path,
            caption,
            reply_to,
            fire_and_forget,
            message_thread_id,
            caption_parse_mode=caption_parse_mode,
        )

    async def edit_message(
        self,
        chat_id: str,
        message_id: str,
        text: str,
        parse_mode: str | None = None,
    ) -> None:
        """Edit a Discord message immediately."""
        client = self._get_client()
        channel = client.get_channel(int(chat_id))
        if not channel or not hasattr(channel, "fetch_message"):
            raise RuntimeError(f"Channel {chat_id} not found")

        discord = self._get_discord()
        message_channel = cast("Messageable", channel)

        async def _edit() -> None:
            try:
                msg = await message_channel.fetch_message(int(message_id))
            except discord.NotFound:
                return
            await msg.edit(content=truncate_discord_message(text))

        await self._with_retry(_edit)

    async def delete_message(self, chat_id: str, message_id: str) -> None:
        """Delete a Discord message immediately."""
        client = self._get_client()
        channel = client.get_channel(int(chat_id))
        if not channel or not hasattr(channel, "fetch_message"):
            return

        discord = self._get_discord()
        message_channel = cast("Messageable", channel)

        async def _delete() -> None:
            try:
                msg = await message_channel.fetch_message(int(message_id))
                await msg.delete()
            except discord.NotFound, discord.Forbidden:
                pass

        await self._with_retry(_delete)

    async def delete_messages(self, chat_id: str, message_ids: list[str]) -> None:
        """Delete multiple Discord messages best-effort."""
        for mid in message_ids:
            await self.delete_message(chat_id, mid)

    async def queue_send_message(
        self,
        chat_id: str,
        text: str,
        reply_to: str | None = None,
        parse_mode: str | None = None,
        fire_and_forget: bool = True,
        message_thread_id: str | None = None,
    ) -> str | None:
        """Queue a Discord send."""
        return await self._outbox.queue_send_message(
            chat_id,
            text,
            reply_to,
            parse_mode,
            fire_and_forget,
            message_thread_id,
        )

    async def queue_edit_message(
        self,
        chat_id: str,
        message_id: str,
        text: str,
        parse_mode: str | None = None,
        fire_and_forget: bool = True,
    ) -> None:
        """Queue a Discord edit."""
        await self._outbox.queue_edit_message(
            chat_id,
            message_id,
            text,
            parse_mode,
            fire_and_forget,
        )

    async def queue_delete_messages(
        self,
        chat_id: str,
        message_ids: list[str],
        fire_and_forget: bool = True,
    ) -> None:
        """Queue a Discord bulk delete."""
        await self._outbox.queue_delete_messages(
            chat_id,
            message_ids,
            fire_and_forget,
        )

    def fire_and_forget(self, task: Awaitable[object]) -> None:
        """Execute a coroutine without awaiting it."""
        self._outbox.fire_and_forget(task)

    async def close(self) -> None:
        """Cancel outstanding outbound work."""
        await self._outbox.close()
