"""Discord messaging runtime."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from loguru import logger

from free_claude_code.core.diagnostics import format_user_error_preview

from ..limiter import MessagingRateLimiter
from ..models import IncomingMessage, MessageScope
from ..rendering.markdown import DISCORD_MARKDOWN
from ..voice import Transcriber, VoiceCancellationResult
from .discord_inbound import (
    discord_text_message_from_event,
    discord_voice_request_from_event,
    get_audio_attachment,
    parse_allowed_channels,
)
from .discord_io import DiscordMessenger
from .ports import InboundMessageHandler
from .voice_flow import VoiceNoteFlow

if TYPE_CHECKING:
    from discord import Attachment, Message

try:
    import discord as _discord_import

    _discord_module = _discord_import
    DISCORD_AVAILABLE = True
except ImportError:
    _discord_module = None
    DISCORD_AVAILABLE = False


if _discord_module is not None:
    _discord = _discord_module

    class DiscordGateway(_discord.Client):
        """Forward the SDK callbacks without depending on the runtime that owns us."""

        def __init__(
            self,
            intents: _discord.Intents,
            ready: Callable[[], None],
            message: Callable[[Message], Awaitable[None]],
        ) -> None:
            super().__init__(intents=intents)
            self._ready_callback = ready
            self._message_callback = message

        async def on_ready(self) -> None:
            self._ready_callback()

        async def on_message(self, message: Message) -> None:
            await self._message_callback(message)
else:
    DiscordGateway = None


class DiscordRuntime:
    """Owns Discord SDK lifecycle and inbound event handoff."""

    name = "discord"

    def __init__(
        self,
        bot_token: str | None = None,
        allowed_channel_ids: str | None = None,
        *,
        limiter: MessagingRateLimiter,
        transcriber: Transcriber | None,
        log_raw_messaging_content: bool = False,
        log_api_error_tracebacks: bool = False,
    ) -> None:
        if not DISCORD_AVAILABLE or _discord_module is None or DiscordGateway is None:
            raise ImportError(
                "discord.py is required. Install with: pip install discord.py"
            )

        self.bot_token = bot_token
        self.allowed_channel_ids = parse_allowed_channels(allowed_channel_ids)
        if self.bot_token in (None, ""):
            logger.warning("DISCORD_BOT_TOKEN not set")

        discord = _discord_module
        intents = discord.Intents.default()
        intents.message_content = True

        self._client = DiscordGateway(
            intents, self._mark_connected, self._handle_client_message
        )
        self._message_handler: InboundMessageHandler | None = None
        self._connected = False
        self._accepting_messages = False
        self._ready = asyncio.Event()
        self._inbound_tasks: set[asyncio.Task[object]] = set()
        self._limiter = limiter
        self._start_task: asyncio.Task[None] | None = None
        self.outbound = DiscordMessenger(
            client=self._client,
            discord=discord,
            limiter=limiter,
        )
        self._voice_flow = VoiceNoteFlow(
            transcriber=transcriber,
            log_raw_messaging_content=log_raw_messaging_content,
            log_api_error_tracebacks=log_api_error_tracebacks,
        )
        self._log_raw_messaging_content = log_raw_messaging_content
        self._log_api_error_tracebacks = log_api_error_tracebacks

    def _mark_connected(self) -> None:
        if self._accepting_messages:
            self._connected = True
            self._ready.set()
            logger.info("Discord platform connected")

    async def _handle_client_message(self, message: Message) -> None:
        if not self._accepting_messages:
            return
        task = asyncio.current_task()
        if task is not None:
            self._inbound_tasks.add(task)
        try:
            await self._on_discord_message(message)
        finally:
            if task is not None:
                self._inbound_tasks.discard(task)

    async def cancel_pending_voice(
        self, scope: MessageScope, reply_id: str
    ) -> VoiceCancellationResult | None:
        """Cancel a pending voice transcription."""
        return await self._voice_flow.cancel_pending_voice(scope, reply_id)

    async def cancel_all_pending_voices(
        self,
    ) -> tuple[VoiceCancellationResult, ...]:
        """Cancel every pending voice transcription and handoff."""
        return await self._voice_flow.cancel_all_pending_voices()

    async def cancel_pending_voices_in_scope(
        self,
        scope: MessageScope,
    ) -> tuple[VoiceCancellationResult, ...]:
        """Cancel pending voice transcriptions belonging to one chat."""
        return await self._voice_flow.cancel_pending_voices_in_scope(scope)

    async def _handle_voice_note(
        self, message: Message, attachment: Attachment, channel_id: str
    ) -> bool:
        """Handle a Discord audio attachment."""
        return await self._voice_flow.handle(
            discord_voice_request_from_event(message, attachment, channel_id),
            message_handler=self._message_handler,
            queue_send_message=self.outbound.queue_send_message,
            queue_delete_messages=self.outbound.queue_delete_messages,
        )

    async def _on_discord_message(self, message: Message) -> None:
        """Handle incoming Discord messages."""
        if message.author.bot:
            return

        channel_id = str(message.channel.id)
        if channel_id not in self.allowed_channel_ids:
            return

        if message.content in (None, ""):
            audio_att = get_audio_attachment(message)
            if audio_att is not None:
                await self._handle_voice_note(message, audio_att, channel_id)
            return

        incoming = discord_text_message_from_event(
            message,
            log_raw_messaging_content=self._log_raw_messaging_content,
        )
        if self._message_handler is None:
            return

        try:
            await self._message_handler(incoming)
        except Exception as e:
            if self._log_api_error_tracebacks:
                logger.error("Error handling message: {}", e)
            else:
                logger.error("Error handling message: exc_type={}", type(e).__name__)
            with contextlib.suppress(Exception):
                await self.outbound.send_message(
                    channel_id,
                    DISCORD_MARKDOWN.format_status(
                        "❌", "Error:", format_user_error_preview(e)
                    ),
                    reply_to=str(message.id),
                )

    async def start(self) -> None:
        """Initialize and connect to Discord."""
        if self.bot_token in (None, ""):
            raise ValueError("DISCORD_BOT_TOKEN is required")

        self._limiter.start()
        self._accepting_messages = True
        self._ready.clear()

        self._start_task = asyncio.create_task(
            self._client.start(self.bot_token),
            name="discord-client-start",
        )
        self._start_task.add_done_callback(self._observe_client_exit)
        ready_task = asyncio.create_task(
            self._ready.wait(),
            name="discord-client-ready",
        )
        try:
            done, _pending = await asyncio.wait(
                (self._start_task, ready_task),
                timeout=30.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if len(done) == 0:
                raise RuntimeError("Discord client failed to connect within timeout")
            if self._start_task in done:
                await self._start_task
                raise RuntimeError("Discord client stopped before becoming ready")
            if self._start_task.done():
                await self._start_task
                raise RuntimeError("Discord client stopped unexpectedly")
        finally:
            _ = ready_task.cancel()
            await asyncio.gather(ready_task, return_exceptions=True)

        logger.info("Discord platform started")

    def _observe_client_exit(self, task: asyncio.Task[None]) -> None:
        """Observe the long-lived Discord client task and publish lost readiness."""
        if task.cancelled():
            exception: BaseException | None = None
        else:
            exception = task.exception()

        was_connected = self._connected
        if not self._accepting_messages:
            return

        self._connected = False
        self._ready.clear()
        if not was_connected:
            return

        if exception is None:
            logger.error("Discord client stopped unexpectedly")
        elif self._log_api_error_tracebacks:
            logger.error("Discord client stopped unexpectedly: {}", exception)
        else:
            logger.error(
                "Discord client stopped unexpectedly: exc_type={}",
                type(exception).__name__,
            )

    async def quiesce(self) -> None:
        """Stop Discord ingress and drain active SDK handlers."""
        self._accepting_messages = False
        try:
            if not self._client.is_closed():
                await self._client.close()
        finally:
            try:
                await self._drain_start_task()
            finally:
                try:
                    await self._drain_inbound_tasks()
                finally:
                    self._connected = False
                    self._ready.clear()

    async def close(self) -> None:
        """Close Discord delivery resources after ingress is quiescent."""
        try:
            await self.outbound.close()
        finally:
            await self._limiter.shutdown()
            logger.info("Discord platform closed")

    async def _drain_start_task(self) -> None:
        task = self._start_task
        if task is None:
            return
        if not task.done():
            _ = task.cancel()
        try:
            await asyncio.gather(task, return_exceptions=True)
        finally:
            if task.done() and self._start_task is task:
                self._start_task = None

    async def _drain_inbound_tasks(self) -> None:
        tasks = tuple(self._inbound_tasks)
        if len(tasks) > 0:
            await asyncio.gather(*tasks, return_exceptions=True)

    def on_message(self, handler: Callable[[IncomingMessage], Awaitable[None]]) -> None:
        """Register the workflow callback for inbound messages."""
        self._message_handler = handler

    @property
    def is_connected(self) -> bool:
        """Return whether Discord startup completed."""
        return self._connected
