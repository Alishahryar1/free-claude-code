"""Offline Discord connections using the runtime's real gateway callbacks."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import override
from unittest.mock import MagicMock

from discord import Intents, Message

from free_claude_code.messaging.limiter import MessagingRateLimiter
from free_claude_code.messaging.platforms.discord import DiscordGateway, DiscordRuntime
from tests.factories import capture_instances

assert DiscordGateway is not None


class OfflineDiscordClient(DiscordGateway):
    def __init__(
        self,
        intents: Intents,
        ready: Callable[[], None],
        message: Callable[[Message], Awaitable[None]],
    ) -> None:
        super().__init__(intents, ready, message)
        self.stopped = asyncio.Event()

    @override
    async def start(self, token: str, *, reconnect: bool = True) -> None:
        try:
            await self.on_ready()
            await asyncio.Event().wait()
        finally:
            self.stopped.set()


def discord_connection(
    limiter: MessagingRateLimiter | None = None,
) -> tuple[DiscordRuntime, OfflineDiscordClient]:
    with capture_instances(
        "free_claude_code.messaging.platforms.discord.DiscordGateway",
        OfflineDiscordClient,
    ) as clients:
        platform = DiscordRuntime(
            "token",
            "123",
            limiter=limiter
            if limiter is not None
            else MagicMock(spec=MessagingRateLimiter),
            transcriber=None,
        )
    (client,) = clients
    return platform, client


@asynccontextmanager
async def connected_discord() -> AsyncGenerator[
    tuple[DiscordRuntime, OfflineDiscordClient]
]:
    platform, client = discord_connection()
    await platform.start()
    try:
        yield platform, client
    finally:
        await platform.quiesce()
        await platform.close()
