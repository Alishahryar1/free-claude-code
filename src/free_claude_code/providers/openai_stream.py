"""Adapt OpenAI SDK stream events and resource ownership for FCC."""

from collections.abc import AsyncIterator, Callable, Sequence

from openai import AsyncStream
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice

from .stream_read import read_stream_event


def chunk_choices(chunk: ChatCompletionChunk) -> Sequence[Choice]:
    """Usage trailers can omit choices or send null despite the SDK's list annotation."""
    return () if chunk.choices is None else chunk.choices


def _is_keepalive(event: object) -> bool:
    return getattr(event, "type", None) == "ping"


class OpenAIStreamAdapter[EventT](AsyncIterator[EventT]):
    """Own an SDK response stream without closing its reusable client."""

    def __init__(
        self,
        stream: AsyncStream[EventT],
        *,
        read_timeout_s: float,
        on_event: Callable[[EventT], None] | None = None,
        transform_event: Callable[[EventT], EventT] | None = None,
    ) -> None:
        self._stream = stream
        self._read_timeout_s = read_timeout_s
        self._on_event = on_event
        self._transform_event = transform_event

    def __aiter__(self) -> AsyncIterator[EventT]:
        return self

    async def __anext__(self) -> EventT:
        event = await read_stream_event(
            self._stream, timeout=self._read_timeout_s, is_keepalive=_is_keepalive
        )
        if self._transform_event is not None:
            event = self._transform_event(event)
        if self._on_event is not None:
            self._on_event(event)
        return event

    async def aclose(self) -> None:
        await self._stream.close()
