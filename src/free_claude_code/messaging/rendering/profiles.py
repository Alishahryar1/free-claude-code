"""Platform rendering profiles for messaging transcripts and status text."""

from collections.abc import Callable
from dataclasses import dataclass

from free_claude_code.messaging.rendering.markdown import (
    DISCORD_MARKDOWN,
    TELEGRAM_MARKDOWN_V2,
)
from free_claude_code.messaging.transcript import RenderCtx


@dataclass(frozen=True, slots=True)
class RenderingProfile:
    format_status: Callable[[str, str, str | None], str]
    parse_mode: str | None
    render_ctx: RenderCtx
    limit_chars: int


def build_rendering_profile(platform_name: str) -> RenderingProfile:
    """Return rendering rules for a messaging platform."""
    is_discord = platform_name == "discord"
    dialect = DISCORD_MARKDOWN if is_discord else TELEGRAM_MARKDOWN_V2
    return RenderingProfile(
        format_status=dialect.format_status,
        parse_mode=None if is_discord else "MarkdownV2",
        render_ctx=RenderCtx(
            bold=dialect.bold,
            code_inline=dialect.code_inline,
            escape_code=dialect.escape_code,
            escape_text=dialect.escape,
            render_markdown=dialect.render,
        ),
        limit_chars=1900 if is_discord else 3900,
    )
