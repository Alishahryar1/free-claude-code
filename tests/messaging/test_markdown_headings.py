"""Headings keep their inline content on every dialect."""

import pytest

from free_claude_code.messaging.rendering.markdown import (
    DISCORD_MARKDOWN,
    TELEGRAM_MARKDOWN_V2,
    MarkdownDialect,
)


@pytest.mark.parametrize(
    ("dialect", "text", "expected"),
    [
        (
            DISCORD_MARKDOWN,
            "# ![Latency chart](https://example.com/chart.png)",
            "**Latency chart (https://example.com/chart.png)**",
        ),
        (
            TELEGRAM_MARKDOWN_V2,
            "# ![Latency chart](https://example.com/chart.png)",
            "*Latency chart \\(https://example\\.com/chart\\.png\\)*",
        ),
        (
            DISCORD_MARKDOWN,
            "# See `[guide](https://example.com)`",
            "**See `[guide](https://example.com)`**",
        ),
        (
            TELEGRAM_MARKDOWN_V2,
            "# See `[guide](https://example.com)`",
            "*See `[guide](https://example.com)`*",
        ),
        (DISCORD_MARKDOWN, "# Ping `@here`", "**Ping `@here`**"),
        (TELEGRAM_MARKDOWN_V2, "# Ping `@here`", "*Ping `@here`*"),
    ],
)
def test_heading_keeps_images_and_code_spans(
    dialect: MarkdownDialect, text: str, expected: str
) -> None:
    assert dialect.render(text) == expected


@pytest.mark.parametrize(
    ("dialect", "expected"),
    [
        (DISCORD_MARKDOWN, "**Hello world and *it***"),
        (TELEGRAM_MARKDOWN_V2, "*Hello world and _it_*"),
    ],
)
def test_heading_drops_only_nested_bold(
    dialect: MarkdownDialect, expected: str
) -> None:
    # Nested bold would close the heading's own bold early.
    assert dialect.render("# Hello **world** and *it*") == expected


def test_render_does_not_end_with_trailing_slash() -> None:
    """Rendered output must not end with a trailing slash character."""
    rendered = TELEGRAM_MARKDOWN_V2.render("Check this https://example.com/")
    assert not rendered.endswith("/")

    rendered = TELEGRAM_MARKDOWN_V2.render("See ![img](https://example.com/pic.png)")
    assert not rendered.endswith("/")
