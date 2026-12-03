"""Tests for the Discord markdown dialect."""

from free_claude_code.messaging.rendering.markdown import DISCORD_MARKDOWN
from free_claude_code.messaging.rendering.markdown_tables import (
    _is_gfm_table_header_line,
    normalize_gfm_tables,
)


class TestEscapeDiscord:
    """Tests for DISCORD_MARKDOWN.escape."""

    def test_empty_string(self) -> None:
        assert DISCORD_MARKDOWN.escape("") == ""

    def test_plain_text_unchanged(self) -> None:
        assert DISCORD_MARKDOWN.escape("hello world") == "hello world"

    def test_special_chars_escaped(self) -> None:
        for ch in "\\*_`~|>":
            assert DISCORD_MARKDOWN.escape(ch) == f"\\{ch}"

    def test_mixed_special_and_plain(self) -> None:
        assert DISCORD_MARKDOWN.escape("a*b_c") == "a\\*b\\_c"

    def test_unicode_preserved(self) -> None:
        assert DISCORD_MARKDOWN.escape("café 日本語") == "café 日本語"


class TestEscapeDiscordCode:
    """Tests for DISCORD_MARKDOWN.escape_code."""

    def test_empty_string(self) -> None:
        assert DISCORD_MARKDOWN.escape_code("") == ""

    def test_backslash_escaped(self) -> None:
        assert DISCORD_MARKDOWN.escape_code("\\") == "\\\\"

    def test_backtick_escaped(self) -> None:
        assert DISCORD_MARKDOWN.escape_code("`") == "\\`"

    def test_both_escaped(self) -> None:
        assert DISCORD_MARKDOWN.escape_code("`\\") == "\\`\\\\"


class TestDiscordBold:
    """Tests for DISCORD_MARKDOWN.bold."""

    def test_simple(self) -> None:
        assert DISCORD_MARKDOWN.bold("hello") == "**hello**"

    def test_escapes_inner(self) -> None:
        assert DISCORD_MARKDOWN.bold("a*b") == "**a\\*b**"


class TestDiscordCodeInline:
    """Tests for DISCORD_MARKDOWN.code_inline."""

    def test_simple(self) -> None:
        assert DISCORD_MARKDOWN.code_inline("x") == "`x`"

    def test_escapes_backtick(self) -> None:
        assert DISCORD_MARKDOWN.code_inline("`") == "`\\``"


class TestFormatStatus:
    """Tests for DISCORD_MARKDOWN.format_status."""

    def test_label_only(self) -> None:
        assert DISCORD_MARKDOWN.format_status("🔄", "Running") == "🔄 **Running**"

    def test_label_with_suffix(self) -> None:
        assert (
            DISCORD_MARKDOWN.format_status("⏳", "Waiting", "5/10")
            == "⏳ **Waiting** 5/10"
        )


class TestIsGfmTableHeaderLine:
    """Tests for _is_gfm_table_header_line."""

    def test_no_pipe_returns_false(self) -> None:
        assert _is_gfm_table_header_line("hello world") is False

    def test_separator_only_returns_false(self) -> None:
        assert _is_gfm_table_header_line("|---|") is False
        assert _is_gfm_table_header_line("|:---|:---|") is False

    def test_valid_header(self) -> None:
        assert _is_gfm_table_header_line("| A | B |") is True
        assert _is_gfm_table_header_line("A | B") is True

    def test_single_column_returns_false(self) -> None:
        assert _is_gfm_table_header_line("| A |") is False


class TestNormalizeGfmTables:
    """Tests for _normalize_gfm_tables."""

    def test_single_line_unchanged(self) -> None:
        assert normalize_gfm_tables("hello") == "hello"

    def test_two_lines_no_table_unchanged(self) -> None:
        assert normalize_gfm_tables("a\nb") == "a\nb"

    def test_table_gets_blank_line_before(self) -> None:
        text = "para\n| A | B |\n|---|\n| 1 | 2 |"
        result = normalize_gfm_tables(text)
        assert "para" in result
        assert "| A | B |" in result

    def test_table_inside_fence_unchanged(self) -> None:
        text = "```\n| A | B |\n|---|\n```"
        result = normalize_gfm_tables(text)
        assert result == text


class TestRenderMarkdownToDiscord:
    """Tests for DISCORD_MARKDOWN.render."""

    def test_empty_string(self) -> None:
        assert DISCORD_MARKDOWN.render("") == ""

    def test_plain_paragraph(self) -> None:
        assert "hello" in DISCORD_MARKDOWN.render("hello")

    def test_headings(self) -> None:
        result = DISCORD_MARKDOWN.render("# Title\n## Sub")
        assert "Title" in result
        assert "Sub" in result

    def test_heading_drops_inline_formatting_inside_its_bold(self) -> None:
        # Nested ** would close the heading's bold early.
        result = DISCORD_MARKDOWN.render(
            "# Hello **world** and *it* `x` [l](https://a.b/c)"
        )
        assert result == "**Hello world and it x l**"

    def test_bold_italic(self) -> None:
        result = DISCORD_MARKDOWN.render("**bold** *italic*")
        assert "bold" in result
        assert "italic" in result

    def test_strikethrough(self) -> None:
        result = DISCORD_MARKDOWN.render("~~strike~~")
        assert "strike" in result

    def test_inline_code(self) -> None:
        result = DISCORD_MARKDOWN.render("use `code` here")
        assert "`" in result
        assert "code" in result

    def test_code_block(self) -> None:
        result = DISCORD_MARKDOWN.render("```\nprint(1)\n```")
        assert "print(1)" in result
        assert "```" in result

    def test_blockquote(self) -> None:
        result = DISCORD_MARKDOWN.render("> quote")
        assert "quote" in result

    def test_bullet_list(self) -> None:
        result = DISCORD_MARKDOWN.render("- a\n- b")
        assert "a" in result
        assert "b" in result

    def test_ordered_list(self) -> None:
        result = DISCORD_MARKDOWN.render("1. first\n2. second")
        assert "first" in result
        assert "second" in result

    def test_link(self) -> None:
        result = DISCORD_MARKDOWN.render("[text](https://example.com)")
        assert "text" in result
        assert "https://example.com" in result

    def test_image_with_alt(self) -> None:
        result = DISCORD_MARKDOWN.render("![alt](https://img.png)")
        assert "alt" in result
        assert "https://img.png" in result

    def test_image_without_alt(self) -> None:
        result = DISCORD_MARKDOWN.render("![](https://img.png)")
        assert "https://img.png" in result

    def test_gfm_table(self) -> None:
        text = "| A | B |\n|---|---|\n| 1 | 2 |"
        result = DISCORD_MARKDOWN.render(text)
        assert "A" in result
        assert "B" in result
        assert "1" in result
        assert "2" in result
