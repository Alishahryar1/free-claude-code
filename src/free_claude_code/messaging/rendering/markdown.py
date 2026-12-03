"""Render common Markdown into a messaging platform's markdown dialect."""

from dataclasses import dataclass
from typing import Literal, TypedDict

from markdown_it import MarkdownIt
from markdown_it.token import Token

from .markdown_tables import normalize_gfm_tables


class _ListFrame(TypedDict):
    type: Literal["ordered", "bullet"]
    index: int


# Telegram MarkdownV2 escapes only these inside an inline link's destination.
_LINK_URL_SPECIAL = frozenset("\\)")

_MD = MarkdownIt("commonmark", {"html": False, "breaks": False})
_MD.enable("strikethrough")
_MD.enable("table")


def _escape_chars(text: str, chars: frozenset[str]) -> str:
    return "".join(f"\\{ch}" if ch in chars else ch for ch in text)


def _attr(tok: Token, name: str) -> str:
    value = tok.attrGet(name)
    return "" if value is None else str(value)


def _render_inline_table_plain(children: list[Token]) -> str:
    out: list[str] = []
    for tok in children:
        if tok.type == "text" or tok.type == "code_inline":
            out.append(tok.content)
        elif tok.type in {"softbreak", "hardbreak"}:
            out.append(" ")
        elif tok.type == "image" and tok.content:
            out.append(tok.content)
    return "".join(out)


@dataclass(frozen=True, slots=True)
class MarkdownDialect:
    """One platform's markdown syntax: what to escape and which markers to use."""

    special_chars: frozenset[str]
    emphasis: str
    strong: str
    strike: str
    # Whether URLs must be escaped; Discord shows them raw.
    escape_urls: bool

    def escape(self, text: str) -> str:
        """Escape text so the platform shows it literally."""
        return _escape_chars(text, self.special_chars)

    def escape_code(self, text: str) -> str:
        """Escape text for code spans and blocks."""
        return text.replace("\\", "\\\\").replace("`", "\\`")

    def bold(self, text: str) -> str:
        """Format text as bold."""
        return f"{self.strong}{self.escape(text)}{self.strong}"

    def code_inline(self, text: str) -> str:
        """Format text as inline code."""
        return f"`{self.escape_code(text)}`"

    def format_status(self, emoji: str, label: str, suffix: str | None = None) -> str:
        """Format a status line: emoji, bold label and optional suffix."""
        base = f"{emoji} {self.bold(label)}"
        if suffix:
            return f"{base} {self.escape(suffix)}"
        return base

    def _render_inline_plain(self, children: list[Token]) -> str:
        out: list[str] = []
        for tok in children:
            if tok.type == "text" or tok.type == "code_inline":
                out.append(self.escape(tok.content))
            elif tok.type in {"softbreak", "hardbreak"}:
                out.append("\n")
        return "".join(out)

    def _render_inline(self, children: list[Token]) -> str:
        out: list[str] = []
        i = 0
        while i < len(children):
            tok = children[i]
            t = tok.type
            if t == "text":
                out.append(self.escape(tok.content))
            elif t in {"softbreak", "hardbreak"}:
                out.append("\n")
            elif t == "em_open" or t == "em_close":
                out.append(self.emphasis)
            elif t == "strong_open" or t == "strong_close":
                out.append(self.strong)
            elif t == "s_open" or t == "s_close":
                out.append(self.strike)
            elif t == "code_inline":
                out.append(self.code_inline(tok.content))
            elif t == "link_open":
                href = _attr(tok, "href")
                inner_tokens: list[Token] = []
                i += 1
                while i < len(children) and children[i].type != "link_close":
                    inner_tokens.append(children[i])
                    i += 1
                link_text = ""
                for child in inner_tokens:
                    if child.type == "text" or child.type == "code_inline":
                        link_text += child.content
                url = (
                    _escape_chars(href, _LINK_URL_SPECIAL) if self.escape_urls else href
                )
                out.append(f"[{self.escape(link_text)}]({url})")
            elif t == "image":
                # There is no image entity, so an image degrades to plain text.
                # Telegram rejects unescaped reserved characters anywhere in it.
                src = _attr(tok, "src")
                url = self.escape(src) if self.escape_urls else src
                alt = tok.content or ""
                if alt:
                    out.append(
                        f"{self.escape(alt)} {self.escape('(')}{url}{self.escape(')')}"
                    )
                else:
                    out.append(url)
            else:
                out.append(self.escape(tok.content or ""))
            i += 1
        return "".join(out)

    def render(self, text: str) -> str:
        """Render common Markdown into this dialect."""
        if not text:
            return ""

        text = normalize_gfm_tables(text)
        tokens = _MD.parse(text)

        out: list[str] = []
        list_stack: list[_ListFrame] = []
        pending_prefix: str | None = None
        blockquote_level = 0
        in_heading = False

        def apply_blockquote(val: str) -> str:
            if blockquote_level <= 0:
                return val
            prefix = "> " * blockquote_level
            return prefix + val.replace("\n", "\n" + prefix)

        i = 0
        while i < len(tokens):
            tok = tokens[i]
            t = tok.type
            if t == "paragraph_open":
                pass
            elif t == "paragraph_close":
                out.append("\n")
            elif t == "heading_open":
                in_heading = True
            elif t == "heading_close":
                in_heading = False
                out.append("\n")
            elif t == "bullet_list_open":
                list_stack.append({"type": "bullet", "index": 1})
            elif t == "bullet_list_close":
                if list_stack:
                    list_stack.pop()
                out.append("\n")
            elif t == "ordered_list_open":
                start = 1
                value = tok.attrGet("start")
                if value is not None:
                    try:
                        start = int(value)
                    except TypeError, ValueError:
                        start = 1
                list_stack.append({"type": "ordered", "index": start})
            elif t == "ordered_list_close":
                if list_stack:
                    list_stack.pop()
                out.append("\n")
            elif t == "list_item_open":
                if list_stack:
                    top = list_stack[-1]
                    if top["type"] == "bullet":
                        pending_prefix = f"{self.escape('-')} "
                    else:
                        pending_prefix = f"{top['index']}{self.escape('.')} "
                        top["index"] += 1
            elif t == "list_item_close":
                out.append("\n")
            elif t == "blockquote_open":
                blockquote_level += 1
            elif t == "blockquote_close":
                blockquote_level = max(0, blockquote_level - 1)
                out.append("\n")
            elif t == "table_open":
                if pending_prefix:
                    out.append(apply_blockquote(pending_prefix.rstrip()))
                    out.append("\n")
                    pending_prefix = None

                rows: list[list[str]] = []
                row_is_header: list[bool] = []

                j = i + 1
                in_thead = False
                in_row = False
                current_row: list[str] = []
                current_row_header = False

                in_cell = False
                cell_parts: list[str] = []

                while j < len(tokens):
                    tt = tokens[j].type
                    if tt == "thead_open":
                        in_thead = True
                    elif tt == "thead_close":
                        in_thead = False
                    elif tt == "tr_open":
                        in_row = True
                        current_row = []
                        current_row_header = in_thead
                    elif tt in {"th_open", "td_open"}:
                        in_cell = True
                        cell_parts = []
                    elif tt == "inline" and in_cell:
                        cell_parts.append(
                            _render_inline_table_plain(tokens[j].children or [])
                        )
                    elif tt in {"th_close", "td_close"} and in_cell:
                        cell = " ".join(cell_parts).strip()
                        current_row.append(cell)
                        in_cell = False
                        cell_parts = []
                    elif tt == "tr_close" and in_row:
                        rows.append(current_row)
                        row_is_header.append(current_row_header)
                        in_row = False
                    elif tt == "table_close":
                        break
                    j += 1

                if rows:
                    col_count = max((len(r) for r in rows), default=0)
                    norm_rows: list[list[str]] = []
                    for r in rows:
                        if len(r) < col_count:
                            r = r + [""] * (col_count - len(r))
                        norm_rows.append(r)

                    widths: list[int] = []
                    for c in range(col_count):
                        w = max((len(r[c]) for r in norm_rows), default=0)
                        widths.append(max(w, 3))

                    def fmt_row(
                        r: list[str], _w: list[int] = widths, _c: int = col_count
                    ) -> str:
                        cells = [r[c].ljust(_w[c]) for c in range(_c)]
                        return "| " + " | ".join(cells) + " |"

                    def fmt_sep(_w: list[int] = widths, _c: int = col_count) -> str:
                        cells = ["-" * _w[c] for c in range(_c)]
                        return "| " + " | ".join(cells) + " |"

                    last_header_idx = -1
                    for idx, is_h in enumerate(row_is_header):
                        if is_h:
                            last_header_idx = idx

                    lines: list[str] = []
                    for idx, r in enumerate(norm_rows):
                        lines.append(fmt_row(r))
                        if idx == last_header_idx:
                            lines.append(fmt_sep())

                    table_text = "\n".join(lines).rstrip()
                    out.append(f"```\n{self.escape_code(table_text)}\n```")
                    out.append("\n")

                i = j + 1
                continue
            elif t in {"code_block", "fence"}:
                code = self.escape_code(tok.content.rstrip("\n"))
                out.append(f"```\n{code}\n```")
                out.append("\n")
            elif t == "inline":
                if in_heading:
                    # Inner markers would close the heading's bold early.
                    plain = self._render_inline_plain(tok.children or [])
                    rendered = f"{self.strong}{plain}{self.strong}"
                else:
                    rendered = self._render_inline(tok.children or [])
                if pending_prefix:
                    rendered = pending_prefix + rendered
                    pending_prefix = None
                rendered = apply_blockquote(rendered)
                out.append(rendered)
            else:
                if tok.content:
                    out.append(self.escape(tok.content))
            i += 1

        return "".join(out).rstrip()


TELEGRAM_MARKDOWN_V2 = MarkdownDialect(
    special_chars=frozenset("\\_*[]()~`>#+-=|{}.!"),
    emphasis="_",
    strong="*",
    strike="~",
    escape_urls=True,
)
DISCORD_MARKDOWN = MarkdownDialect(
    special_chars=frozenset("\\*_`~|>"),
    emphasis="*",
    strong="**",
    strike="~~",
    escape_urls=False,
)
