"""HTML parsing for web_search / web_fetch."""

import re
from html.parser import HTMLParser
from typing import override
from urllib.parse import parse_qs, urlparse

from free_claude_code.core.text import text_or
from free_claude_code.core.web_tools import WebSearchResult


class SearchResultParser(HTMLParser):
    """DuckDuckGo lite HTML: extract result links and titles."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[WebSearchResult] = []
        self._href: str | None = None
        self._title_parts: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href in (None, "") or "uddg=" not in href:
            return
        parsed = urlparse(href)
        query = parse_qs(parsed.query)
        uddg = query.get("uddg", [""])[0]
        if uddg == "":
            return
        self._href = uddg
        self._title_parts = []

    @override
    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._title_parts.append(data)

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._href is None:
            return
        title = " ".join("".join(self._title_parts).split())
        if title != "" and not any(result.url == self._href for result in self.results):
            self.results.append(WebSearchResult(title=title, url=self._href))
        self._href = None
        self._title_parts = []


class HTMLTextParser(HTMLParser):
    """Strip scripts/styles and collect visible text + title for fetch previews."""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.text_parts: list[str] = []
        self._in_title = False
        self._skip_depth = 0
        self._svg_depth = 0

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag == "svg":
            self._svg_depth += 1
        elif tag == "title":
            self._in_title = True

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == "svg" and self._svg_depth > 0:
            self._svg_depth -= 1
        elif tag == "title":
            self._in_title = False

    @override
    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text == "":
            return
        if self._in_title:
            # An SVG <title> is an icon tooltip, not the document title.
            if self._svg_depth == 0:
                self.title = f"{self.title} {text}".strip()
        elif self._skip_depth == 0:
            self.text_parts.append(text)


_CONTENT_CHARSET = re.compile(r"charset\s*=\s*[\"']?\s*([\w.:-]+)", re.IGNORECASE)


class MetaCharsetParser(HTMLParser):
    """Find the charset the first <meta> declaration names, outside comments and scripts."""

    def __init__(self) -> None:
        super().__init__()
        self.charset: str | None = None

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "meta" or self.charset is not None:
            return
        values = {name: text_or(value, "") for name, value in attrs}
        if values.get("charset", "").strip() != "":
            self.charset = values["charset"].strip()
        elif values.get("http-equiv", "").strip().lower() == "content-type":
            match = _CONTENT_CHARSET.search(values.get("content", ""))
            if match is not None:
                self.charset = match.group(1)
