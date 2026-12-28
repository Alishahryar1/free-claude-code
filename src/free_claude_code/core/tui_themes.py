"""Theme engine for the ncurses-based server dashboard.

Themes map UI *roles* to foreground/background/bold triples. A handful of
built-in themes ship with FCC, and a user theme can be layered on top at
``~/.fcc/tui-theme.json``.

Colours are the eight ANSI basics plus ``"default"`` (the terminal's own
foreground/background). Color pairs are allocated lazily against a live
``curses`` window via :class:`ThemeRenderer`.
"""

from __future__ import annotations

import contextlib
import curses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value

CONFIG_PATH = Path.home() / ".fcc" / "tui-theme.json"

_COLORS = {
    "black": 0,
    "red": 1,
    "green": 2,
    "yellow": 3,
    "blue": 4,
    "magenta": 5,
    "cyan": 6,
    "white": 7,
    "default": -1,
}

# Every role the dashboard renders, in a stable order.
_ROLE_KEYS: tuple[str, ...] = (
    "title",
    "status_bar",
    "stat_box",
    "stat_label",
    "stat_value",
    "table_header",
    "table_row",
    "table_row_alt",
    "logs",
    "log_info",
    "log_warn",
    "log_error",
    "border",
    "help",
)


class ThemeStyle(TypedDict, total=False):
    fg: str
    bg: str
    bold: bool


def _style(fg: str, bg: str, *, bold: bool = False) -> ThemeStyle:
    return {"fg": fg, "bg": bg, "bold": bold}


def _theme(name: str, styles: dict[str, ThemeStyle]) -> Theme:
    """Return a :class:`Theme` with every role filled in."""
    filled: dict[str, ThemeStyle] = {}
    for role in _ROLE_KEYS:
        filled[role] = styles.get(role, _style("white", "black"))
    filled.update(styles)
    return Theme(name=name, styles=filled)


@dataclass(frozen=True)
class Theme:
    """A named colour scheme: role -> ``ThemeStyle``."""

    name: str
    styles: dict[str, ThemeStyle]


# -- built-ins ----------------------------------------------------------------

_BLANK = _style("white", "black")

BUILTIN_THEMES: dict[str, Theme] = {
    "default": _theme(
        "default",
        {
            "title": _style("white", "blue", bold=True),
            "status_bar": _BLANK,
            "stat_box": _style("black", "white"),
            "stat_label": _style("black", "white"),
            "stat_value": _style("black", "white", bold=True),
            "table_header": _style("white", "black", bold=True),
            "table_row": _BLANK,
            "table_row_alt": _style("black", "white"),
            "logs": _BLANK,
            "log_info": _BLANK,
            "log_warn": _style("yellow", "black"),
            "log_error": _style("red", "black", bold=True),
            "border": _BLANK,
            "help": _style("cyan", "black"),
        },
    ),
    "dark": _theme(
        "dark",
        {
            "title": _style("cyan", "black", bold=True),
            "status_bar": _style("white", "black"),
            "stat_box": _style("white", "black"),
            "stat_label": _style("cyan", "black"),
            "stat_value": _style("white", "black", bold=True),
            "table_header": _style("white", "black", bold=True),
            "table_row": _BLANK,
            "table_row_alt": _style("black", "white"),
            "logs": _BLANK,
            "log_info": _BLANK,
            "log_warn": _style("yellow", "black"),
            "log_error": _style("red", "black", bold=True),
            "border": _style("cyan", "black"),
            "help": _style("cyan", "black"),
        },
    ),
    "matrix": _theme(
        "matrix",
        {
            "title": _style("green", "black", bold=True),
            "status_bar": _style("green", "black"),
            "stat_box": _style("green", "black"),
            "stat_label": _style("green", "black"),
            "stat_value": _style("green", "black", bold=True),
            "table_header": _style("green", "black", bold=True),
            "table_row": _style("green", "black"),
            "table_row_alt": _style("black", "green"),
            "logs": _style("green", "black"),
            "log_info": _style("green", "black"),
            "log_warn": _style("yellow", "black"),
            "log_error": _style("red", "black", bold=True),
            "border": _style("green", "black"),
            "help": _style("green", "black"),
        },
    ),
    "high-contrast": _theme(
        "high-contrast",
        {
            "title": _style("white", "black", bold=True),
            "status_bar": _style("white", "black", bold=True),
            "stat_box": _style("white", "black", bold=True),
            "stat_label": _style("white", "black", bold=True),
            "stat_value": _style("white", "black", bold=True),
            "table_header": _style("white", "black", bold=True),
            "table_row": _style("white", "black", bold=True),
            "table_row_alt": _style("white", "black", bold=True),
            "logs": _style("white", "black", bold=True),
            "log_info": _style("white", "black", bold=True),
            "log_warn": _style("yellow", "black", bold=True),
            "log_error": _style("red", "black", bold=True),
            "border": _style("white", "black", bold=True),
            "help": _style("white", "black", bold=True),
        },
    ),
}


def theme_names() -> list[str]:
    """Return every available theme name (built-ins plus user overrides)."""

    return sorted(BUILTIN_THEMES)


def _parse_style(raw: JsonValue) -> ThemeStyle:
    """Validate one untyped JSON style block into a :class:`ThemeStyle`."""

    style: ThemeStyle = {}
    if not isinstance(raw, dict):
        return style
    obj: JsonObject = raw
    fg = obj.get("fg")
    if isinstance(fg, str):
        style["fg"] = fg
    bg = obj.get("bg")
    if isinstance(bg, str):
        style["bg"] = bg
    bold = obj.get("bold")
    if isinstance(bold, bool):
        style["bold"] = bold
    return style


def load_theme(name: str = "default") -> Theme:
    """Return the theme named ``name``.

    Built-in themes are defined above. A user file at
    :data:`CONFIG_PATH` can override any built-in or add new themes; its
    ``"theme"`` key names the default theme to load. The ``FCC_TUI_THEME``
    environment variable overrides both. Missing or unreadable config falls
    back to built-ins.
    """

    env_theme = os.environ.get("FCC_TUI_THEME")
    chosen: str = env_theme if (env_theme is not None and env_theme != "") else name

    overrides: dict[str, JsonObject] = {}
    data: JsonValue = {}
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            data = load_json_value(handle.read())
    except OSError:
        data = {}
    except ValueError:
        data = {}
    if isinstance(data, dict):
        data_obj: JsonObject = data
        env_from_file = data_obj.get("theme")
        if (
            isinstance(env_from_file, str)
            and env_from_file != ""
            and os.environ.get("FCC_TUI_THEME") is None
        ):
            chosen = env_from_file
        themes = data_obj.get("themes")
        if isinstance(themes, dict):
            overrides.update(
                {
                    theme_name: raw_styles
                    for theme_name, raw_styles in themes.items()
                    if isinstance(raw_styles, dict)
                }
            )

    base = BUILTIN_THEMES.get(chosen)
    if base is None:
        chosen = "default"
        base = BUILTIN_THEMES["default"]
    merged: dict[str, ThemeStyle] = {}
    user_styles = overrides.get(chosen, {})
    for role in _ROLE_KEYS:
        default_style = base.styles.get(role, _style("white", "black"))
        user_style = user_styles.get(role)
        merged[role] = (
            _parse_style(user_style) if isinstance(user_style, dict) else default_style
        )
    return Theme(name=base.name, styles=merged)


# -- renderer -----------------------------------------------------------------


class ThemeRenderer:
    """Allocates ``curses`` colour pairs for a :class:`Theme`."""

    def __init__(self, theme: Theme) -> None:
        self.theme = theme
        self._pairs: dict[str, int] = {}
        self._next_pair = 1

    def apply(self) -> None:
        """Initialise colour pairs against the current ``curses`` context."""

        if not curses.has_colors():
            return
        curses.start_color()
        with contextlib.suppress(curses.error):
            curses.use_default_colors()
        for role in _ROLE_KEYS:
            self._pairs[role] = self._allocate_pair(role)

    def _allocate_pair(self, role: str) -> int:
        style = self.theme.styles.get(role, {})
        fg = _COLORS.get(style.get("fg", "white"), 7)
        bg = _COLORS.get(style.get("bg", "black"), 0)
        pair = self._next_pair
        self._next_pair += 1
        with contextlib.suppress(curses.error):
            curses.init_pair(pair, fg, bg)
        return pair

    def attr(self, role: str) -> int:
        """Return the ``curses`` attribute for ``role``."""

        pair = self._pairs.get(role, 0)
        attrs = curses.color_pair(pair)
        if self.theme.styles.get(role, {}).get("bold", False):
            attrs |= curses.A_BOLD
        return attrs


__all__ = [
    "BUILTIN_THEMES",
    "CONFIG_PATH",
    "Theme",
    "ThemeRenderer",
    "load_theme",
    "theme_names",
]
