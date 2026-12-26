"""Colours, glyphs and display-width helpers shared by the interfaces."""

from __future__ import annotations

from rich.cells import cell_len, set_cell_size

PALETTE = {
    "text": "#D7D7D7",
    "muted": "#7C7C7C",
    "border": "#3A3A3A",
    "accent": "#58C4DD",
    "success": "#7FD18B",
    "warning": "#E6C36A",
    "error": "#F08A8A",
}

UNICODE_GLYPHS = {
    "selected": "▸",
    "edited": "*",
    "done": "✓",
    "failed": "✗",
    "running": "●",
    "queued": "○",
    "skipped": "!",
    "separator": "·",
    "ellipsis": "…",
}

ASCII_GLYPHS = {
    "selected": ">",
    "edited": "*",
    "done": "v",
    "failed": "x",
    "running": "*",
    "queued": "o",
    "skipped": "!",
    "separator": "-",
    "ellipsis": "...",
}

UNICODE_SPARKLINE = "▁▂▃▄▅▆▇"
ASCII_SPARKLINE = "_.-=+*#"
UNICODE_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
ASCII_SPINNER = "|/-\\"
BLOCK_FILLED = "█"
BLOCK_EMPTY = "░"


def glyphs(ascii_mode: bool = False) -> dict[str, str]:
    return ASCII_GLYPHS if ascii_mode else UNICODE_GLYPHS


def sparkline_chars(ascii_mode: bool = False) -> str:
    return ASCII_SPARKLINE if ascii_mode else UNICODE_SPARKLINE


def spinner_chars(ascii_mode: bool = False) -> str:
    return ASCII_SPINNER if ascii_mode else UNICODE_SPINNER


def ansi(role: str, text: str) -> str:
    color = PALETTE.get(role, PALETTE["text"])
    red, green, blue = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    return f"\x1b[38;2;{red};{green};{blue}m{text}\x1b[0m"


def cell_width(text: str) -> int:
    return cell_len(text)


def pad_cell(text: str, width: int, align: str = "left") -> str:
    if width <= 0:
        return ""
    clipped = text if cell_len(text) <= width else set_cell_size(text, width)
    missing = width - cell_len(clipped)
    if missing <= 0:
        return clipped
    if align == "right":
        return " " * missing + clipped
    if align == "center":
        left = missing // 2
        return " " * left + clipped + " " * (missing - left)
    return clipped + " " * missing


def fit_tail(text: str, width: int, *, ellipsis: str = "…", align: str = "left") -> str:
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return pad_cell(text, width, align)
    if cell_len(ellipsis) >= width:
        return set_cell_size(ellipsis, width)
    budget = width - cell_len(ellipsis)
    return pad_cell(set_cell_size(text, budget) + ellipsis, width, align)


def fit_middle(text: str, width: int, *, ellipsis: str = "…") -> str:
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return pad_cell(text, width)
    if cell_len(ellipsis) >= width:
        return set_cell_size(ellipsis, width)
    budget = width - cell_len(ellipsis)
    left = budget // 2
    right = budget - left
    prefix = set_cell_size(text, left)
    suffix = ""
    if right > 0:
        chars = list(text)
        collected = ""
        taken: list[str] = []
        for char in reversed(chars):
            candidate = char + collected
            if cell_len(candidate) > right:
                break
            collected = candidate
            taken.append(char)
        suffix = collected
    return pad_cell(prefix + ellipsis + suffix, width)
