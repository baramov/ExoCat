"""Plain log and JSON-lines reporters for the event stream."""

from __future__ import annotations

import shutil
import sys
from typing import TextIO

from exocat.events import Event, ProgressEvent, format_log_lines
from exocat.ui.theme import ansi

_SUMMARY_TAGS = {"done", "ckpt", "preview", "resume"}
_COLORED_TAGS = {
    "warn": "warning",
    "error": "error",
    "ckpt": "success",
    "done": "success",
    "preview": "success",
}


class PlainReporter:
    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        json_mode: bool = False,
        no_color: bool = False,
        color: bool | None = None,
        width: int | None = None,
        show_progress: bool = False,
    ) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.json_mode = json_mode
        self.no_color = no_color
        if color is None:
            self.color = (not no_color) and bool(getattr(self.stream, "isatty", lambda: False)())
        else:
            self.color = color and not no_color
        if width is None:
            width = shutil.get_terminal_size((88, 24)).columns
        self.width = max(40, int(width))
        self.show_progress = show_progress

    def _write(self, text: str) -> None:
        self.stream.write(text + "\n")

    def __call__(self, event: Event) -> None:
        if self.json_mode:
            self._write(event.to_json())
            return
        if isinstance(event, ProgressEvent) and not self.show_progress:
            return
        lines = format_log_lines(event, width=self.width)
        for line in lines:
            self._write(self._colorize(line, event) if self.color else line)

    @staticmethod
    def _colorize(line: str, event: Event) -> str:
        role = _COLORED_TAGS.get(event.tag, "muted")
        if len(line) < 19:
            return line
        return line[:10] + ansi(role, line[10:19]) + line[19:]

    def write_raw(self, message: str) -> None:
        if self.json_mode:
            return
        self._write(message)
