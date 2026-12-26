"""Textual screen classes and the line canvas widget."""

from __future__ import annotations

import os

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.screen import ModalScreen, Screen
from textual.widget import Widget

from exocat import __version__
from exocat.events import format_log_lines
from exocat.ui.logo import render_start_lines
from exocat.ui.tui import widgets as w


def torch_version_short() -> str:
    import torch

    return ".".join(torch.__version__.split("+")[0].split(".")[:2])


class Canvas(Widget):
    can_focus = True

    def __init__(self) -> None:
        super().__init__()
        self.plain_lines: list[str] = []
        self._renderable = Text(no_wrap=True, overflow="ignore")

    def set_lines(self, lines: list[str]) -> None:
        self.plain_lines = lines
        combined = Text(no_wrap=True, overflow="ignore")
        app = self.app
        no_color = bool(getattr(getattr(app, "state", None), "no_color", False))
        if no_color:
            styled = [Text(line, no_wrap=True, overflow="ignore") for line in lines]
        else:
            styled = w.style_lines(lines)
        for index, line in enumerate(styled):
            if index:
                combined.append("\n")
            combined.append_text(line)
        self._renderable = combined
        self.refresh(layout=True)

    def render(self) -> Text:
        return self._renderable


class CanvasScreen(Screen[None]):
    def compose(self) -> ComposeResult:
        yield Canvas()

    def canvas(self) -> Canvas:
        return self.query_one(Canvas)

    def on_mount(self) -> None:
        self.canvas().focus()
        self.refresh_screen()

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh_screen()

    def on_screen_resume(self) -> None:
        if self.is_mounted:
            self.canvas().focus()
            self.refresh_screen()

    def refresh_screen(self) -> None:
        app = self.app  # type: ignore[assignment]
        if not self.is_mounted:
            return
        width, height = app.size.width, app.size.height
        self.canvas().set_lines(self.build_lines(width, height))

    def build_lines(self, width: int, height: int) -> list[str]:
        raise NotImplementedError

    def on_key(self, event: events.Key) -> None:
        app = self.app  # type: ignore[assignment]
        if app.handle_key(self, event):
            event.stop()
            event.prevent_default()


class StartScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        app._refresh_datasets()
        lines = render_start_lines(
            version=__version__,
            mode="idle",
            device=app.state.device,
            torch_version=torch_version_short(),
            dataset_count=len(app.state.datasets),
            ascii_mode=app.state.ascii_mode,
            term_dumb=os.environ.get("TERM", "") == "dumb",
            width=width,
        )
        if app.state.input_text:
            lines.append("  > " + app.state.input_text)
        return lines


class SetupScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        state = w.SetupState(
            rows=app.state.setup_rows,
            selected=app.state.setup_selected,
            form_focus=app.state.setup_form_focus,
            field_index=app.state.setup_field,
            device=app.state.device,
            input_text=app.state.input_text,
            ascii_mode=app.state.ascii_mode,
            locked=app.running,
        )
        return w.render_setup(state, width=width)


class ResumeScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        state = app.state.resume
        if state is None:
            return []
        state.input_text = app.state.input_text
        state.ascii_mode = app.state.ascii_mode
        return w.render_resume(state, width=width)


class InspectScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        state = app.state.inspect
        if state is None:
            return []
        state.input_text = app.state.input_text
        state.ascii_mode = app.state.ascii_mode
        return w.render_inspect(state, width=width)


class TrainingScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        state = app.state.training
        if state is None:
            return []
        state.input_text = app.state.input_text
        state.ascii_mode = app.state.ascii_mode
        state.elapsed_seconds = getattr(app, "_training_elapsed", 0.0)
        return w.render_training(state, width=width, height=height)


class DoneScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        state = app.state.done
        if state is None:
            return []
        state.input_text = app.state.input_text
        state.ascii_mode = app.state.ascii_mode
        return w.render_done(state, width=width)


class ErrorScreen(CanvasScreen):
    def __init__(self, error_state: w.ErrorState) -> None:
        super().__init__()
        self.error_state = error_state

    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        self.error_state.ascii_mode = app.state.ascii_mode
        return w.render_error(self.error_state, width=width)


class PreviewsScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        state = app.state.previews
        if state is None:
            return []
        state.input_text = app.state.input_text
        state.ascii_mode = app.state.ascii_mode
        return w.render_previews(state, width=width)


class LogScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app = self.app  # type: ignore[assignment]
        state = app.state.log_screen_state
        if state is None:
            return []
        mode, dataset, events = state
        inner = max(20, width - 4)
        g = {"separator": "-" if app.state.ascii_mode else "·"}

        log_lines: list[str] = []
        for event in events:
            log_lines.extend(format_log_lines(event, width=inner))
        if not log_lines:
            log_lines = [f"running {mode.lower()} for {dataset}..."]
        body = log_lines
        lines = [_top_border(f"exocat ─ {mode} {g['separator']} {dataset}", width)]
        lines.extend("│ " + w.pad_cell(line, inner) + " │" for line in body)
        lines.append("╰─ esc back " + "─" * max(0, width - 13) + "╯")
        return lines


class HelpScreen(ModalScreen[None]):
    def compose(self) -> ComposeResult:
        yield Canvas()

    def on_mount(self) -> None:
        self.query_one(Canvas).focus()
        self.refresh_screen()

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh_screen()

    def refresh_screen(self) -> None:
        app = self.app  # type: ignore[assignment]
        if not self.is_mounted:
            return
        width = app.size.width
        lines = w.render_help(w.HelpState(ascii_mode=app.state.ascii_mode), width=width)
        self.query_one(Canvas).set_lines(lines)

    def on_key(self, event: events.Key) -> None:
        if event.key in {"escape", "question_mark", "q"}:
            self.app.pop_screen()
            event.stop()


class ConfirmQuitScreen(ModalScreen[None]):
    def __init__(self, datasets: list[str]) -> None:
        super().__init__()
        self.datasets = datasets

    def compose(self) -> ComposeResult:
        yield Canvas()

    def on_mount(self) -> None:
        self.query_one(Canvas).focus()
        self.refresh_screen()

    def refresh_screen(self) -> None:
        app = self.app  # type: ignore[assignment]
        if not self.is_mounted:
            return
        width = app.size.width
        n = len(self.datasets)
        message = f"{n} dataset(s) have unsaved settings that were never used."
        hint = "Quit anyway? press y to quit, n or esc to cancel"
        lines = w.render_error(
            w.ErrorState("quit", message, hint, ascii_mode=app.state.ascii_mode), width=width
        )
        self.query_one(Canvas).set_lines(lines)

    def on_key(self, event: events.Key) -> None:
        if event.key in {"y"} or getattr(event, "character", "") == "y":
            self.app.exit(0)
            event.stop()
        elif event.key in {"n", "escape"} or getattr(event, "character", "") == "n":
            self.app.pop_screen()
            event.stop()


def _top_border(label: str, width: int) -> str:
    from rich.cells import cell_len

    fill = max(0, width - 5 - cell_len(label))
    return "╭─ " + label + " " + "─" * fill + "╮"
