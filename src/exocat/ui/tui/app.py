"""Textual TUI application for ExoCat."""

from __future__ import annotations

import copy
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import Hit, Hits, Provider
from textual.screen import ModalScreen, Screen
from textual.widget import Widget

from exocat import __version__
from exocat.config import RunRecord, Settings, newest_run_record, validate_resume_change
from exocat.contract import parse_shot_filename
from exocat.data import exr, shots
from exocat.data.dataset import inspect_datasets
from exocat.errors import ConfigError, ExoCatError
from exocat.events import (
    EpochFinished,
    Event,
    LogEvent,
    ProgressEvent,
    RunFinished,
    WarningEvent,
    now_time,
)
from exocat.export.verify import _emit_verify_result, verify_dataset
from exocat.predict import predict_dataset
from exocat.training import auto as auto_module
from exocat.training import checkpoint, loop
from exocat.ui.logo import render_start_lines
from exocat.ui.tui import widgets as w

SETUP_FIELDS = (
    "epochs",
    "model_size",
    "perceptual_loss",
    "checkpoint_interval",
    "batch_size",
    "ema",
    "crop_size",
    "loss_domain",
    "resolution_stages",
    "seed",
    "symlog_b",
    "cache",
    "augmentations",
    "device",
)
CHOICE_FIELDS = {
    "model_size": ["auto", "S", "M", "L"],
    "loss_domain": ["symlog", "linear"],
    "device": ["auto", "cpu", "mps", "cuda"],
}
BOOL_FIELDS = {"perceptual_loss", "ema", "resolution_stages", "cache", "augmentations"}
FLOAT_FIELDS = {"symlog_b"}


def _torch_version_short() -> str:
    import torch

    return ".".join(torch.__version__.split("+")[0].split(".")[:2])


def _best_device() -> str:
    try:
        return auto_module.resolve_device("auto")
    except ExoCatError:
        return "cpu"


def _amp_label(device: str) -> str:
    kind = device.split(":")[0]
    if kind in {"mps", "cuda"}:
        return (
            "bf16"
            if kind == "cuda"
            and getattr(__import__("torch").cuda, "is_bf16_supported", lambda: False)()
            else "fp16"
        )
    return "fp32"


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
        app: ExoCatApp = self.app  # type: ignore[assignment]
        if not self.is_mounted:
            return
        width, height = app.size.width, app.size.height
        self.canvas().set_lines(self.build_lines(width, height))

    def build_lines(self, width: int, height: int) -> list[str]:
        raise NotImplementedError

    def on_key(self, event: events.Key) -> None:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        if app.handle_key(self, event):
            event.stop()
            event.prevent_default()


@dataclass
class AppState:
    work_dir: Path
    ascii_mode: bool
    no_color: bool
    device: str = field(default_factory=_best_device)
    datasets: list[str] = field(default_factory=list)
    setup_rows: list[w.SetupRow] = field(default_factory=list)
    setup_selected: int = 0
    setup_form_focus: bool = False
    setup_field: int = 0
    input_text: str = ""
    reset_input_on_screen: bool = True
    training: w.TrainingState | None = None
    done: w.DoneState | None = None
    inspect: w.InspectState | None = None
    previews: w.PreviewsState | None = None
    resume: w.ResumeState | None = None
    resume_record: RunRecord | None = None
    resume_current_epoch: int = 0
    log_screen_state: tuple[str, str, list[Event]] | None = None
    dirty_datasets: set[str] = field(default_factory=set)
    focus_log: bool = False
    edit_buffer: str = ""
    last_results: list[loop.TrainResult] = field(default_factory=list)
    last_run_dataset: str = ""


class ExoCatApp(App[int]):
    ENABLE_COMMAND_PALETTE = True
    CSS = """
    Screen { background: transparent; }
    Canvas { width: 100%; height: 1fr; background: transparent; }
    """
    BINDINGS = [
        Binding("ctrl+c", "interrupt", "", priority=True, show=False),
    ]

    def __init__(self, *, work_dir: Path, no_color: bool = False, ascii_mode: bool = False) -> None:
        super().__init__()
        self.state = AppState(work_dir=work_dir, ascii_mode=ascii_mode, no_color=no_color)
        self.queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.running = False
        self.stop_event = threading.Event()
        self.exit_after_stop = False
        self.ctrl_c_count = 0
        self._timer = None
        self._refresh_datasets()

    def _refresh_datasets(self) -> None:
        self.state.datasets = [p.name for p in shots.list_datasets(self.state.work_dir)]

    def get_default_screen(self) -> Screen:
        return StartScreen()

    def on_mount(self) -> None:
        self._timer = self.set_interval(0.1, self._drain_queue)
        self._training_elapsed = 0.0
        self._training_started = time.monotonic()

    def refresh_all(self) -> None:
        for screen in self.screen_stack:
            if isinstance(screen, (CanvasScreen, HelpScreen)):
                screen.refresh_screen()

    def screen_changed(self, screen: CanvasScreen) -> None:
        self.state.input_text = ""
        self.state.edit_buffer = ""
        self.state.focus_log = False
        self.call_after_refresh(self.refresh_all)

    def push_canvas(self, screen: CanvasScreen) -> None:
        self.push_screen(screen, callback=lambda _result: None)
        self.screen_changed(screen)

    def pop_canvas(self) -> None:
        self.pop_screen()
        self.state.input_text = ""
        self.call_after_refresh(self.refresh_all)

    def action_interrupt(self) -> None:
        if isinstance(self.screen, ModalScreen):
            self.pop_screen()
            return
        self.ctrl_c_count += 1
        if self.ctrl_c_count >= 2:
            os._exit(130)
        if self.running:
            self.stop_event.set()
            self.exit_after_stop = True
            return
        self.exit(return_code=130)

    def request_quit(self) -> None:
        if self.running:
            return
        if self.state.dirty_datasets:
            self.push_screen(ConfirmQuitScreen(sorted(self.state.dirty_datasets)))
            return
        self.exit(0)

    def handle_key(self, screen: CanvasScreen, event: events.Key) -> bool:
        key = event.key
        char = getattr(event, "character", None)
        if key == "escape":
            return self._handle_escape(screen)
        if isinstance(screen, SetupScreen):
            return self._handle_setup_key(screen, key, char)
        if isinstance(screen, ResumeScreen):
            return self._handle_resume_key(screen, key, char)
        if isinstance(screen, TrainingScreen):
            return self._handle_training_key(screen, key, char)
        if isinstance(screen, DoneScreen):
            return self._handle_done_key(screen, key, char)
        if isinstance(screen, InspectScreen):
            return self._handle_inspect_key(screen, key, char)
        if isinstance(screen, PreviewsScreen):
            return self._handle_previews_key(screen, key, char)
        return self._handle_generic_key(screen, key, char)

    def _handle_escape(self, screen: CanvasScreen) -> bool:
        if isinstance(
            screen,
            (
                SetupScreen,
                ResumeScreen,
                InspectScreen,
                DoneScreen,
                PreviewsScreen,
                ErrorScreen,
                LogScreen,
            ),
        ):
            self.pop_canvas()
            return True
        if isinstance(screen, TrainingScreen) and not self.running:
            self.pop_canvas()
            return True
        return False

    def _handle_text_input(self, key: str, char: str | None, *, enter_callback) -> bool:
        if key == "backspace":
            self.state.input_text = self.state.input_text[:-1]
            self.refresh_all()
            return True
        if key in {"enter", "return"}:
            if enter_callback is not None:
                enter_callback()
            return True
        if self.state.input_text == "":
            if key == "q" or char == "q":
                self.request_quit()
                return True
            if key in {"question_mark", "?"} or char == "?":
                self.open_help()
                return True
            if char == "/" or key == "slash":
                self.state.input_text = "/"
                self.refresh_all()
                return True
            return False
        if char and len(char) == 1 and char.isprintable():
            self.state.input_text += char
            self.refresh_all()
            return True
        return False

    def _handle_generic_key(self, screen: CanvasScreen, key: str, char: str | None) -> bool:
        if key == "up" and screen is InspectScreen:
            return False
        if key in {"enter", "return"} and self.state.input_text.strip().startswith("/"):
            command = self.state.input_text.strip()
            self.state.input_text = ""
            self.execute_slash(command)
            return True
        if key in {"enter", "return"} and not self.state.input_text:
            return False
        return self._handle_text_input(key, char, enter_callback=None)

    def _handle_inspect_key(self, screen: InspectScreen, key: str, char: str | None) -> bool:
        if key in {"up", "down"}:
            state = self.state.inspect
            if state is not None:
                delta = -1 if key == "up" else 1
                max_scroll = max(0, len(state.entries) - 6)
                state.scroll = max(0, min(state.scroll + delta, max_scroll))
                self.refresh_all()
            return True
        return self._handle_generic_key(screen, key, char)

    def _handle_previews_key(self, screen: PreviewsScreen, key: str, char: str | None) -> bool:
        state = self.state.previews
        if key in {"up", "down"} and state is not None:
            total = len(state.previews) + len(state.sheets)
            if total:
                state.selected = max(0, min(state.selected + (-1 if key == "up" else 1), total - 1))
                self.refresh_all()
            return True
        if key in {"enter", "return"} and state is not None:
            files = state.previews + state.sheets
            if files:
                name = files[state.selected].name
                folder = (
                    state.preview_folder
                    if state.selected < len(state.previews)
                    else state.sheets_folder
                )
                path = Path(folder.strip()) / name
                self._open_path(path)
            return True
        if key in {"enter", "return"} and self.state.input_text.strip().startswith("/"):
            return self._handle_generic_key(screen, key, char)
        return self._handle_generic_key(screen, key, char)

    def _open_path(self, path: Path) -> None:
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            elif sys.platform.startswith("linux"):
                subprocess.Popen(["xdg-open", str(path)])
            else:
                os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception:
            pass

    def _handle_done_key(self, screen: DoneScreen, key: str, char: str | None) -> bool:
        state = self.state.done
        if state is not None and key in {"up", "down"}:
            delta = -1 if key == "up" else 1
            if state.rows:
                state.selected = max(0, min(state.selected + delta, len(state.rows) - 1))
                self.refresh_all()
            return True
        if state is not None and key == "ctrl+r":
            rows = state.rows
            if rows:
                target = rows[state.selected].dataset
                self.open_resume(target)
            return True
        return self._handle_generic_key(screen, key, char)

    def _handle_training_key(self, screen: TrainingScreen, key: str, char: str | None) -> bool:
        state = self.state.training
        if key == "ctrl+l":
            self.state.focus_log = True
            return True
        if key == "tab":
            self.state.focus_log = not self.state.focus_log
            return True
        if state is not None and self.state.focus_log and key in {"up", "down"}:
            state.log_scroll = max(0, state.log_scroll + (1 if key == "up" else -1))
            self.refresh_all()
            return True
        if key in {"enter", "return"} and self.state.input_text.strip().startswith("/"):
            command = self.state.input_text.strip()
            self.state.input_text = ""
            self.execute_slash(command)
            return True
        if key in {"enter", "return"} and not self.state.input_text:
            return False
        return self._handle_text_input(key, char, enter_callback=None)

    def _handle_setup_key(self, screen: SetupScreen, key: str, char: str | None) -> bool:
        if key == "tab":
            if not self.running:
                self.state.setup_form_focus = not self.state.setup_form_focus
                self.state.edit_buffer = ""
                self.refresh_all()
            return True
        if key == "ctrl+a":
            if not self.running and self.state.setup_rows:
                self._copy_settings_to_all()
            return True
        if key in {"up", "down"} and not self.running:
            self._navigate_setup(key)
            return True
        if self.state.setup_form_focus and not self.running and self._handle_setup_edit(key, char):
            return True
        if key in {"enter", "return"}:
            if self.state.input_text.strip().startswith("/"):
                command = self.state.input_text.strip()
                self.state.input_text = ""
                self.execute_slash(command)
                return True
            self.start_training_from_setup()
            return True
        return self._handle_text_input(key, char, enter_callback=None)

    def _navigate_setup(self, key: str) -> None:
        delta = -1 if key == "up" else 1
        rows = self.state.setup_rows
        if self.state.setup_form_focus:
            self.state.setup_field = (self.state.setup_field + delta) % len(SETUP_FIELDS)
            self.state.edit_buffer = ""
        elif rows:
            self.state.setup_selected = max(
                0, min(self.state.setup_selected + delta, len(rows) - 1)
            )
        self.refresh_all()

    def _copy_settings_to_all(self) -> None:
        rows = self.state.setup_rows
        if not rows:
            return
        source = rows[self.state.setup_selected].settings
        for index, row in enumerate(rows):
            if index != self.state.setup_selected:
                row.settings = copy.deepcopy(source)
                row.edited = True
                self.state.dirty_datasets.add(row.name)
        self.refresh_all()

    def _handle_setup_edit(self, key: str, char: str | None) -> bool:
        rows = self.state.setup_rows
        if not rows:
            return False
        row = rows[self.state.setup_selected]
        field_name = SETUP_FIELDS[self.state.setup_field]
        settings = row.settings
        if key in {"left", "right"}:
            direction = -1 if key == "left" else 1
            settings = self._adjust_choice_or_number(settings, field_name, direction)
            self._apply_setup_change(row, settings)
            return True
        if key == "space":
            settings = self._adjust_choice_or_number(settings, field_name, 1)
            self._apply_setup_change(row, settings)
            return True
        if key in {"backspace", "enter", "return"} and self.state.edit_buffer:
            if key == "backspace":
                self.state.edit_buffer = self.state.edit_buffer[:-1]
            self._apply_edit_buffer(row, field_name)
            return True
        if char and self._is_numeric_char(field_name, char):
            self.state.edit_buffer += char
            self._apply_edit_buffer(row, field_name)
            return True
        return False

    def _is_numeric_char(self, field_name: str, char: str) -> bool:
        if field_name in BOOL_FIELDS or field_name in CHOICE_FIELDS:
            return False
        if field_name in FLOAT_FIELDS:
            return char.isdigit() or char == "."
        return char.isdigit()

    def _apply_edit_buffer(self, row: w.SetupRow, field_name: str) -> None:
        if not self.state.edit_buffer:
            return
        try:
            value: Any = (
                float(self.state.edit_buffer)
                if field_name in FLOAT_FIELDS
                else int(self.state.edit_buffer)
            )
        except ValueError:
            return
        settings = replace(row.settings, **{field_name: value})
        try:
            settings.validate()
            self._apply_setup_change(row, settings)
        except ConfigError:
            pass

    def _adjust_choice_or_number(
        self, settings: Settings, field_name: str, direction: int
    ) -> Settings:
        if field_name in BOOL_FIELDS:
            return replace(settings, **{field_name: not getattr(settings, field_name)})
        if field_name in CHOICE_FIELDS:
            choices = CHOICE_FIELDS[field_name]
            current = getattr(settings, field_name)
            index = choices.index(current) if current in choices else 0
            return replace(settings, **{field_name: choices[(index + direction) % len(choices)]})
        if field_name == "batch_size":
            current = settings.batch_size
            if current == "auto":
                return replace(settings, batch_size=1 if direction > 0 else 32)
            value = int(current) + direction
            if value < 1:
                return replace(settings, batch_size="auto")
            return replace(settings, batch_size=max(1, min(32, value)))
        if field_name in FLOAT_FIELDS:
            value = round(max(0.001, float(getattr(settings, field_name)) + 0.01 * direction), 4)
            return replace(settings, symlog_b=value)
        minimums = {"epochs": 1, "checkpoint_interval": 1, "crop_size": 1, "seed": 0}
        current_value = int(getattr(settings, field_name))
        new_value = max(minimums.get(field_name, 0), current_value + direction)
        return replace(settings, **{field_name: new_value})

    def _apply_setup_change(self, row: w.SetupRow, settings: Settings) -> None:
        try:
            settings.validate()
        except ConfigError:
            return
        changed = settings != row.settings
        row.settings = settings
        if changed:
            row.edited = True
            self.state.dirty_datasets.add(row.name)
        self.refresh_all()

    def _handle_resume_key(self, screen: ResumeScreen, key: str, char: str | None) -> bool:
        state = self.state.resume
        if state is None:
            return False
        if key in {"up", "down"}:
            state.field_index = (state.field_index + (-1 if key == "up" else 1)) % 2
            self.state.edit_buffer = ""
            self.refresh_all()
            return True
        if key in {"left", "right"}:
            delta = -1 if key == "left" else 1
            if state.field_index == 0:
                state.new_epochs = max(1, state.new_epochs + delta)
            else:
                state.new_interval = max(1, state.new_interval + delta)
            self.refresh_all()
            return True
        if char and char.isdigit():
            self.state.edit_buffer += char
            value = int(self.state.edit_buffer)
            if state.field_index == 0:
                state.new_epochs = max(1, value)
            else:
                state.new_interval = max(1, value)
            self.refresh_all()
            return True
        if key == "backspace":
            self.state.edit_buffer = self.state.edit_buffer[:-1]
            self.refresh_all()
            return True
        if key in {"enter", "return"}:
            if self.state.input_text.strip().startswith("/"):
                command = self.state.input_text.strip()
                self.state.input_text = ""
                self.execute_slash(command)
                return True
            self.submit_resume()
            return True
        return self._handle_text_input(key, char, enter_callback=None)

    def execute_slash(self, line: str) -> None:
        parts = line.strip().split()
        if not parts:
            return
        command = parts[0]
        argument = parts[1] if len(parts) > 1 else ""
        handlers = {
            "/inspect": lambda: self.command_inspect(),
            "/train": lambda: self.open_setup(),
            "/resume": lambda: self.command_resume(argument),
            "/predict": lambda: self.command_predict(argument),
            "/verify": lambda: self.command_verify(argument),
            "/stop": lambda: self.command_stop(),
            "/preview": lambda: self.command_preview(argument),
            "/help": lambda: self.open_help(),
            "/quit": lambda: self.request_quit(),
        }
        handler = handlers.get(command)
        if handler is None:
            self.push_error("", f"unknown command: {command}")
            return
        handler()

    def open_help(self) -> None:
        self.push_screen(HelpScreen())
        self.call_after_refresh(self.refresh_all)

    def push_error(self, dataset: str, message: str, hint: str | None = None) -> None:
        self.push_canvas(
            ErrorScreen(
                w.ErrorState(
                    dataset=dataset, message=message, hint=hint, ascii_mode=self.state.ascii_mode
                )
            )
        )

    def command_inspect(self) -> None:
        def worker() -> None:
            entries = inspect_datasets(self.state.work_dir)
            self.queue.put(("inspect_done", entries))

        threading.Thread(target=worker, daemon=True).start()

    def open_setup(self) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        self._refresh_datasets()
        rows = [self._build_setup_row(name) for name in self.state.datasets]
        self.state.setup_rows = rows
        self.state.setup_selected = 0
        self.state.setup_form_focus = False
        self.state.setup_field = 0
        self.push_canvas(SetupScreen())

    def _build_setup_row(self, name: str) -> w.SetupRow:
        dataset_dir = self.state.work_dir / name
        status = shots.dataset_root_status(dataset_dir)
        output_dir = dataset_dir / "output"
        newest = newest_run_record(output_dir, name)
        settings = newest[0].settings if newest is not None else Settings()
        if status == "empty":
            status_label = "empty"
        elif newest is not None and newest[0].status == "completed":
            status_label = "done"
        elif newest is not None and newest[0].status == "failed":
            status_label = "failed"
        else:
            status_label = status if status != "empty" else "empty"
        pairs, tests, width, height, dtype = self._quick_summary(dataset_dir)
        device = settings.device
        if device == "auto":
            try:
                device = auto_module.resolve_device("auto")
            except ExoCatError:
                device = "cpu"
        return w.SetupRow(
            name=name,
            status=status_label,
            pairs=pairs,
            tests=tests,
            width=width,
            height=height,
            settings=copy.deepcopy(settings),
            device=device,
            edited=False,
        )

    def _quick_summary(
        self, dataset_dir: Path
    ) -> tuple[int | None, int | None, int | None, int | None, str | None]:
        source = dataset_dir / "input" if (dataset_dir / "input").is_dir() else dataset_dir
        files = shots.list_exr_files(source)
        if not files:
            return None, None, None, None, None
        classify = shots.classify_files(dataset_dir.name, files)
        frame_sets = []
        for kind in ("in", "gt", "test"):
            frames = set()
            for path in classify[kind]:
                parsed = parse_shot_filename(path.name)
                if parsed is not None:
                    frames.add(parsed.frame)
            frame_sets.append(frames)
        pairs = len(frame_sets[0] & frame_sets[1]) if frame_sets[0] & frame_sets[1] else None
        tests = len(frame_sets[2]) if frame_sets[2] else 0
        first = classify["in"][0] if classify["in"] else files[0]
        try:
            info = exr.read_info(first)
            return pairs, tests, info.width, info.height, info.dtype
        except ExoCatError:
            return pairs, tests, None, None, None

    def start_training_from_setup(self) -> None:
        if self.running:
            return
        rows = self.state.setup_rows
        if not rows:
            return
        for row in rows:
            if row.status != "empty":
                try:
                    row.settings.validate()
                except ConfigError as exc:
                    self.push_error(row.name, exc.message, exc.hint)
                    return
        started = [row for row in rows]
        self.state.dirty_datasets.clear()
        for row in rows:
            row.edited = False
        self.begin_training(started)

    def begin_training(self, rows: list[w.SetupRow]) -> None:
        self.running = True
        self.stop_event = threading.Event()
        self.exit_after_stop = False
        self._training_started = time.monotonic()
        self._training_elapsed = 0.0
        self.state.last_results = []
        datasets = []
        for index, row in enumerate(rows):
            if row.status == "empty":
                datasets.append(w.TrainingDatasetRow(row.name, "skipped", "empty"))
            elif index == self._first_trainable_index(rows):
                datasets.append(w.TrainingDatasetRow(row.name, "training", "0%"))
            else:
                datasets.append(w.TrainingDatasetRow(row.name, "queued", ""))
        first_name = next((row.name for row in rows if row.status != "empty"), rows[0].name)
        self.state.training = w.TrainingState(
            version=__version__,
            dataset=first_name,
            device=self.state.device,
            datasets=datasets,
            torch_version=_torch_version_short(),
            amp=_amp_label(self.state.device),
            ascii_mode=self.state.ascii_mode,
            input_text="",
        )
        self.state.last_run_dataset = first_name
        self.push_canvas(TrainingScreen())
        settings_rows = [(row.name, row.settings) for row in rows]
        threading.Thread(target=self._training_worker, args=(settings_rows,), daemon=True).start()

    @staticmethod
    def _first_trainable_index(rows: list[w.SetupRow]) -> int:
        for index, row in enumerate(rows):
            if row.status != "empty":
                return index
        return 0

    def _training_worker(self, rows: list[tuple[str, Settings]]) -> None:
        results: list[loop.TrainResult] = []
        for name, settings in rows:
            if self.stop_event.is_set():
                break
            dataset_dir = self.state.work_dir / name
            self.queue.put(("dataset_started", (name, settings)))
            if shots.dataset_root_status(dataset_dir) == "empty":
                timestamp = now_time()
                warning = WarningEvent(
                    timestamp=timestamp, dataset=name, message="no EXR files, skipped"
                )
                finished = RunFinished(
                    timestamp=timestamp, dataset=name, status="skipped", reason="no EXR files"
                )
                self.queue.put(("event", warning))
                self.queue.put(("event", finished))
                results.append(
                    loop.TrainResult(dataset=name, status="skipped", message="no EXR files")
                )
                continue

            def emit(event: Event) -> None:
                self.queue.put(("event", event))

            result = loop.train_dataset(
                name,
                dataset_dir,
                settings,
                emit=emit,
                stop_event=self.stop_event,
            )
            results.append(result)
            if result.status == "stopped":
                break
        self.queue.put(("training_done", results))

    def begin_resume(self, dataset: str, epochs: int, checkpoint_interval: int) -> None:
        if self.running:
            return
        self.running = True
        self.stop_event = threading.Event()
        self.exit_after_stop = False
        self._training_started = time.monotonic()
        self._training_elapsed = 0.0
        record = self.state.resume_record
        device = record.device if record is not None else self.state.device
        self.state.training = w.TrainingState(
            version=__version__,
            dataset=dataset,
            device=device,
            datasets=[w.TrainingDatasetRow(dataset, "training", "0%")],
            torch_version=_torch_version_short(),
            amp=_amp_label(device),
            ascii_mode=self.state.ascii_mode,
            input_text="",
        )
        self.state.last_run_dataset = dataset
        self.push_canvas(TrainingScreen())

        def worker() -> None:
            self.queue.put(("dataset_started", (dataset, None)))

            def emit(event: Event) -> None:
                self.queue.put(("event", event))

            result = loop.resume_dataset(
                dataset,
                self.state.work_dir / dataset,
                epochs=epochs,
                checkpoint_interval=checkpoint_interval,
                emit=emit,
                stop_event=self.stop_event,
            )
            self.queue.put(("training_done", [result]))

        threading.Thread(target=worker, daemon=True).start()

    def command_resume(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.push_error("", "usage: /resume <dataset>")
            return
        self.open_resume(dataset)

    def open_resume(self, dataset: str) -> None:
        dataset_dir = self.state.work_dir / dataset
        if not dataset_dir.is_dir():
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        found = newest_run_record(dataset_dir / "output", dataset)
        if found is None:
            self.push_error(dataset, f"no run record found for {dataset}")
            return
        record, _path = found
        checkpoint_pair = checkpoint.latest_checkpoint(dataset_dir / "output", record.suffix)
        if checkpoint_pair is None:
            self.push_error(dataset, f"no checkpoint found for {dataset}")
            return

        meta_path = checkpoint_pair[0]
        try:
            import json

            epoch = int(json.loads(meta_path.read_text())["epoch"])
        except Exception:
            epoch = record.epochs_completed
        self.state.resume_record = record
        self.state.resume_current_epoch = epoch
        self.state.resume = w.ResumeState(
            dataset=dataset,
            suffix=record.suffix,
            old_settings=record.settings,
            new_epochs=max(record.settings.epochs, epoch + 1),
            new_interval=record.settings.checkpoint_interval,
            ascii_mode=self.state.ascii_mode,
        )
        self.push_canvas(ResumeScreen())

    def submit_resume(self) -> None:
        state = self.state.resume
        record = self.state.resume_record
        if state is None or record is None:
            return
        candidate = replace(
            record.settings,
            epochs=state.new_epochs,
            checkpoint_interval=state.new_interval,
        )
        try:
            validate_resume_change(record.settings, candidate, self.state.resume_current_epoch)
        except ConfigError as exc:
            self.push_error(state.dataset, exc.message, exc.hint)
            return
        self.begin_resume(state.dataset, state.new_epochs, state.new_interval)

    def resume_last(self) -> None:
        last = self.state.last_run_dataset
        if not last and self.state.done is not None and self.state.done.rows:
            last = self.state.done.rows[self.state.done.selected].dataset
        if not last:
            self.push_error("", "no run to resume")
            return
        self.open_resume(last)

    def command_predict_for_last(self) -> None:
        name = self.state.last_run_dataset or (
            self.state.datasets[0] if self.state.datasets else ""
        )
        self.command_predict(name)

    def command_verify_for_last(self) -> None:
        name = self.state.last_run_dataset or (
            self.state.datasets[0] if self.state.datasets else ""
        )
        self.command_verify(name)

    def command_stop(self) -> None:
        if self.running:
            self.stop_event.set()
        else:
            self.push_error("", "no active run to stop")

    def command_predict(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.push_error("", "usage: /predict <dataset>")
            return
        dataset_dir = self.state.work_dir / dataset
        if not dataset_dir.is_dir():
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        self.state.log_screen_state = ("PREDICT", dataset, [])
        self.push_canvas(LogScreen())
        threading.Thread(target=self._predict_worker, args=(dataset,), daemon=True).start()

    def _predict_worker(self, dataset: str) -> None:
        try:
            result = predict_dataset(dataset, self.state.work_dir / dataset)
            events: list[Event] = [
                LogEvent(tag="predict", message=f"{path.parent.name}/{path.name}")
                for path in result.files
            ]
            events.append(
                LogEvent(
                    tag="predict", message=f"{len(result.files)} frames written to {result.folder}"
                )
            )
            self.queue.put(("operation_log", ("PREDICT", dataset, events)))
        except ExoCatError as exc:
            self.queue.put(("operation_error", (dataset, exc.message, exc.hint)))

    def command_verify(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.push_error("", "usage: /verify <dataset>")
            return
        dataset_dir = self.state.work_dir / dataset
        if not dataset_dir.is_dir():
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        self.state.log_screen_state = ("VERIFY", dataset, [])
        self.push_canvas(LogScreen())
        threading.Thread(target=self._verify_worker, args=(dataset,), daemon=True).start()

    def _verify_worker(self, dataset: str) -> None:
        events: list[Event] = []

        class Collector:
            def __call__(self, event: Event) -> None:
                events.append(event)

        try:
            result = verify_dataset(dataset, self.state.work_dir / dataset)
            _emit_verify_result(result, Collector())
            self.queue.put(("operation_log", ("VERIFY", dataset, events)))
        except ExoCatError as exc:
            self.queue.put(("operation_error", (dataset, exc.message, exc.hint)))

    def command_preview(self, dataset: str) -> None:
        name = dataset or self.state.last_run_dataset
        if not name:
            self._refresh_datasets()
            name = self.state.datasets[0] if self.state.datasets else ""
        if not name:
            self.push_error("", "no dataset selected for previews")
            return
        dataset_dir = self.state.work_dir / name
        found = newest_run_record(dataset_dir / "output", name)
        if found is None:
            self.push_error(name, f"no run record found for {name}")
            return
        record, _path = found
        suffix = record.suffix
        output_dir = dataset_dir / "output"
        results = [r for r in self.state.last_results if r.dataset == name]
        if results and results[-1].run_suffix:
            suffix = results[-1].run_suffix
        preview_dir = output_dir / f"previews_{suffix}"
        sheets_dir = output_dir / f"contact_sheets_{suffix}"
        previews = (
            [
                w.PreviewFile(
                    path.name,
                    "input | output, view transform"
                    if path.suffix == ".png"
                    else "output channels, scene-linear",
                )
                for path in sorted(preview_dir.glob("*"))
            ]
            if preview_dir.is_dir()
            else []
        )
        sheets = (
            [
                w.PreviewFile(path.name, "input | gt | output")
                for path in sorted(sheets_dir.glob("*.png"))
            ]
            if sheets_dir.is_dir()
            else []
        )
        if not previews and not sheets:
            self.push_error(name, "no previews found for this dataset")
            return
        try:
            rel_preview = preview_dir.relative_to(Path.cwd())
        except ValueError:
            rel_preview = preview_dir
        try:
            rel_sheets = sheets_dir.relative_to(Path.cwd())
        except ValueError:
            rel_sheets = sheets_dir
        self.state.previews = w.PreviewsState(
            dataset=name,
            preview_folder=str(rel_preview) + "/",
            previews=previews,
            sheets_folder=str(rel_sheets) + "/" if sheets else "",
            sheets=sheets,
            ascii_mode=self.state.ascii_mode,
        )
        self.push_canvas(PreviewsScreen())

    def _drain_queue(self) -> None:
        if self.running:
            self._training_elapsed = time.monotonic() - self._training_started
        changed = False
        while True:
            try:
                kind, payload = self.queue.get_nowait()
            except queue.Empty:
                break
            changed = True
            self._handle_queue_item(kind, payload)
        if changed:
            self.refresh_all()

    def _handle_queue_item(self, kind: str, payload: Any) -> None:
        if kind == "event":
            self._handle_event(payload)
        elif kind == "dataset_started":
            self._handle_dataset_started(payload)
        elif kind == "training_done":
            self._handle_training_done(payload)
        elif kind == "inspect_done":
            self.state.inspect = w.InspectState(entries=payload, ascii_mode=self.state.ascii_mode)
            self.push_canvas(InspectScreen())
        elif kind == "operation_log":
            mode, dataset, events = payload
            self.state.log_screen_state = (mode, dataset, events)
            self.refresh_all()
        elif kind == "operation_error":
            dataset, message, hint = payload
            self.push_error(dataset, message, hint)

    def _handle_dataset_started(self, payload: tuple[str, Settings | None]) -> None:
        name, settings = payload
        training = self.state.training
        if training is None:
            return
        training.dataset = name
        training.events = []
        training.epoch = 0
        training.step = 0
        training.loss = 0.0
        training.sparkline_values = []
        training.sparkline = ""
        if settings is not None:
            training.total_epochs = settings.epochs
            training.batch = int(settings.batch_size) if settings.batch_size != "auto" else 1
            training.crop = settings.crop_size
        for row in training.datasets:
            if row.name == name:
                row.status = "training"
                row.detail = "0%"
            elif row.status == "training":
                row.status = "queued"
        self.state.last_run_dataset = name

    def _handle_event(self, event: Event) -> None:
        training = self.state.training
        if training is not None and isinstance(event, Event):
            if not isinstance(event, RunFinished):
                training.events.append(event)
            if len(training.events) > 500:
                training.events = training.events[-500:]
        if isinstance(event, ProgressEvent) and training is not None:
            training.epoch = event.epoch
            training.total_epochs = event.total_epochs
            training.step = event.step
            training.total_steps = event.total_steps
            training.loss = event.loss
            training.sparkline_values.append(event.loss)
            training.sparkline_values = training.sparkline_values[-12:]
            training.sparkline = ""
            if not training.loss_first:
                training.loss_first = event.loss
            training.loss_last = event.loss
            training.psnr = event.psnr
            training.baseline_psnr = event.baseline_psnr
            training.delta = event.delta
            training.speed = event.speed
            training.eta_seconds = event.eta
            training.stage = event.stage
            training.stage_count = event.stage_count
            training.stage_label = event.stage_label
            training.memory_used_gb = event.memory_used_gb
            training.memory_total_gb = event.memory_total_gb
            training.batch = event.batch
            training.crop = event.crop
            self._update_dataset_progress(training, event.epoch, event.total_epochs)
        elif isinstance(event, EpochFinished) and training is not None:
            training.epoch = event.epoch
            training.total_epochs = event.total_epochs
            training.step = event.step
            training.total_steps = event.total_steps
            training.loss = event.loss
            training.psnr = event.psnr
            training.baseline_psnr = event.baseline_psnr
            training.delta = event.delta
            training.lr = getattr(event, "lr", 1e-3)
            training.speed = event.speed
            training.eta_seconds = event.eta
            training.stage = event.stage
            training.stage_label = event.stage_label
            training.memory_used_gb = event.memory_used_gb
            training.memory_total_gb = event.memory_total_gb
            training.batch = event.batch
            training.crop = event.crop
            self._update_dataset_progress(training, event.epoch, event.total_epochs)
        elif isinstance(event, RunFinished) and training is not None:
            status_map = {
                "done": "done",
                "failed": "failed",
                "skipped": "skipped",
                "stopped": "queued",
            }
            for row in training.datasets:
                if row.name == event.dataset:
                    row.status = status_map.get(event.status, event.status)
                    row.detail = (
                        f"{event.epochs_completed} ep" if event.status == "done" else event.reason
                    )

    @staticmethod
    def _update_dataset_progress(training: w.TrainingState, epoch: int, total: int) -> None:
        percent = int(round(100 * epoch / total)) if total else 0
        for row in training.datasets:
            if row.name == training.dataset:
                row.status = "training"
                row.detail = f"{percent}%"

    def _handle_training_done(self, results: list[loop.TrainResult]) -> None:
        self.running = False
        self._training_elapsed = time.monotonic() - self._training_started
        self.state.last_results = results
        if self.state.training is not None:
            self.state.training.elapsed_seconds = self._training_elapsed
        rows = [self._done_row(result) for result in results]
        self.state.done = w.DoneState(rows=rows, selected=0, ascii_mode=self.state.ascii_mode)
        if self.exit_after_stop:
            self.exit(130)
            return
        self.push_canvas(DoneScreen())
        if results:
            self.state.last_run_dataset = results[-1].dataset

    def _done_row(self, result: loop.TrainResult) -> w.DoneRow:
        status = (
            "done"
            if result.status == "done"
            else "failed"
            if result.status == "failed"
            else "skipped"
            if result.status == "skipped"
            else "skipped"
        )
        note = ""
        if result.status == "failed":
            note = result.error.message if result.error is not None else result.message
        elif result.status == "skipped":
            note = f"skipped: {result.message}"
        elif result.status == "stopped":
            note = "stopped"
        metrics = result.metrics or {}
        model_path = ""
        if result.final_model is not None:
            try:
                model_path = str(result.final_model.relative_to(Path.cwd()))
            except ValueError:
                model_path = str(result.final_model)
        return w.DoneRow(
            dataset=result.dataset,
            status=status,
            psnr=metrics.get("psnr"),
            baseline=metrics.get("baseline_psnr"),
            delta=metrics.get("delta"),
            epochs=result.epochs_completed if result.status == "done" else None,
            elapsed_seconds=result.elapsed if result.status == "done" else None,
            note=note,
            model_path=model_path,
            can_resume=result.final_model is not None and result.status in {"done", "stopped"},
        )


class StartScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        app._refresh_datasets()
        lines = render_start_lines(
            version=__version__,
            mode="idle",
            device=app.state.device,
            torch_version=_torch_version_short(),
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
        app: ExoCatApp = self.app  # type: ignore[assignment]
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
        lines = w.render_setup(state, width=width)
        if app.state.setup_form_focus and app.state.setup_rows:
            selected = app.state.setup_selected
            field = SETUP_FIELDS[app.state.setup_field]
            lines = _mark_setup_field(lines, selected, field)
        return lines


def _mark_setup_field(lines: list[str], selected: int, field: str) -> list[str]:
    return lines


class ResumeScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        state = app.state.resume
        if state is None:
            return []
        state.input_text = app.state.input_text
        state.ascii_mode = app.state.ascii_mode
        return w.render_resume(state, width=width)


class InspectScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        state = app.state.inspect
        if state is None:
            return []
        state.ascii_mode = app.state.ascii_mode
        return w.render_inspect(state, width=width)


class TrainingScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        state = app.state.training
        if state is None:
            return []
        state.input_text = app.state.input_text
        state.ascii_mode = app.state.ascii_mode
        state.elapsed_seconds = getattr(app, "_training_elapsed", 0.0)
        return w.render_training(state, width=width, height=height)


class DoneScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app: ExoCatApp = self.app  # type: ignore[assignment]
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
        app: ExoCatApp = self.app  # type: ignore[assignment]
        self.error_state.ascii_mode = app.state.ascii_mode
        return w.render_error(self.error_state, width=width)


class PreviewsScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        state = app.state.previews
        if state is None:
            return []
        state.ascii_mode = app.state.ascii_mode
        return w.render_previews(state, width=width)


class LogScreen(CanvasScreen):
    def build_lines(self, width: int, height: int) -> list[str]:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        state = app.state.log_screen_state
        if state is None:
            return []
        mode, dataset, events = state
        inner = max(20, width - 4)
        g = {"separator": "-" if app.state.ascii_mode else "·"}
        from exocat.events import format_log_lines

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
        app: ExoCatApp = self.app  # type: ignore[assignment]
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
        app: ExoCatApp = self.app  # type: ignore[assignment]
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


class ExoCatCommands(Provider):
    async def search(self, query: str) -> Hits:
        app: ExoCatApp = self.app  # type: ignore[assignment]
        matcher = self.matcher(query)
        commands = [
            ("Inspect datasets", lambda: app.execute_slash("/inspect")),
            ("Train datasets", lambda: app.execute_slash("/train")),
            ("Resume last run", lambda: app.resume_last()),
            ("Run predict", lambda: app.command_predict_for_last()),
            ("Run verify", lambda: app.command_verify_for_last()),
            ("Show previews", lambda: app.execute_slash("/preview")),
            ("Help", lambda: app.execute_slash("/help")),
            ("Quit", lambda: app.execute_slash("/quit")),
        ]
        for name, callback in commands:
            score = matcher.match(name)
            if score > 0:
                yield Hit(score, matcher.highlight(name), callback, text=name)


ExoCatApp.COMMANDS = ExoCatApp.COMMANDS | {ExoCatCommands}


def run_tui(*, work_dir: Path, no_color: bool = False, ascii_mode: bool = False) -> int:
    app = ExoCatApp(work_dir=work_dir, no_color=no_color, ascii_mode=ascii_mode)
    app.run()
    return int(app.return_code or 0)
