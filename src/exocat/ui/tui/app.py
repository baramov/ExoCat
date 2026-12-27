"""Textual TUI application for ExoCat."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from textual import events
from textual.app import App
from textual.binding import Binding
from textual.command import Hit, Hits, Provider
from textual.screen import Screen

from exocat import gpu
from exocat.config import RunRecord
from exocat.data import shots
from exocat.events import Event
from exocat.training import loop
from exocat.ui.tui import widgets as w
from exocat.ui.tui.controller import KeyActionsMixin
from exocat.ui.tui.screens import Canvas as Canvas
from exocat.ui.tui.screens import CanvasScreen, StartScreen
from exocat.ui.tui.workers import SessionActionsMixin, best_device


@dataclass
class AppState:
    work_dir: Path
    ascii_mode: bool
    no_color: bool
    device: str = field(default_factory=best_device)
    datasets: list[str] = field(default_factory=list)
    setup_rows: list[w.SetupRow] = field(default_factory=list)
    setup_selected: int = 0
    setup_form_focus: bool = False
    setup_field: int = 0
    input_text: str = ""
    training: w.TrainingState | None = None
    done: w.DoneState | None = None
    inspect: w.InspectState | None = None
    previews: w.PreviewsState | None = None
    gpu_infos: list[gpu.GpuInfo] = field(default_factory=list)
    gpu_select: w.GpuSelectState | None = None
    resume: w.ResumeState | None = None
    resume_record: RunRecord | None = None
    resume_current_epoch: int = 0
    log_screen_state: tuple[str, str, list[Event]] | None = None
    edit_buffer: str = ""
    last_results: list[loop.TrainResult] = field(default_factory=list)
    last_run_dataset: str = ""


class ExoCatApp(KeyActionsMixin, SessionActionsMixin, App[int]):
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
        self.state.gpu_infos = gpu.detect_cuda_gpus()
        self.queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.active_processes: list[Any] = []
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

    def on_key(self, event: events.Key) -> None:
        if isinstance(self.screen, CanvasScreen) and self.handle_key(self.screen, event):
            event.stop()
            event.prevent_default()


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
            ("Select GPUs", lambda: app.execute_slash("/selectgpu")),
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
