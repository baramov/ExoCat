"""Key handling and edit actions for the Textual TUI."""

from __future__ import annotations

import contextlib
import copy
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from textual import events
from textual.screen import ModalScreen

from exocat.config import Settings, parse_gpu, save_dataset_settings
from exocat.errors import ConfigError
from exocat.gpu import toggle_gpu_enabled
from exocat.ui.logo import START_MENU_ITEMS
from exocat.ui.tui import widgets as w
from exocat.ui.tui.screens import (
    CanvasScreen,
    CommandPalette,
    DatasetPickerScreen,
    DoneScreen,
    ErrorScreen,
    GpuSelectScreen,
    HelpScreen,
    InspectScreen,
    LogScreen,
    PreviewsScreen,
    ResumeScreen,
    SetupScreen,
    StartScreen,
    TrainingScreen,
)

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
    "gpu",
)
CHOICE_FIELDS = {
    "model_size": ["auto", "S", "M", "L"],
    "loss_domain": ["symlog", "linear"],
    "device": ["auto", "cpu", "mps", "cuda"],
}
BOOL_FIELDS = {"perceptual_loss", "ema", "resolution_stages", "cache", "augmentations"}
FLOAT_FIELDS = {"symlog_b"}
CROP_STEPS = (32, 64, 128, 256, 512, 1024)


class KeyActionsMixin:
    def refresh_all(self) -> None:
        for screen in self.screen_stack:
            if isinstance(screen, (CanvasScreen, HelpScreen)):
                screen.refresh_screen()

    def screen_changed(self, screen: CanvasScreen) -> None:
        self.state.input_text = ""
        self.state.edit_buffer = ""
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
        if self.running:
            self.stop_event.set()

    def request_quit(self) -> None:
        if self.running:
            return
        self.exit(0)

    def handle_key(self, screen: CanvasScreen, event: events.Key) -> bool:
        key = event.key
        char = getattr(event, "character", None)
        if key == "escape" and not isinstance(
            screen, (StartScreen, GpuSelectScreen, CommandPalette)
        ):
            return self._handle_escape(screen)
        if isinstance(screen, StartScreen):
            return self._handle_start_key(screen, key, char)
        if isinstance(screen, GpuSelectScreen):
            return self._handle_gpu_select_key(screen, key, char)
        if isinstance(screen, DatasetPickerScreen):
            return self._handle_dataset_picker_key(screen, key, char)
        if isinstance(screen, CommandPalette):
            return self._handle_command_palette_key(key, char)
        handlers = (
            (SetupScreen, self._handle_setup_key),
            (ResumeScreen, self._handle_resume_key),
            (TrainingScreen, self._handle_training_key),
            (DoneScreen, self._handle_done_key),
            (InspectScreen, self._handle_inspect_key),
            (PreviewsScreen, self._handle_previews_key),
        )
        for screen_type, handler in handlers:
            if isinstance(screen, screen_type):
                return handler(screen, key, char)
        return self._handle_generic_key(screen, key, char)

    def _command_palette_entries(self) -> tuple[list[w.CommandEntry], dict[str, Any]]:
        entries = [
            w.CommandEntry("Inspect datasets", "scan datasets in _work"),
            w.CommandEntry("Train datasets", "open SETUP and start training"),
            w.CommandEntry("Resume datasets", "select runs to continue"),
            w.CommandEntry("Run predict", "select datasets for prediction"),
            w.CommandEntry("Run verify", "select datasets for export checks"),
            w.CommandEntry("Select GPUs", "choose enabled CUDA GPUs"),
            w.CommandEntry("Show previews", "open previews for the last run"),
            w.CommandEntry("Help", "show keys and commands"),
            w.CommandEntry("Quit", "close ExoCat"),
        ]
        actions = {
            "Inspect datasets": lambda: self.execute_slash("/inspect"),
            "Train datasets": lambda: self.execute_slash("/train"),
            "Resume datasets": lambda: self.open_dataset_picker("resume"),
            "Run predict": lambda: self.open_dataset_picker("predict"),
            "Run verify": lambda: self.open_dataset_picker("verify"),
            "Select GPUs": lambda: self.execute_slash("/selectgpu"),
            "Show previews": lambda: self.execute_slash("/preview"),
            "Help": lambda: self.execute_slash("/help"),
            "Quit": lambda: self.execute_slash("/quit"),
        }
        return entries, actions

    def open_command_palette(self) -> None:
        entries, actions = self._command_palette_entries()
        self._command_actions: dict[str, Any] = actions
        self.state.command_palette = w.CommandPaletteState(
            entries=entries,
            selected=0,
            query="",
            ascii_mode=self.state.ascii_mode,
        )
        self.push_canvas(CommandPalette())

    def action_open_commands(self) -> None:
        if isinstance(self.screen, (CommandPalette, ModalScreen)):
            return
        self.open_command_palette()

    def _handle_command_palette_key(self, key: str, char: str | None) -> bool:
        state = self.state.command_palette
        if state is None:
            return False
        visible = w.visible_commands(state.entries, state.query)
        if key == "escape":
            self.pop_canvas()
            return True
        if key in {"up", "down"} and visible:
            delta = -1 if key == "up" else 1
            state.selected = max(0, min(state.selected + delta, len(visible) - 1))
            self.refresh_all()
            return True
        if key in {"enter", "return"}:
            if visible:
                selected = min(max(state.selected, 0), len(visible) - 1)
                name = visible[selected].name
                action = getattr(self, "_command_actions", {}).get(name)
                self.pop_canvas()
                if action is not None:
                    action()
            else:
                self.pop_canvas()
            return True
        if key == "backspace":
            state.query = state.query[:-1]
            state.selected = 0
            self.refresh_all()
            return True
        if char and len(char) == 1 and char.isprintable():
            state.query += char
            state.selected = 0
            self.refresh_all()
            return True
        return False

    def _handle_start_key(self, screen: StartScreen, key: str, char: str | None) -> bool:
        if self.state.input_text:
            if key == "escape":
                self.state.input_text = ""
                self.refresh_all()
                return True
            if key in {"enter", "return"} and self.state.input_text.strip().startswith("/"):
                command = self.state.input_text.strip()
                self.state.input_text = ""
                self.execute_slash(command)
                return True
            return self._handle_text_input(key, char, enter_callback=None)
        if key in {"up", "down"}:
            delta = -1 if key == "up" else 1
            count = len(START_MENU_ITEMS)
            if count:
                self.state.start_selected = (self.state.start_selected + delta) % count
                self.refresh_all()
            return True
        if key in {"enter", "return"}:
            self._run_start_menu_action()
            return True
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

    def _run_start_menu_action(self) -> None:
        if not START_MENU_ITEMS:
            return
        actions = {
            "inspect": self.command_inspect,
            "train": self.open_setup,
            "resume": lambda: self.open_dataset_picker("resume"),
            "predict": lambda: self.open_dataset_picker("predict"),
            "verify": lambda: self.open_dataset_picker("verify"),
            "selectgpu": self.command_selectgpu,
            "previews": lambda: self.command_preview(""),
            "help": self.open_help,
            "quit": self.request_quit,
        }
        index = max(0, min(self.state.start_selected, len(START_MENU_ITEMS) - 1))
        action = actions.get(START_MENU_ITEMS[index][0])
        if action is not None:
            action()

    def _toggle_picker_all(self, state: w.DatasetPickerState) -> None:
        available = [entry for entry in state.entries if entry.available]
        all_selected = bool(available) and all(entry.selected for entry in available)
        for entry in available:
            entry.selected = not all_selected
        self.refresh_all()

    def _launch_picker(self, state: w.DatasetPickerState) -> None:
        names = [entry.name for entry in state.entries if entry.available and entry.selected]
        if not names:
            return
        if state.mode == "resume":
            self.open_resume_for_datasets(names)
        elif state.mode == "predict":
            self.begin_dataset_operation("PREDICT", names)
        elif state.mode == "verify":
            self.begin_dataset_operation("VERIFY", names)

    def _handle_dataset_picker_key(
        self, screen: DatasetPickerScreen, key: str, char: str | None
    ) -> bool:
        state = self.state.dataset_picker
        if state is None:
            return False
        if key in {"up", "down"} and state.entries:
            delta = -1 if key == "up" else 1
            state.selected = max(0, min(state.selected + delta, len(state.entries) - 1))
            self.refresh_all()
            return True
        if key == "space" or char == " ":
            if state.entries:
                entry = state.entries[state.selected]
                if entry.available:
                    entry.selected = not entry.selected
                self.refresh_all()
            return True
        if key == "ctrl+a":
            self._toggle_picker_all(state)
            return True
        if key in {"enter", "return"}:
            self._launch_picker(state)
            return True
        return False

    def _handle_gpu_select_key(self, screen: GpuSelectScreen, key: str, char: str | None) -> bool:
        state = self.state.gpu_select
        if state is None:
            return False
        if key in {"up", "down"} and state.entries:
            delta = -1 if key == "up" else 1
            state.selected = max(0, min(state.selected + delta, len(state.entries) - 1))
            self.refresh_all()
            return True
        if key == "space" or char == " ":
            if state.entries:
                entry = state.entries[state.selected]
                enabled = [item.index for item in state.entries if item.enabled]
                updated = toggle_gpu_enabled(enabled, entry.index)
                if entry.index in updated:
                    entry.enabled = True
                elif entry.index in enabled and len(enabled) > 1:
                    entry.enabled = False
                self.refresh_all()
            return True
        if key in {"enter", "return", "escape"}:
            self._save_gpu_selection()
            return True
        return False

    def _handle_escape(self, screen: CanvasScreen) -> bool:
        if isinstance(
            screen,
            (
                SetupScreen,
                DatasetPickerScreen,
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
        if state is not None and key in {"up", "down"} and not self.state.input_text:
            state.scroll_offset = max(
                0,
                state.scroll_offset + (-1 if key == "up" else 1),
            )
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
        if key in {"ctrl+d", "ctrl+r"}:
            if not self.running and self.state.setup_rows:
                if key == "ctrl+d":
                    self._copy_settings_to_all()
                else:
                    self._reset_selected_settings()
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
        if rows:
            self.state.setup_selected = max(
                0, min(self.state.setup_selected + delta, len(rows) - 1)
            )
        self.state.edit_buffer = ""
        self.refresh_all()

    def _copy_settings_to_all(self) -> None:
        rows = self.state.setup_rows
        if not rows:
            return
        source = copy.deepcopy(rows[self.state.setup_selected].settings)
        defaults = Settings()
        for index, row in enumerate(rows):
            if index != self.state.setup_selected and row.settings != source:
                row.settings = copy.deepcopy(source)
                row.edited = source != defaults
                self._save_row_settings(row)
        self.refresh_all()

    def _reset_selected_settings(self) -> None:
        row = self.state.setup_rows[self.state.setup_selected]
        row.settings = Settings()
        row.edited = False
        self.state.edit_buffer = ""
        self._save_row_settings(row)
        self.refresh_all()

    def _save_row_settings(self, row: w.SetupRow) -> None:
        dataset_dir = self._dataset_dir(row.name)
        if dataset_dir is None:
            return
        with contextlib.suppress(OSError, ConfigError):
            save_dataset_settings(dataset_dir, row.settings)

    def _handle_setup_edit(self, key: str, char: str | None) -> bool:
        rows = self.state.setup_rows
        if not rows:
            return False
        row = rows[self.state.setup_selected]
        field_name = SETUP_FIELDS[self.state.setup_field]
        if key in {"left", "right"}:
            delta = -1 if key == "left" else 1
            self.state.setup_field = (self.state.setup_field + delta) % len(SETUP_FIELDS)
            self.state.edit_buffer = ""
            self.refresh_all()
            return True
        if key == "space" or char in {"+", "="}:
            self.state.edit_buffer = ""
            settings = self._adjust_choice_or_number(row.settings, field_name, 1)
            self._apply_setup_change(row, settings)
            return True
        if char in {"-", "_"}:
            self.state.edit_buffer = ""
            settings = self._adjust_choice_or_number(row.settings, field_name, -1)
            self._apply_setup_change(row, settings)
            return True
        if key in {"enter", "return"} and self.state.edit_buffer:
            self.state.edit_buffer = ""
            return False
        if key == "backspace" and self.state.edit_buffer:
            self.state.edit_buffer = self.state.edit_buffer[:-1]
            self._apply_edit_buffer(row, field_name)
            return True
        if char and self._is_numeric_char(field_name, char):
            self.state.edit_buffer += char
            self._apply_edit_buffer(row, field_name)
            return True
        return False

    def _is_numeric_char(self, field_name: str, char: str) -> bool:
        if (
            field_name in BOOL_FIELDS
            or field_name in CHOICE_FIELDS
            or field_name in {"crop_size", "gpu"}
        ):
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

    def _gpu_choices(self) -> list[str]:
        return ["auto"] + [str(info.index) for info in getattr(self.state, "gpu_infos", [])]

    def _cycle_gpu_value(self, current: int | str, direction: int) -> int | str:
        choices = self._gpu_choices()
        current_text = str(current)
        if current_text not in choices:
            choices.append(current_text)
        index = choices.index(current_text)
        return parse_gpu(choices[(index + direction) % len(choices)])

    def _adjust_choice_or_number(
        self, settings: Settings, field_name: str, direction: int
    ) -> Settings:
        if field_name in BOOL_FIELDS:
            return replace(settings, **{field_name: not getattr(settings, field_name)})
        if field_name == "gpu":
            return replace(settings, gpu=self._cycle_gpu_value(settings.gpu, direction))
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
        if field_name == "crop_size":
            current = int(settings.crop_size)
            if direction > 0:
                step = next((item for item in CROP_STEPS if item > current), CROP_STEPS[-1])
            else:
                step = next(
                    (item for item in reversed(CROP_STEPS) if item < current),
                    CROP_STEPS[0],
                )
            return replace(settings, crop_size=step)
        minimums = {"epochs": 1, "checkpoint_interval": 1, "seed": 0}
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
            row.edited = settings != Settings()
            self._save_row_settings(row)
        self.refresh_all()

    def _adjust_resume_field(self, state: w.ResumeState, delta: int) -> None:
        batch = len(state.targets) > 1
        if state.field_index == 0:
            if batch:
                base = (
                    state.epochs_override
                    if state.epochs_override is not None
                    else max(target.default_epochs for target in state.targets)
                )
                state.epochs_override = max(1, base + delta)
            else:
                state.new_epochs = max(1, state.new_epochs + delta)
        elif state.field_index == 1:
            if batch:
                base = (
                    state.interval_override
                    if state.interval_override is not None
                    else max(target.old_settings.checkpoint_interval for target in state.targets)
                )
                state.interval_override = max(1, base + delta)
            else:
                state.new_interval = max(1, state.new_interval + delta)
        else:
            if batch:
                if state.gpu_override is not None:
                    base_gpu = state.gpu_override
                else:
                    values = [target.old_settings.gpu for target in state.targets]
                    base_gpu = values[0] if all(value == values[0] for value in values) else "auto"
                state.gpu_override = self._cycle_gpu_value(base_gpu, delta)
            else:
                state.new_gpu = self._cycle_gpu_value(state.new_gpu, delta)

    def _handle_resume_key(self, screen: ResumeScreen, key: str, char: str | None) -> bool:
        state = self.state.resume
        if state is None:
            return False
        if key in {"up", "down"}:
            state.field_index = (state.field_index + (-1 if key == "up" else 1)) % 3
            self.state.edit_buffer = ""
            self.refresh_all()
            return True
        gpu_key = state.field_index == 2 and (key == "space" or char in {"+", "=", "-", "_"})
        if key in {"left", "right"} or gpu_key:
            delta = -1 if key in {"left", "-", "_"} else 1
            self._adjust_resume_field(state, delta)
            self.refresh_all()
            return True
        if char and char.isdigit() and state.field_index in {0, 1}:
            self.state.edit_buffer += char
            self._apply_resume_number(state, int(self.state.edit_buffer))
            self.refresh_all()
            return True
        if key == "backspace":
            self._resume_backspace(state)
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

    def _resume_backspace(self, state: w.ResumeState) -> None:
        self.state.edit_buffer = self.state.edit_buffer[:-1]
        if self.state.edit_buffer:
            self._apply_resume_number(state, int(self.state.edit_buffer))
        elif len(state.targets) > 1:
            if state.field_index == 0:
                state.epochs_override = None
            elif state.field_index == 1:
                state.interval_override = None
        self.refresh_all()

    def _apply_resume_number(self, state: w.ResumeState, value: int) -> None:
        batch = len(state.targets) > 1
        if state.field_index == 0:
            if batch:
                state.epochs_override = max(1, value)
            else:
                state.new_epochs = max(1, value)
        else:
            if batch:
                state.interval_override = max(1, value)
            else:
                state.new_interval = max(1, value)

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
            "/selectgpu": lambda: self.command_selectgpu(),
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
