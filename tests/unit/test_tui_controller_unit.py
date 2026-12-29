"""Unit tests for KeyActionsMixin key handling and setup/resume editing."""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from exocat import vgg
from exocat.config import Settings
from exocat.training import auto as auto_module
from exocat.ui.tui import app as app_module
from exocat.ui.tui import controller
from exocat.ui.tui import widgets as w
from exocat.ui.tui.controller import KeyActionsMixin
from exocat.ui.tui.screens import (
    DatasetPickerScreen,
    DoneScreen,
    GpuSelectScreen,
    InspectScreen,
    LogScreen,
    PreviewsScreen,
    ResumeScreen,
    SetupScreen,
    StartScreen,
    TrainingScreen,
)

pytestmark = pytest.mark.unit


def screen(cls):
    return object.__new__(cls)


class FakeApp(KeyActionsMixin):
    def __init__(self, tmp_path):
        self.state = app_module.AppState(
            work_dir=tmp_path / "_work", ascii_mode=False, no_color=True
        )
        self.running = False
        self.stop_event = threading.Event()
        self.screen_stack = []
        self.screen = screen(StartScreen)
        self.refreshed = 0
        self.pushed = []
        self.popped = 0
        self.exited = []
        self.refresh_callbacks = []
        self.recorded = []
        self.saved_rows = []

    def refresh_all(self):
        self.refreshed += 1

    def call_after_refresh(self, callback):
        self.refresh_callbacks.append(callback)

    def push_canvas(self, target):
        self.pushed.append(target)
        self.screen_stack.append(target)

    def pop_canvas(self):
        self.popped += 1
        if len(self.screen_stack) > 1:
            self.screen_stack.pop()

    def pop_screen(self):
        if self.screen_stack:
            self.screen_stack.pop()
        self.popped += 1

    def exit(self, code):
        self.exited.append(code)

    def push_screen(self, target, callback=None):
        self.screen_stack.append(target)

    def command_inspect(self):
        self.recorded.append("inspect")

    def open_setup(self):
        self.recorded.append("setup")

    def open_dataset_picker(self, mode, **kwargs):
        self.recorded.append(("picker", mode, kwargs))

    def command_selectgpu(self):
        self.recorded.append("selectgpu")

    def open_resume_for_datasets(self, names):
        self.recorded.append(("resume", names))

    def begin_dataset_operation(self, mode, names):
        self.recorded.append(("operation", mode, names))

    def command_preview(self, name):
        self.recorded.append(("preview", name))

    def _save_gpu_selection(self):
        self.recorded.append("save_gpu")
        return True

    def open_resume(self, name):
        self.recorded.append(("open_resume", name))

    def start_training_from_setup(self):
        self.recorded.append("start_training")

    def submit_resume(self):
        self.recorded.append("submit_resume")

    def _dataset_dir(self, name):
        candidate = self.state.work_dir / name
        return candidate if candidate.is_dir() else None

    def _save_row_settings(self, row):
        self.saved_rows.append(row.name)

    def _reset_selected_settings(self):
        self.recorded.append("reset")


def setup_row(name="shot01", **overrides):
    values = {
        "name": name,
        "status": "ready",
        "pairs": 1,
        "tests": 0,
        "width": 16,
        "height": 16,
        "settings": Settings(),
        "device": "cpu",
        "edited": False,
        "perceptual_available": True,
        "gpu_selectable": True,
    }
    values.update(overrides)
    return w.SetupRow(**values)


def key(name, character=None):
    return SimpleNamespace(key=name, character=character)


def test_handle_key_dispatch_quit_escape_and_unknown(tmp_path):
    app = FakeApp(tmp_path)
    assert app.handle_key(screen(StartScreen), key("q")) is True
    assert app.exited == [0]
    app.running = True
    app.handle_key(screen(StartScreen), key("q", "q"))
    assert app.exited == [0]
    app.running = False

    assert app.handle_key(screen(StartScreen), key("escape")) is False
    assert app.handle_key(screen(LogScreen), key("escape")) is True
    assert app.popped == 1
    assert app.handle_key(screen(LogScreen), key("z")) is False
    assert app.handle_key(object(), key("z")) is False
    assert app.handle_key(screen(StartScreen), key("down")) is True
    assert app.state.start_selected == 1


def test_start_menu_actions_and_controls(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    monkeypatch.setattr(controller, "START_MENU_ITEMS", [])
    app._run_start_menu_action()
    assert app.recorded == []
    assert app._handle_start_key(screen(StartScreen), "down", None) is True
    assert app.recorded == []
    assert app._handle_start_key(screen(StartScreen), "enter", None) is True
    assert app._handle_start_key(screen(StartScreen), "z", None) is False

    monkeypatch.setattr(
        controller,
        "START_MENU_ITEMS",
        [
            ("inspect", "Inspect", "d"),
            ("train", "Train", "d"),
            ("resume", "Resume", "d"),
            ("predict", "Predict", "d"),
            ("verify", "Verify", "d"),
            ("selectgpu", "Select GPU", "d"),
            ("previews", "Previews", "d"),
            ("quit", "Quit", "d"),
            ("unknown", "Other", "d"),
        ],
    )
    for index in range(len(controller.START_MENU_ITEMS)):
        app.state.start_selected = index
        app._run_start_menu_action()
    assert app.recorded == [
        "inspect",
        "setup",
        ("picker", "resume", {}),
        ("picker", "predict", {}),
        ("picker", "verify", {}),
        "selectgpu",
        ("picker", "previews", {}),
    ]
    assert app.exited == [0]
    app.state.start_selected = -5
    app._run_start_menu_action()
    assert app.recorded[-1] == "inspect"


def test_picker_toggle_and_launch_modes(tmp_path):
    app = FakeApp(tmp_path)
    state = w.DatasetPickerState(
        mode="predict",
        entries=[
            w.DatasetChoice("a", available=True, selected=True),
            w.DatasetChoice("b", available=False, selected=False),
        ],
    )
    app._toggle_picker_all(state)
    assert state.entries[0].selected is False
    app._toggle_picker_all(state)
    assert state.entries[0].selected is True
    none_state = w.DatasetPickerState(
        mode="predict", entries=[w.DatasetChoice("b", available=False)]
    )
    app._toggle_picker_all(none_state)

    preview_state = w.DatasetPickerState(
        mode="previews",
        entries=[w.DatasetChoice("a", available=True, selected=False)],
    )
    app._launch_picker(preview_state)
    assert app.recorded[-1] == ("preview", "a")
    app._launch_picker(w.DatasetPickerState(mode="previews", entries=[]))
    app._launch_picker(
        w.DatasetPickerState(mode="previews", entries=[w.DatasetChoice("a", available=False)])
    )

    empty_resume = w.DatasetPickerState(
        mode="resume", entries=[w.DatasetChoice("a", available=False)]
    )
    app._launch_picker(empty_resume)
    app._launch_picker(
        w.DatasetPickerState(
            mode="resume", entries=[w.DatasetChoice("a", available=True, selected=True)]
        )
    )
    app._launch_picker(
        w.DatasetPickerState(
            mode="predict", entries=[w.DatasetChoice("a", available=True, selected=True)]
        )
    )
    app._launch_picker(
        w.DatasetPickerState(
            mode="verify", entries=[w.DatasetChoice("a", available=True, selected=True)]
        )
    )
    assert app.recorded[-3:] == [
        ("resume", ["a"]),
        ("operation", "PREDICT", ["a"]),
        ("operation", "VERIFY", ["a"]),
    ]


def test_dataset_picker_keys(tmp_path):
    app = FakeApp(tmp_path)
    picker = screen(DatasetPickerScreen)
    assert app._handle_dataset_picker_key(picker, "up", None) is False

    state = w.DatasetPickerState(
        mode="predict",
        entries=[
            w.DatasetChoice("a", available=True, selected=False),
            w.DatasetChoice("b", available=True, selected=False),
        ],
        multi=True,
    )
    app.state.dataset_picker = state
    assert app._handle_dataset_picker_key(picker, "down", None) is True
    assert state.selected == 1
    assert app._handle_dataset_picker_key(picker, "up", None) is True
    assert state.selected == 0

    assert app._handle_dataset_picker_key(picker, "space", " ") is True
    assert state.entries[0].selected is True
    assert app._handle_dataset_picker_key(picker, "ctrl+a", None) is True
    assert all(entry.selected for entry in state.entries)
    assert app._handle_dataset_picker_key(picker, "z", None) is False
    assert app._handle_dataset_picker_key(picker, "enter", None) is True
    assert app.recorded[-1][0] == "operation"

    empty = w.DatasetPickerState(mode="predict", entries=[], multi=True)
    app.state.dataset_picker = empty
    assert app._handle_dataset_picker_key(picker, "up", None) is False
    assert app._handle_dataset_picker_key(picker, "space", " ") is True

    state.multi = False
    app.state.dataset_picker = state
    assert app._handle_dataset_picker_key(picker, "space", " ") is False


def test_gpu_select_keys_and_escape_handling(tmp_path):
    app = FakeApp(tmp_path)
    gpu_screen = screen(GpuSelectScreen)
    assert app._handle_gpu_select_key(gpu_screen, "up", None) is False
    state = w.GpuSelectState(
        entries=[
            w.GpuEntry(0, "a", 8.0, True),
            w.GpuEntry(1, "b", 8.0, False),
        ]
    )
    app.state.gpu_select = state
    assert app._handle_gpu_select_key(gpu_screen, "down", None) is True
    assert state.selected == 1
    assert app._handle_gpu_select_key(gpu_screen, "up", None) is True
    assert state.selected == 0
    assert app._handle_gpu_select_key(gpu_screen, "space", " ") is True
    assert state.entries[1].enabled is False
    state.selected = 1
    assert app._handle_gpu_select_key(gpu_screen, "space", " ") is True
    assert state.entries[1].enabled is True
    assert app._handle_gpu_select_key(gpu_screen, "space", " ") is True
    assert state.entries[1].enabled is False
    assert app._handle_gpu_select_key(gpu_screen, "enter", None) is True
    assert app.recorded[-1] == "save_gpu"
    empty = w.GpuSelectState(entries=[])
    app.state.gpu_select = empty
    app.popped = 0
    assert app._handle_gpu_select_key(gpu_screen, "escape", None) is True
    assert app.popped == 1
    assert app._handle_gpu_select_key(gpu_screen, "z", None) is False

    start = screen(StartScreen)
    app.screen = start
    app.screen_stack = [start]
    assert app._handle_escape(start) is False
    assert app._handle_escape(screen(LogScreen)) is True
    assert app._handle_escape(screen(TrainingScreen)) is True
    app.running = True
    assert app._handle_escape(screen(TrainingScreen)) is False
    app.running = False
    app.popped = 0
    app.screen_stack = [start, screen(LogScreen), screen(DoneScreen)]
    app.screen = screen(DoneScreen)
    assert app._handle_escape(app.screen) is True
    assert app.popped >= 1


def test_other_screen_keys_and_path_opening(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    inspect = screen(InspectScreen)
    app.state.inspect = w.InspectState(
        entries=[SimpleNamespace(name=f"d{index}") for index in range(10)]
    )
    assert app._handle_inspect_key(inspect, "down", None) is True
    assert app.state.inspect.scroll == 1
    assert app._handle_inspect_key(inspect, "up", None) is True
    assert app.state.inspect.scroll == 0
    app.state.inspect = None
    assert app._handle_inspect_key(inspect, "down", None) is True
    assert app._handle_inspect_key(inspect, "z", None) is False

    previews = screen(PreviewsScreen)
    state = w.PreviewsState(
        dataset="shot01",
        preview_folder="out/previews/",
        previews=[w.PreviewFile("a.png")],
        sheets_folder="out/sheets/",
        sheets=[w.PreviewFile("b.png")],
    )
    app.state.previews = state
    assert app._handle_previews_key(previews, "down", None) is True
    assert state.selected == 1
    opened = []
    monkeypatch.setattr(app, "_open_path", lambda path: opened.append(path))
    assert app._handle_previews_key(previews, "enter", None) is True
    assert opened[-1] == Path("out/sheets/b.png")
    state.selected = 0
    app._handle_previews_key(previews, "enter", None)
    assert opened[-1] == Path("out/previews/a.png")
    assert app._handle_previews_key(previews, "up", None) is True
    empty = w.PreviewsState(dataset="shot01", preview_folder="p/")
    app.state.previews = empty
    assert app._handle_previews_key(previews, "down", None) is True
    assert app._handle_previews_key(previews, "enter", None) is True
    app.state.previews = None
    assert app._handle_previews_key(previews, "down", None) is False
    assert app._handle_previews_key(previews, "enter", None) is False
    assert app._handle_previews_key(previews, "z", None) is False

    log = screen(LogScreen)
    assert app._handle_log_key(log, "up", None) is True
    assert app.state.log_scroll == 1
    assert app._handle_log_key(log, "down", None) is True
    assert app.state.log_scroll == 0
    assert app._handle_log_key(log, "z", None) is False

    opener_app = FakeApp(tmp_path)
    calls = []
    monkeypatch.setattr(controller.sys, "platform", "darwin")
    monkeypatch.setattr(controller.subprocess, "Popen", lambda command: calls.append(command))
    opener_app._open_path(Path("x"))
    monkeypatch.setattr(controller.sys, "platform", "linux")
    opener_app._open_path(Path("x"))
    assert calls == [["open", "x"], ["xdg-open", "x"]]
    monkeypatch.setattr(controller.sys, "platform", "win32")
    monkeypatch.setattr(controller.os, "startfile", lambda path: calls.append(path), raising=False)
    opener_app._open_path(Path("x"))
    assert calls[-1] == "x"

    def failing_popen(command):
        raise OSError("no opener")

    monkeypatch.setattr(controller.sys, "platform", "darwin")
    monkeypatch.setattr(controller.subprocess, "Popen", failing_popen)
    opener_app._open_path(Path("x"))

    done = screen(DoneScreen)
    app.state.done = w.DoneState(rows=[w.DoneRow("a", "done"), w.DoneRow("b", "done")])
    assert app._handle_done_key(done, "down", None) is True
    assert app.state.done.selected == 1
    assert app._handle_done_key(done, "ctrl+r", None) is True
    assert app.recorded[-1] == ("open_resume", "b")
    empty_done = w.DoneState(rows=[])
    app.state.done = empty_done
    assert app._handle_done_key(done, "up", None) is True
    assert app._handle_done_key(done, "ctrl+r", None) is True
    app.state.done = None
    assert app._handle_done_key(done, "down", None) is False

    training = screen(TrainingScreen)
    app.state.training = w.TrainingState(device="cpu")
    assert app._handle_training_key(training, "down", None) is True
    assert app.state.training.scroll_offset == 1
    assert app._handle_training_key(training, "up", None) is True
    assert app.state.training.scroll_offset == 0
    assert app._handle_training_key(training, "z", None) is False
    app.state.training = None
    assert app._handle_training_key(training, "down", None) is False


def test_setup_field_enabled_ensure_and_sync(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    app._ensure_setup_field()
    row = setup_row(perceptual_available=False, gpu_selectable=False)
    app.state.setup_rows = [row]
    app.state.setup_field = controller.SETUP_FIELDS.index("perceptual_loss")
    app._ensure_setup_field()
    assert app.state.setup_field == controller.SETUP_FIELDS.index("checkpoint_interval")

    monkeypatch.setattr(controller, "SETUP_FIELDS", ("perceptual_loss",))
    app._ensure_setup_field()
    assert app.state.setup_field == 0

    app.sync_setup_rows()
    assert app.saved_rows == []

    (tmp_path / "_work").mkdir()
    (tmp_path / "_work" / "shot01").mkdir()
    row = setup_row(
        "shot01",
        settings=Settings(perceptual_loss=True, gpu=1, device="cuda"),
        perceptual_available=True,
        gpu_selectable=True,
    )
    app.state.setup_rows = [row]
    app.state.gpu_infos = []
    monkeypatch.setattr(vgg, "weights_available", lambda settings, root: False)
    monkeypatch.setattr(auto_module, "available_devices", lambda: ["auto", "cpu"])
    app.sync_setup_rows()
    assert row.settings.perceptual_loss is False
    assert row.settings.gpu == "auto"
    assert row.settings.device == "auto"
    assert row.perceptual_available is False
    assert row.gpu_selectable is False
    assert app.saved_rows == ["shot01"]


def test_setup_key_navigation_copy_reset_and_enter(tmp_path):
    app = FakeApp(tmp_path)
    setup = screen(SetupScreen)
    assert app._handle_setup_key(setup, "tab", None) is True
    assert app.state.setup_form_focus is True
    app.running = True
    assert app._handle_setup_key(setup, "tab", None) is True
    assert app.state.setup_form_focus is True
    app.running = False
    assert app._handle_setup_key(setup, "tab", None) is True
    assert app.state.setup_form_focus is False

    app.state.setup_rows = [
        setup_row("a", settings=Settings(epochs=10)),
        setup_row("b", settings=Settings()),
    ]
    assert app._handle_setup_key(setup, "down", None) is True
    assert app.state.setup_selected == 1
    assert app._handle_setup_key(setup, "up", None) is True
    assert app.state.setup_selected == 0
    app.state.setup_rows[0].settings = Settings(epochs=10)
    app._handle_setup_key(setup, "ctrl+d", None)
    assert app.state.setup_rows[1].settings == Settings(epochs=10)
    assert app.state.setup_rows[1].edited is True
    app._handle_setup_key(setup, "ctrl+d", None)
    app._handle_setup_key(setup, "enter", None)
    assert app.recorded[-1] == "start_training"
    assert app._handle_setup_key(setup, "z", None) is False
    app.state.setup_rows = []
    assert app._handle_setup_key(setup, "ctrl+d", None) is True

    app2 = FakeApp(tmp_path)
    row = setup_row("a")
    app2.state.setup_rows = [row]
    app2.state.setup_selected = 0
    app2.state.edit_buffer = "x"
    app2._reset_selected_settings()
    assert app2.recorded[-1] == "reset"


def test_save_row_settings_and_copy_skip_equal_rows(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    row = setup_row("missing", settings=Settings(epochs=10))
    app._save_row_settings(row)
    assert app.saved_rows == ["missing"]
    (tmp_path / "_work").mkdir()
    (tmp_path / "_work" / "shot01").mkdir()
    app._save_row_settings(setup_row("shot01"))
    assert app.saved_rows[-1] == "shot01"

    app.state.setup_rows = [
        setup_row("a", settings=Settings(epochs=10)),
        setup_row("b", settings=Settings(epochs=10)),
        setup_row("c", settings=Settings()),
    ]
    app.state.setup_selected = 0
    app._copy_settings_to_all()
    assert app.state.setup_rows[2].settings.epochs == 10
    app._copy_settings_to_all()


def test_setup_edit_navigation_adjustments_and_text_buffer(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    assert app._handle_setup_edit("left", None) is False
    row = setup_row("shot01", perceptual_available=False, gpu_selectable=False)
    app.state.setup_rows = [row]
    app.state.setup_field = controller.SETUP_FIELDS.index("perceptual_loss")
    assert app._handle_setup_edit("left", None) is True
    assert app.state.setup_field == controller.SETUP_FIELDS.index("model_size")
    assert app._handle_setup_edit("right", None) is True
    assert app.state.setup_field == controller.SETUP_FIELDS.index("checkpoint_interval")
    with monkeypatch.context() as patch:
        patch.setattr(app, "_setup_enabled_fields", lambda row: [])
        assert app._handle_setup_edit("left", None) is True
    with monkeypatch.context() as patch:
        patch.setattr(controller, "SETUP_FIELDS", ("perceptual_loss",))
        row.perceptual_available = False
        app.state.setup_field = 0
        assert app._handle_setup_edit("space", " ") is True
        assert app._handle_setup_edit("z", "z") is True

    app2 = FakeApp(tmp_path)
    row = setup_row("shot01")
    app2.state.setup_rows = [row]
    app2.state.setup_field = controller.SETUP_FIELDS.index("epochs")
    changes = []
    app2._apply_setup_change = lambda r, s: changes.append(s)
    assert app2._handle_setup_edit("space", " ") is True
    assert changes[-1].epochs == Settings().epochs + 1
    assert app2._handle_setup_edit("minus", "-") is True
    assert changes[-1].epochs == Settings().epochs - 1
    app2.state.edit_buffer = "12"
    app2.state.setup_field = controller.SETUP_FIELDS.index("epochs")
    assert app2._handle_setup_edit("backspace", None) is True
    assert app2.state.edit_buffer == "1"
    assert changes[-1].epochs == 1
    app2.state.edit_buffer = ""
    assert app2._handle_setup_edit("enter", None) is False
    app2.state.edit_buffer = "5"
    assert app2._handle_setup_edit("enter", None) is False
    assert app2.state.edit_buffer == ""
    app2.state.setup_field = controller.SETUP_FIELDS.index("epochs")
    changes.clear()
    assert app2._handle_setup_edit("z", "7") is True
    assert app2.state.edit_buffer == "7"
    assert changes[-1].epochs == 7
    app2.state.setup_field = controller.SETUP_FIELDS.index("model_size")
    app2.state.edit_buffer = ""
    assert app2._handle_setup_edit("q", "1") is False


def test_numeric_char_rules_and_edit_buffer_parsing(tmp_path):
    app = FakeApp(tmp_path)
    assert app._is_numeric_char("ema", "1") is False
    assert app._is_numeric_char("model_size", "1") is False
    assert app._is_numeric_char("crop_size", "1") is False
    assert app._is_numeric_char("gpu", "1") is False
    assert app._is_numeric_char("device", "1") is False
    assert app._is_numeric_char("symlog_b", ".") is True
    assert app._is_numeric_char("symlog_b", "a") is False
    assert app._is_numeric_char("epochs", "1") is True
    assert app._is_numeric_char("epochs", "a") is False

    row = setup_row("shot01")
    changes = []
    app._apply_setup_change = lambda r, s: changes.append(s)
    app.state.edit_buffer = ""
    app._apply_edit_buffer(row, "epochs")
    app.state.edit_buffer = "abc"
    app._apply_edit_buffer(row, "epochs")
    app.state.edit_buffer = "12"
    app._apply_edit_buffer(row, "epochs")
    assert changes[-1].epochs == 12
    app.state.edit_buffer = "0"
    before = len(changes)
    app._apply_edit_buffer(row, "epochs")
    assert len(changes) == before
    app.state.edit_buffer = "0.25"
    app._apply_edit_buffer(row, "symlog_b")
    assert changes[-1].symlog_b == 0.25


def test_gpu_cycle_bool_toggle_and_choice_number_adjustments(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    app.state.gpu_infos = [SimpleNamespace(index=0), SimpleNamespace(index=1)]
    assert app._gpu_choices() == ["auto", "0", "1"]
    assert app._cycle_gpu_value("auto", 1) == 0
    assert app._cycle_gpu_value(1, 1) == "auto"
    assert app._cycle_gpu_value("7", 1) == "auto"
    assert app._cycle_gpu_value("7", -1) == 1

    monkeypatch.setattr(vgg, "weights_available", lambda settings, root: False)
    settings = Settings(perceptual_loss=False)
    assert app._toggle_bool_setting(settings, "perceptual_loss") == settings
    monkeypatch.setattr(vgg, "weights_available", lambda settings, root: True)
    assert app._toggle_bool_setting(settings, "perceptual_loss").perceptual_loss is True
    assert app._toggle_bool_setting(Settings(), "ema").ema is True

    assert app._adjust_choice_or_number(Settings(), "epochs", 1).epochs == Settings().epochs + 1
    assert app._adjust_choice_or_number(Settings(seed=0), "seed", -1).seed == 0
    assert (
        app._adjust_choice_or_number(Settings(model_size="auto"), "model_size", 1).model_size == "S"
    )
    assert (
        app._adjust_choice_or_number(Settings(model_size="L"), "model_size", 1).model_size == "auto"
    )
    assert (
        app._adjust_choice_or_number(Settings(loss_domain="symlog"), "loss_domain", 1).loss_domain
        == "linear"
    )
    monkeypatch.setattr(auto_module, "available_devices", lambda: ["auto", "cpu"])
    assert app._adjust_choice_or_number(Settings(device="auto"), "device", 1).device == "cpu"
    assert app._adjust_choice_or_number(Settings(device="auto"), "device", -1).device == "cpu"
    assert app._adjust_choice_or_number(Settings(gpu=1), "gpu", 1).gpu == "auto"

    assert (
        app._adjust_choice_or_number(Settings(batch_size="auto"), "batch_size", 1).batch_size == 1
    )
    assert (
        app._adjust_choice_or_number(Settings(batch_size="auto"), "batch_size", -1).batch_size == 32
    )
    assert app._adjust_choice_or_number(Settings(batch_size=5), "batch_size", 1).batch_size == 6
    assert (
        app._adjust_choice_or_number(Settings(batch_size=1), "batch_size", -1).batch_size == "auto"
    )
    assert app._adjust_choice_or_number(Settings(batch_size=32), "batch_size", 1).batch_size == 32
    assert app._adjust_choice_or_number(Settings(symlog_b=0.18), "symlog_b", 1).symlog_b == 0.19
    assert app._adjust_choice_or_number(Settings(symlog_b=0.01), "symlog_b", -1).symlog_b == 0.001
    assert app._adjust_choice_or_number(Settings(crop_size=256), "crop_size", 1).crop_size == 512
    assert app._adjust_choice_or_number(Settings(crop_size=1024), "crop_size", 1).crop_size == 1024
    assert app._adjust_choice_or_number(Settings(crop_size=256), "crop_size", -1).crop_size == 128
    assert app._adjust_choice_or_number(Settings(crop_size=32), "crop_size", -1).crop_size == 32
    assert app._adjust_choice_or_number(Settings(crop_size=100), "crop_size", 1).crop_size == 128
    assert app._adjust_choice_or_number(Settings(crop_size=100), "crop_size", -1).crop_size == 64
    assert app._adjust_choice_or_number(Settings(epochs=1), "epochs", -1).epochs == 1


def test_apply_setup_change_validates_and_saves(tmp_path):
    app = FakeApp(tmp_path)
    row = setup_row("shot01", settings=Settings())
    app._apply_setup_change(row, Settings(epochs=0))
    assert row.settings.epochs == Settings().epochs
    changed = Settings(epochs=15)
    app._apply_setup_change(row, changed)
    assert row.settings == changed
    assert row.edited is True
    assert app.saved_rows == ["shot01"]
    app._apply_setup_change(row, changed)
    assert app.saved_rows == ["shot01"]
    app._apply_setup_change(row, Settings())
    assert row.edited is False


def make_resume_target(name="shot01", epochs=5, interval=2, gpu="auto"):
    return w.ResumeTarget(
        dataset=name,
        suffix="s1",
        old_settings=Settings(epochs=epochs, checkpoint_interval=interval, gpu=gpu),
        current_epoch=1,
        default_epochs=epochs,
        device="cpu",
    )


def test_adjust_resume_fields_and_number_application(tmp_path):
    app = FakeApp(tmp_path)
    app.state.gpu_infos = []
    target = make_resume_target()
    single = w.ResumeState(
        dataset="shot01",
        suffix="s1",
        old_settings=target.old_settings,
        new_epochs=5,
        new_interval=2,
        new_gpu="auto",
        targets=[target],
    )
    app._adjust_resume_field(single, 1)
    assert single.new_epochs == 6
    single.field_index = 1
    app._adjust_resume_field(single, -5)
    assert single.new_interval == 1
    single.field_index = 2
    app._adjust_resume_field(single, 1)
    assert single.new_gpu == "auto"
    app._adjust_resume_field(single, -1)
    assert single.new_gpu == "auto"

    batch = w.ResumeState(
        dataset="2 datasets",
        suffix="",
        old_settings=target.old_settings,
        new_epochs=5,
        new_interval=2,
        targets=[target, make_resume_target("shot02", epochs=7, interval=3, gpu=1)],
    )
    batch.field_index = 0
    app._adjust_resume_field(batch, 1)
    assert batch.epochs_override == 8
    batch.epochs_override = 1
    app._adjust_resume_field(batch, -1)
    assert batch.epochs_override == 1
    batch.field_index = 1
    app._adjust_resume_field(batch, 1)
    assert batch.interval_override == 4
    batch.interval_override = 1
    app._adjust_resume_field(batch, -1)
    assert batch.interval_override == 1
    batch.field_index = 2
    app._adjust_resume_field(batch, 1)
    assert batch.gpu_override == "auto"
    batch.gpu_override = "0"
    app._adjust_resume_field(batch, 1)
    assert batch.gpu_override == "auto"
    same_gpu = w.ResumeState(
        dataset="2 datasets",
        suffix="",
        old_settings=target.old_settings,
        new_epochs=5,
        new_interval=2,
        targets=[make_resume_target(gpu=1), make_resume_target("shot02", gpu=1)],
    )
    same_gpu.field_index = 2
    app._adjust_resume_field(same_gpu, 1)
    assert same_gpu.gpu_override == "auto"

    single.field_index = 0
    app._apply_resume_number(single, 0)
    assert single.new_epochs == 1
    single.field_index = 1
    app._apply_resume_number(single, 4)
    assert single.new_interval == 4
    batch.field_index = 0
    app._apply_resume_number(batch, 9)
    assert batch.epochs_override == 9
    batch.field_index = 1
    app._apply_resume_number(batch, 6)
    assert batch.interval_override == 6


def test_handle_resume_key_navigation_edit_and_backspace(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    resume_screen = screen(ResumeScreen)
    assert app._handle_resume_key(resume_screen, "up", None) is False

    target = make_resume_target()
    state = w.ResumeState(
        dataset="shot01",
        suffix="s1",
        old_settings=target.old_settings,
        new_epochs=5,
        new_interval=2,
        new_gpu="auto",
        targets=[target],
    )
    app.state.resume = state
    assert app._handle_resume_key(resume_screen, "down", None) is True
    assert state.field_index == 1
    assert app._handle_resume_key(resume_screen, "up", None) is True
    assert state.field_index == 0
    assert app._handle_resume_key(resume_screen, "right", None) is True
    assert state.new_epochs == 6
    assert app._handle_resume_key(resume_screen, "left", None) is True
    assert state.new_epochs == 5
    assert app._handle_resume_key(resume_screen, "2", "2") is True
    assert app.state.edit_buffer == "2"
    assert state.new_epochs == 2
    assert app._handle_resume_key(resume_screen, "backspace", None) is True
    assert app.state.edit_buffer == ""
    assert state.new_epochs == 2
    assert app._handle_resume_key(resume_screen, "enter", None) is True
    assert app.recorded[-1] == "submit_resume"
    assert app._handle_resume_key(resume_screen, "z", None) is False
    state.field_index = 2
    assert app._handle_resume_key(resume_screen, "space", " ") is True
    assert app._handle_resume_key(resume_screen, "-", "-") is True
    monkeypatch.setattr(app, "_cycle_gpu_value", lambda current, delta: "next")

    batch_state = w.ResumeState(
        dataset="2 datasets",
        suffix="",
        old_settings=target.old_settings,
        new_epochs=5,
        new_interval=2,
        targets=[target, target],
        epochs_override=7,
        interval_override=3,
    )
    app.state.resume = batch_state
    app.state.edit_buffer = "5"
    app._handle_resume_key(resume_screen, "backspace", None)
    assert app.state.edit_buffer == ""
    assert batch_state.epochs_override is None
    batch_state.field_index = 1
    app.state.edit_buffer = "5"
    app._handle_resume_key(resume_screen, "backspace", None)
    assert batch_state.interval_override is None


def test_push_error_uses_error_screen(tmp_path, monkeypatch):
    app = FakeApp(tmp_path)
    monkeypatch.setattr(controller, "ErrorScreen", lambda state: ("error", state))
    app.push_error("shot01", "boom", "fix")
    kind, payload = app.pushed[-1]
    assert kind == "error"
    assert payload.dataset == "shot01"
    assert payload.message == "boom"
    assert payload.hint == "fix"


def test_fake_screen_class_helper_is_usable():
    assert isinstance(screen(SetupScreen), SetupScreen)
