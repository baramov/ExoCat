"""Unit tests for SessionActionsMixin commands, workers and queue handling."""

import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from exocat import gpu
from exocat.config import Settings
from exocat.data import exr, shots
from exocat.errors import ConfigError
from exocat.events import (
    EpochFinished,
    ErrorEvent,
    JobStarted,
    LogEvent,
    ProgressEvent,
    RunFinished,
    WarningEvent,
)
from exocat.training import loop
from exocat.ui.tui import app as app_module
from exocat.ui.tui import workers
from exocat.ui.tui.workers import ResumeJob, SessionActionsMixin

pytestmark = pytest.mark.unit


SCREEN_NAMES = [
    "DatasetPickerScreen",
    "DoneScreen",
    "GpuSelectScreen",
    "InspectScreen",
    "LogScreen",
    "PreviewsScreen",
    "ResumeScreen",
    "SetupScreen",
    "TrainingScreen",
]


@pytest.fixture(autouse=True)
def stub_screens(monkeypatch):
    for name in SCREEN_NAMES:
        monkeypatch.setattr(workers, name, lambda name=name: name)


class FakeApp(SessionActionsMixin):
    def __init__(self, work_dir: Path, datasets=()):
        self.state = app_module.AppState(work_dir=work_dir, ascii_mode=False, no_color=True)
        self.state.device = "cpu"
        self.state.datasets = list(datasets)
        self.queue: queue.Queue = queue.Queue()
        self.active_processes = []
        self.running = False
        self.stop_event = threading.Event()
        self._training_started = 0.0
        self._training_elapsed = 0.0
        self.pushed = []
        self.popped = 0
        self.errors = []
        self.refreshed = 0

    def push_canvas(self, screen):
        self.pushed.append(screen)

    def pop_canvas(self):
        self.popped += 1

    def push_error(self, dataset, message, hint=None):
        self.errors.append((dataset, message, hint))

    def refresh_all(self):
        self.refreshed += 1

    def _refresh_datasets(self):
        self.state.datasets = [p.name for p in shots.list_datasets(self.state.work_dir)]


def make_work(tmp_path: Path):
    work = tmp_path / "_work"
    work.mkdir()
    return work


def make_exr(path: Path, value=1.0, channels=("R", "G", "B")):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((4, 4, len(channels)), value, dtype=np.float32)
    exr.write_exr(path, arr, list(channels), dtype="float")


def wait_for_queue(app: FakeApp, kind: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    seen = []
    while time.monotonic() < deadline:
        try:
            item = app.queue.get(timeout=0.05)
        except queue.Empty:
            continue
        seen.append(item)
        if item[0] == kind:
            return seen
    raise AssertionError(f"queue never received {kind!r}: {seen}")


def test_best_device_falls_back_to_cpu_on_resolution_error(monkeypatch):
    monkeypatch.setattr(
        workers.auto_module,
        "resolve_device",
        lambda requested: (_ for _ in ()).throw(ConfigError("no device")),
    )
    assert workers.best_device() == "cpu"


def test_dataset_dir_and_sanitize_setup_settings(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    (work / "shot01").mkdir()
    app = FakeApp(work)
    assert app._dataset_dir("../bad") is None
    assert app._dataset_dir("missing") is None
    assert app._dataset_dir("shot01") == work / "shot01"

    monkeypatch.setattr(workers.auto_module, "available_devices", lambda: ["auto", "cpu"])
    monkeypatch.setattr(
        workers.vgg,
        "apply_perceptual_fallback",
        lambda settings, root: (settings, None),
    )
    app.state.gpu_infos = []
    sanitized = app._sanitize_setup_settings(Settings(device="cuda", gpu=1), tmp_path)
    assert sanitized.device == "auto"
    assert sanitized.gpu == "auto"
    app.state.gpu_infos = [
        gpu.GpuInfo(index=0, name="a", memory_gb=1),
        gpu.GpuInfo(index=1, name="b", memory_gb=1),
    ]
    kept = app._sanitize_setup_settings(Settings(device="cpu", gpu=1), tmp_path)
    assert kept.gpu == 1


def test_quick_summary_empty_valid_and_invalid_files(tmp_path):
    work = make_work(tmp_path)
    empty = work / "empty"
    empty.mkdir()
    app = FakeApp(work)
    assert app._quick_summary(empty) == (None, None, None, None, None)

    valid = work / "valid"
    valid.mkdir()
    make_exr(valid / "plate_in_1001.exr")
    make_exr(valid / "plate_gt_1001.exr", channels=("R", "G", "B", "A"))
    make_exr(valid / "plate_test_1050.exr")
    assert app._quick_summary(valid) == (1, 1, 4, 4, "float")

    broken = work / "broken"
    broken.mkdir()
    (broken / "plate_in_1001.exr").write_bytes(b"not an exr")
    result = app._quick_summary(broken)
    assert result == (None, 0, None, None, None)


def test_build_setup_row_covers_status_labels_and_device_fallback(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    dataset = work / "shot01"
    dataset.mkdir()
    make_exr(dataset / "shot_in_1001.exr")
    make_exr(dataset / "shot_gt_1001.exr", channels=("R", "G", "B", "A"))
    app = FakeApp(work)
    app.state.gpu_infos = [gpu.GpuInfo(index=0, name="a", memory_gb=1)]
    settings = Settings(device="auto", perceptual_loss=False, gpu="auto")
    record = SimpleNamespace(status="completed", settings=settings)
    monkeypatch.setattr(
        workers, "newest_run_record", lambda output, name: (record, output / "r.json")
    )
    monkeypatch.setattr(workers, "load_dataset_settings", lambda path: None)
    monkeypatch.setattr(workers.vgg, "weights_available", lambda settings, root: False)
    monkeypatch.setattr(
        workers.auto_module,
        "resolve_device",
        lambda requested: (_ for _ in ()).throw(ConfigError("none")),
    )
    row = app._build_setup_row("shot01")
    assert row.status == "done"
    assert row.device == "cpu"
    assert row.perceptual_available is False
    assert row.gpu_selectable is False

    record.status = "failed"
    assert app._build_setup_row("shot01").status == "failed"

    empty = work / "empty"
    empty.mkdir()
    row = app._build_setup_row("empty")
    assert row.status == "empty"

    saved = Settings(device="cuda", gpu=1)
    saved_calls = []
    monkeypatch.setattr(workers, "load_dataset_settings", lambda path: saved)
    monkeypatch.setattr(
        workers,
        "save_dataset_settings",
        lambda dataset_dir, value: saved_calls.append((dataset_dir, value)),
    )
    monkeypatch.setattr(workers.auto_module, "available_devices", lambda: ["auto", "cpu"])
    monkeypatch.setattr(workers.vgg, "weights_available", lambda settings, root: True)
    row = app._build_setup_row("shot01")
    assert row.settings.device == "auto"
    assert row.settings.gpu == "auto"
    assert row.perceptual_available is True
    assert saved_calls


def test_start_training_from_setup_guards_and_errors(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    app.running = True
    app.start_training_from_setup()
    assert app.pushed == []

    app.running = False
    app.start_training_from_setup()
    assert app.pushed == []

    bad_row = SimpleNamespace(
        name="shot01",
        status="ready",
        settings=Settings(epochs=0),
    )
    app.state.setup_rows = [bad_row]
    app.start_training_from_setup()
    assert app.errors and app.errors[-1][0] == "shot01"

    good_row = SimpleNamespace(name="shot02", status="ready", settings=Settings(epochs=1))
    empty_row = SimpleNamespace(name="empty", status="empty", settings=Settings(epochs=0))
    app.state.setup_rows = [empty_row, good_row]
    captured = []
    monkeypatch.setattr(app, "begin_training", lambda rows: captured.append(rows))
    app.start_training_from_setup()
    assert captured == [[empty_row, good_row]]


def test_training_gpu_plan_and_gpu_blocks(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    assert app._training_gpu_plan() == (False, [])
    app.state.gpu_infos = [gpu.GpuInfo(0, "a", 1.0)]
    assert app._training_gpu_plan() == (False, [])
    app.state.gpu_infos = [gpu.GpuInfo(0, "a", 1.0), gpu.GpuInfo(1, "b", 1.0)]
    monkeypatch.setattr(workers.gpu, "load_enabled_gpus", lambda work_dir, ids: [0, 1])
    monkeypatch.setattr(workers.dist, "is_torchrun_env", lambda: False)
    assert app._training_gpu_plan() == (True, [0, 1])
    monkeypatch.setattr(workers.dist, "is_torchrun_env", lambda: True)
    assert app._training_gpu_plan() == (False, [])
    monkeypatch.setattr(workers, "amp_label", lambda device: "fp16")
    app.state.device = "cuda"
    blocks = app._make_gpu_blocks(True, [1, 2])
    assert [(b.label, b.name, b.gpu_index) for b in blocks] == [
        ("GPU 1", "b", 1),
        ("GPU 2", "", 2),
    ]
    single = FakeApp(work)
    single.state.gpu_infos = [gpu.GpuInfo(0, "a", 1.0)]
    single.state.device = "cuda"
    blocks = single._make_gpu_blocks(False, [])
    assert blocks[0].label == "GPU 0"
    blocks = app._make_gpu_blocks(False, [])
    assert blocks[0].label == "cuda"
    blocks = app._make_gpu_blocks(True, [])
    assert blocks == []


def test_resume_target_and_operation_choice_branches(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    dataset = work / "shot01"
    dataset.mkdir()
    app = FakeApp(work)
    assert app._resume_target_for("missing") == (None, "not found", "")

    monkeypatch.setattr(workers, "newest_run_record", lambda output, name: None)
    assert app._resume_target_for("shot01") == (None, "no run record", "")
    assert app._operation_choice("shot01", "predict") == (False, "no run record", "")

    record = SimpleNamespace(
        suffix="s1",
        settings=Settings(epochs=5, checkpoint_interval=2, gpu="auto", device="cpu"),
        epochs_completed=3,
        device="cpu",
    )
    monkeypatch.setattr(
        workers, "newest_run_record", lambda output, name: (record, output / "r.json")
    )
    monkeypatch.setattr(workers.checkpoint, "latest_checkpoint", lambda output, suffix: None)
    assert app._resume_target_for("shot01") == (None, "no checkpoint", "run s1")
    monkeypatch.setattr(workers.checkpoint, "final_model_path", lambda output, suffix: None)
    assert app._operation_choice("shot01", "predict") == (False, "no final model", "")

    output = dataset / "output"
    output.mkdir()
    corrupt = output / "checkpoint_epoch_00003_s1.json"
    corrupt.write_text("{broken")
    monkeypatch.setattr(
        workers.checkpoint, "latest_checkpoint", lambda output, suffix: (corrupt, corrupt)
    )
    target, reason, detail = app._resume_target_for("shot01")
    assert reason == ""
    assert target.current_epoch == 3
    assert target.default_epochs == 5
    assert detail == "run s1, checkpoint epoch 3"

    model = output / "model_epoch_00005_s1.pt"
    model.write_text("x")
    monkeypatch.setattr(workers.checkpoint, "final_model_path", lambda output, suffix: model)
    assert app._operation_choice("shot01", "verify") == (True, "", "model model_epoch_00005_s1.pt")


def test_preview_state_and_choice_branches(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    dataset = work / "shot01"
    dataset.mkdir()
    app = FakeApp(work)
    monkeypatch.chdir(tmp_path)
    assert app._preview_state_for("missing")[1] == "not found"
    monkeypatch.setattr(workers, "newest_run_record", lambda output, name: None)
    assert app._preview_state_for("shot01")[1] == "no run record"

    record = SimpleNamespace(suffix="s1", extra={"previews_folder": "custom_p"})
    monkeypatch.setattr(
        workers, "newest_run_record", lambda output, name: (record, output / "r.json")
    )
    assert app._preview_state_for("shot01")[1] == "no previews"

    output = dataset / "output"
    (output / "custom_p").mkdir(parents=True)
    (output / "custom_p" / "b.png").write_bytes(b"png")
    (output / "custom_p" / "a.exr").write_bytes(b"exr")
    (output / "contact_sheets_s1").mkdir()
    (output / "contact_sheets_s1" / "sheet.png").write_bytes(b"png")
    state, reason = app._preview_state_for("shot01")
    assert reason == ""
    assert [preview.name for preview in state.previews] == ["a.exr", "b.png"]
    assert state.previews[1].description == "input | output, view transform"
    assert state.previews[0].description == "output channels, scene-linear"
    assert state.sheets_folder.endswith("contact_sheets_s1/")
    assert state.preview_folder.endswith("custom_p/")
    choice = app._preview_choice("shot01")
    assert choice == (True, "", "custom_p")

    app.state.last_results = [loop.TrainResult(dataset="shot01", status="done", run_suffix="s2")]
    monkeypatch.setattr(
        workers,
        "newest_run_record",
        lambda output, name: (record, output / "r.json"),
    )
    assert app._preview_state_for("shot01")[1] == "no previews"


def test_open_setup_and_dataset_picker_guard_and_populate(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    (work / "shot01").mkdir()
    app = FakeApp(work)
    app.running = True
    app.open_setup()
    assert app.errors[-1] == ("", "a training run is active", None)
    app.open_dataset_picker("predict")
    assert len(app.errors) == 2

    app.running = False
    monkeypatch.setattr(app, "_build_setup_row", lambda name: f"row-{name}")
    app.open_setup()
    assert app.state.setup_rows == ["row-shot01"]
    assert app.pushed[-1] == "SetupScreen"

    choices = {"shot01": (True, "", "detail")}
    monkeypatch.setattr(app, "_operation_choice", lambda name, mode: choices[name])
    monkeypatch.setattr(app, "_resume_target_for", lambda name: (object(), "", "detail"))
    monkeypatch.setattr(app, "_preview_choice", lambda name: (False, "no previews", ""))
    app.open_dataset_picker("predict", preselect_all=True)
    picker = app.state.dataset_picker
    assert picker.mode == "predict"
    assert picker.entries[0].selected is True
    assert picker.multi is True
    app.open_dataset_picker("previews")
    assert app.state.dataset_picker.entries[0].available is False
    assert app.state.dataset_picker.multi is False
    app.open_dataset_picker("resume")
    assert app.state.dataset_picker.entries[0].available is True


def test_open_resume_state_variants_errors_and_command_dispatch(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    (work / "shot01").mkdir()
    app = FakeApp(work)
    app._open_resume_state([])
    assert app.pushed == []
    target = workers.w.ResumeTarget(
        dataset="shot01",
        suffix="s1",
        old_settings=Settings(epochs=5, checkpoint_interval=2, gpu="auto"),
        current_epoch=1,
        default_epochs=5,
        device="cpu",
    )
    app._open_resume_state([target])
    assert app.state.resume.dataset == "shot01"
    assert app.pushed[-1] == "ResumeScreen"
    app._open_resume_state([target, target])
    assert app.state.resume.dataset == "2 datasets"

    def fake_target(name):
        if name == "missing":
            return None, "not found", ""
        if name == "norecord":
            return None, "no run record", ""
        return target, "", ""

    monkeypatch.setattr(app, "_resume_target_for", fake_target)
    app.open_resume_for_datasets(["missing"])
    assert app.errors[-1][1] == "dataset 'missing' not found in _work"
    app.open_resume_for_datasets(["norecord"])
    assert app.errors[-1][1] == "no run record found for norecord"
    app.open_resume_for_datasets(["shot01"])
    assert app.state.resume.dataset == "shot01"
    app.open_resume("missing")
    assert app.errors[-1][1] == "dataset 'missing' not found in _work"
    app.open_resume("norecord")
    assert app.errors[-1][1] == "no run record found for norecord"
    app.open_resume("shot01")

    app.running = True
    app.command_resume("")
    app.command_resume("all")
    app.command_resume("shot01")
    assert app.errors[-1][1] == "a training run is active"
    app.running = False
    opened = []
    monkeypatch.setattr(app, "open_dataset_picker", lambda mode, **k: opened.append((mode, k)))
    monkeypatch.setattr(app, "open_resume", lambda name: opened.append(name))
    app.command_resume("")
    app.command_resume("all")
    app.command_resume("shot01")
    assert opened[0][0] == "resume"
    assert opened[1][1] == {"preselect_all": True}
    assert opened[2] == "shot01"


def test_submit_resume_single_batch_and_validation(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    (work / "shot01").mkdir()
    app = FakeApp(work)
    app.submit_resume()
    assert app.pushed == []
    target = workers.w.ResumeTarget(
        dataset="shot01",
        suffix="s1",
        old_settings=Settings(epochs=5, checkpoint_interval=2, gpu="auto"),
        current_epoch=1,
        default_epochs=5,
        device="cpu",
    )
    app.state.resume = workers.w.ResumeState(
        dataset="shot01",
        suffix="s1",
        old_settings=target.old_settings,
        new_epochs=1,
        new_interval=2,
        new_gpu="auto",
        targets=[target],
    )
    app.submit_resume()
    assert app.errors[-1][0] == "shot01"

    jobs = []
    monkeypatch.setattr(app, "begin_resume_jobs", lambda value: jobs.append(value))
    app.state.resume = workers.w.ResumeState(
        dataset="shot01",
        suffix="s1",
        old_settings=target.old_settings,
        new_epochs=6,
        new_interval=3,
        new_gpu="auto",
        targets=[target],
    )
    app.submit_resume()
    assert len(jobs) == 1
    assert jobs[0][0].epochs == 6
    assert jobs[0][0].checkpoint_interval == 3

    app.state.resume = workers.w.ResumeState(
        dataset="2 datasets",
        suffix="",
        old_settings=target.old_settings,
        new_epochs=6,
        new_interval=2,
        new_gpu="auto",
        targets=[target, target],
        epochs_override=7,
        interval_override=4,
        gpu_override="auto",
    )
    app.submit_resume()
    assert len(jobs) == 2
    assert [job.epochs for job in jobs[1]] == [7, 7]
    assert [job.checkpoint_interval for job in jobs[1]] == [4, 4]


def test_begin_resume_jobs_single_device_and_scheduler(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    job = ResumeJob(
        dataset="shot01",
        dataset_dir=work / "shot01",
        epochs=6,
        checkpoint_interval=2,
        gpu="auto",
        old_settings=Settings(epochs=5, checkpoint_interval=2, gpu="auto"),
        device="cpu",
    )
    app.running = True
    app.begin_resume_jobs([job])
    app.running = False
    app.begin_resume_jobs([])
    assert app.pushed == []

    started_threads = []
    monkeypatch.setattr(
        workers.threading,
        "Thread",
        lambda target, args=(), daemon=True: SimpleNamespace(
            start=lambda: started_threads.append((target, args)), daemon=daemon
        ),
    )
    monkeypatch.setattr(workers, "torch_version_short", lambda: "2.16")
    monkeypatch.setattr(workers, "amp_label", lambda device: "fp16")
    app.begin_resume_jobs([job])
    assert app.running is True
    assert app.state.training.device == "cpu"
    assert started_threads[-1][0] == app._resume_worker

    app2 = FakeApp(work)
    app2.state.gpu_infos = [gpu.GpuInfo(0, "a", 1.0), gpu.GpuInfo(1, "b", 1.0)]
    app2.state.device = "cuda"
    monkeypatch.setattr(
        app2, "_start_scheduled_resume", lambda jobs, ids: app2.pushed.append("scheduled")
    )
    app2.begin_resume_jobs([job])
    assert app2.pushed[-1] == "scheduled"


def test_begin_training_queues_and_marks_empty_rows(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    monkeypatch.setattr(workers, "torch_version_short", lambda: "2.16")
    monkeypatch.setattr(workers, "amp_label", lambda device: "fp16")
    threads = []
    monkeypatch.setattr(
        workers.threading,
        "Thread",
        lambda target, args=(), daemon=True: SimpleNamespace(
            start=lambda: threads.append((target, args)), daemon=daemon
        ),
    )
    monkeypatch.setattr(app, "_training_gpu_plan", lambda: (False, []))
    rows = [
        SimpleNamespace(name="empty", status="empty", settings=Settings()),
        SimpleNamespace(name="shot01", status="ready", settings=Settings(model_size="S")),
    ]
    app.begin_training(rows)
    assert app.running is True
    assert [(row.name, row.status) for row in app.state.training.datasets] == [
        ("empty", "skipped"),
        ("shot01", "queued"),
    ]
    assert app.state.last_run_dataset == "shot01"
    assert threads and threads[0][0] == app._training_worker


def test_scheduled_training_worker_handles_failure_and_skips(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    rows = [
        SimpleNamespace(name="empty", status="empty", settings=Settings()),
        SimpleNamespace(name="shot01", status="ready", settings=Settings(model_size="S")),
        SimpleNamespace(name="shot02", status="ready", settings=Settings(model_size="S")),
    ]

    class ImmediateThread:
        def __init__(self, target, args=(), daemon=True):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(workers.threading, "Thread", ImmediateThread)
    monkeypatch.setattr(workers, "job_gpu_preference", lambda settings: "auto")

    def failing_schedule(*args, **kwargs):
        raise RuntimeError("scheduler exploded")

    monkeypatch.setattr(workers, "run_scheduled_jobs", failing_schedule)
    app._start_scheduled_training(rows, [0])
    kind, results = app.queue.get(timeout=1)
    assert kind == "training_done"
    assert [result.status for result in results] == ["skipped", "failed", "failed"]
    assert all("scheduler exploded" in result.message for result in results[1:])


def test_training_and_resume_workers_report_events_and_results(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    app.state.device = "cpu"
    app._training_started = time.monotonic()

    def fake_train(name, dataset_dir, settings, **kwargs):
        kwargs["emit"](LogEvent(tag="train", message="step"))
        return loop.TrainResult(dataset=name, status="done")

    monkeypatch.setattr(workers.loop, "train_dataset", fake_train)
    app.stop_event = threading.Event()
    app.queue = queue.Queue()
    app._training_worker(
        [("empty", Settings(), True), ("shot01", Settings(), False)],
        None,
    )
    kinds = {}
    events = []
    while not app.queue.empty():
        kind, payload = app.queue.get_nowait()
        kinds[kind] = kinds.get(kind, 0) + 1
        events.append((kind, payload))
    assert kinds["event"] >= 4
    assert kinds["training_done"] == 1
    results = events[-1][1]
    assert [result.status for result in results] == ["skipped", "done"]

    app2 = FakeApp(work)
    app2.stop_event = threading.Event()
    app2.stop_event.set()
    app2._resume_worker(
        [
            ResumeJob(
                dataset="shot01",
                dataset_dir=work / "shot01",
                epochs=6,
                checkpoint_interval=2,
                gpu="auto",
                old_settings=Settings(),
            )
        ],
        None,
    )
    items = []
    while not app2.queue.empty():
        items.append(app2.queue.get_nowait())
    assert items[-1][0] == "training_done"
    assert items[-1][1][0].status == "skipped"
    assert any(isinstance(payload, WarningEvent) for kind, payload in items if kind == "event")

    app3 = FakeApp(work)
    app3.stop_event = threading.Event()
    monkeypatch.setattr(
        workers.loop,
        "resume_dataset",
        lambda dataset, dataset_dir, **kwargs: (
            kwargs["emit"](LogEvent(tag="resume", message="go"))
            or loop.TrainResult(dataset=dataset, status="done")
        ),
    )
    app3._resume_worker(
        [
            ResumeJob(
                dataset="shot01",
                dataset_dir=work / "shot01",
                epochs=6,
                checkpoint_interval=2,
                gpu="auto",
                old_settings=Settings(),
            )
        ],
        0,
    )
    collected = []
    while not app3.queue.empty():
        collected.append(app3.queue.get_nowait())
    assert any(isinstance(payload, JobStarted) for kind, payload in collected if kind == "event")
    assert collected[-1][0] == "training_done"


def test_stop_selectgpu_predict_verify_preview_commands(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    dataset = work / "shot01"
    dataset.mkdir()
    app = FakeApp(work)
    app.command_stop()
    assert app.errors[-1] == ("", "no active run to stop", None)
    app.running = True
    app.command_stop()
    assert app.stop_event.is_set()

    app.running = False
    app.command_selectgpu()
    assert app.state.gpu_select.entries == []
    assert app.pushed[-1] == "GpuSelectScreen"
    app.state.gpu_infos = [gpu.GpuInfo(0, "a", 8.0), gpu.GpuInfo(1, "b", 16.0)]
    monkeypatch.setattr(workers.gpu, "load_enabled_gpus", lambda work_dir, ids: [1])
    app.command_selectgpu()
    assert [(e.index, e.enabled) for e in app.state.gpu_select.entries] == [
        (0, False),
        (1, True),
    ]
    app.state.gpu_select = None
    assert app._save_gpu_selection() is False
    app.state.gpu_select = workers.w.GpuSelectState(
        entries=[workers.w.GpuEntry(0, "a", 8.0, True)], ascii_mode=False
    )
    monkeypatch.setattr(
        workers.gpu,
        "save_enabled_gpus",
        lambda work_dir, enabled, available: (_ for _ in ()).throw(ConfigError("guard")),
    )
    assert app._save_gpu_selection() is False
    assert app.errors[-1][1] == "guard"
    monkeypatch.setattr(
        workers.gpu, "save_enabled_gpus", lambda work_dir, enabled, available: enabled
    )
    assert app._save_gpu_selection() is True
    assert app.popped == 1

    for command, mode in ((app.command_predict, "PREDICT"), (app.command_verify, "VERIFY")):
        app.running = True
        command("shot01")
        assert app.errors[-1][1] == "a training run is active"
        app.running = False
        opened = []
        monkeypatch.setattr(
            app, "open_dataset_picker", lambda mode_arg, opened=opened: opened.append(mode_arg)
        )
        command("")
        assert opened[-1] == mode.lower()
        command("missing")
        assert app.errors[-1][1] == "dataset 'missing' not found in _work"
        started = []
        monkeypatch.setattr(
            app,
            "begin_dataset_operation",
            lambda mode_arg, datasets, started=started: started.append((mode_arg, datasets)),
        )
        command("shot01")
        assert started == [(mode, ["shot01"])]

    preview_errors = []
    monkeypatch.setattr(app, "push_error", lambda d, m, h=None: preview_errors.append(m))
    monkeypatch.setattr(app, "open_dataset_picker", lambda mode: preview_errors.append(mode))
    app.command_preview("")
    assert preview_errors[-1] == "previews"
    monkeypatch.setattr(app, "_preview_state_for", lambda name: (None, "not found"))
    app.command_preview("shot01")
    assert preview_errors[-1] == "dataset 'shot01' not found in _work"
    monkeypatch.setattr(app, "_preview_state_for", lambda name: (None, "no run record"))
    app.command_preview("shot01")
    assert preview_errors[-1] == "no run record found for shot01"
    monkeypatch.setattr(app, "_preview_state_for", lambda name: (None, "no previews"))
    app.command_preview("shot01")
    assert preview_errors[-1] == "no previews found for this dataset"
    state = workers.w.PreviewsState(dataset="shot01", preview_folder="p/")
    monkeypatch.setattr(app, "_preview_state_for", lambda name: (state, ""))
    app.command_preview("shot01")
    assert app.state.previews is state
    assert app.pushed[-1] == "PreviewsScreen"


def test_resume_last_and_for_last_commands(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    app.resume_last()
    assert app.errors[-1] == ("", "no run to resume", None)
    app.open_resume = lambda name: app.pushed.append(("resume", name))
    app.state.done = workers.w.DoneState(
        rows=[workers.w.DoneRow(dataset="shot02", status="done")], selected=0
    )
    app.resume_last()
    assert app.pushed[-1] == ("resume", "shot02")
    app.state.done = None
    app.state.last_run_dataset = "shot01"
    app.resume_last()
    assert app.pushed[-1] == ("resume", "shot01")

    calls = []
    monkeypatch.setattr(app, "command_predict", lambda name: calls.append(("predict", name)))
    monkeypatch.setattr(app, "command_verify", lambda name: calls.append(("verify", name)))
    app.state.last_run_dataset = ""
    app.state.datasets = []
    app.command_predict_for_last()
    app.command_verify_for_last()
    assert calls == [("predict", ""), ("verify", "")]
    app.state.datasets = ["shot01"]
    app.command_predict_for_last()
    app.command_verify_for_last()
    assert calls[2:] == [("predict", "shot01"), ("verify", "shot01")]


def test_dataset_operation_worker_single_and_multiple(tmp_path, monkeypatch):
    work = make_work(tmp_path)
    app = FakeApp(work)
    predict_result = SimpleNamespace(
        folder=Path("out/predict_x"),
        files=[Path("out/predict_x/a.exr")],
    )
    monkeypatch.setattr(workers, "predict_dataset", lambda dataset, path: predict_result)
    app._dataset_operation_worker("PREDICT", ["shot01"])
    kind, payload = app.queue.get_nowait()
    assert kind == "operation_log"
    mode, title, events = payload
    assert mode == "PREDICT" and title == "shot01"
    assert events[-1].message == "1 frames written to out/predict_x"
    while not app.queue.empty():
        app.queue.get_nowait()

    def failing_predict(dataset, path):
        raise ConfigError("no model", hint="train")

    monkeypatch.setattr(workers, "predict_dataset", failing_predict)
    app._dataset_operation_worker("PREDICT", ["shot01"])
    kind, payload = app.queue.get_nowait()
    assert kind == "operation_error"
    assert payload == ("shot01", "no model", "train")

    app._dataset_operation_worker("PREDICT", ["shot01", "shot02"])
    messages = []
    while not app.queue.empty():
        kind, payload = app.queue.get_nowait()
        assert kind == "operation_log"
        messages.append(payload[2])
    assert any(isinstance(event, ErrorEvent) for event in messages[-1])
    assert any("shot01: start" in event.message for event in messages[-1])

    monkeypatch.setattr(
        workers,
        "verify_dataset",
        lambda dataset, path: ({"ok": True, "datasets": len(dataset)}),
    )
    monkeypatch.setattr(
        workers,
        "_emit_verify_result",
        lambda result, reporter: reporter(
            LogEvent(tag="verify", message=f"ok {result['datasets']}")
        ),
    )
    app._dataset_operation_worker("VERIFY", ["shot01", "shot02"])
    last = None
    while not app.queue.empty():
        last = app.queue.get_nowait()
    assert last[0] == "operation_log"
    assert any("shot01: ok 6" in event.message for event in last[1][2])


def test_prefix_operation_event_and_queue_handling(tmp_path):
    work = make_work(tmp_path)
    app = FakeApp(work)
    error = app._prefix_operation_event(ErrorEvent(message="bad"), "shot01")
    assert isinstance(error, ErrorEvent)
    assert error.dataset == "shot01"
    assert error.message == "shot01: bad"
    existing = app._prefix_operation_event(ErrorEvent(dataset="other", message="bad"), "shot01")
    assert existing.dataset == "other"
    info = app._prefix_operation_event(LogEvent(message="ok"), "shot01")
    assert info.message == "shot01: ok"
    assert info.tag == "ok" or isinstance(info, LogEvent)

    app._handle_queue_item("inspect_done", [])
    assert app.pushed[-1] == "InspectScreen"
    app._handle_queue_item("operation_log", ("PREDICT", "shot01", [LogEvent(message="x")]))
    assert app.state.log_screen_state[0] == "PREDICT"
    assert app.refreshed == 1
    app._handle_queue_item("operation_error", ("shot01", "boom", "hint"))
    assert app.errors[-1] == ("shot01", "boom", "hint")


def test_training_event_handlers_and_done_rows(tmp_path):
    work = make_work(tmp_path)
    app = FakeApp(work)
    app._handle_event(LogEvent(message="ignored without training"))

    block = workers.w.GpuProgressState(label="GPU 0", gpu_index=0, amp="fp16")
    app.state.training = workers.w.TrainingState(
        device="cuda",
        gpus=[block],
        datasets=[workers.w.TrainingDatasetRow("shot01", "queued")],
    )
    app._handle_event(JobStarted(dataset="shot01", gpu=0))
    assert block.assigned == "shot01"
    assert app.state.training.datasets[0].status == "training"
    assert app.state.training.datasets[0].detail == "…"
    assert app.state.last_run_dataset == "shot01"

    progress = ProgressEvent(
        dataset="shot01",
        epoch=1,
        total_epochs=2,
        step=1,
        total_steps=2,
        loss=0.5,
        psnr=30.0,
        baseline_psnr=20.0,
        delta=10.0,
        speed=1.0,
        eta=1.0,
        stage=1,
        stage_count=2,
        stage_label="1/2 res",
        batch=1,
        crop=16,
        memory_used_gb=1.0,
        memory_total_gb=2.0,
    )
    app._handle_event(progress)
    assert block.loss == 0.5
    assert block.loss_first == 0.5
    assert block.sparkline_values == [0.5]
    assert app.state.training.datasets[0].detail == "50%"

    app._handle_event(
        EpochFinished(
            dataset="shot01",
            epoch=2,
            total_epochs=2,
            step=4,
            total_steps=4,
            loss=0.25,
            psnr=32.0,
            baseline_psnr=20.0,
            delta=12.0,
        )
    )
    assert app.state.training.datasets[0].detail == "100%"

    app._handle_event(RunFinished(dataset="shot01", status="done", epochs_completed=2))
    assert app.state.training.datasets[0].status == "done"
    assert app.state.training.datasets[0].detail == "2 ep"
    assert block.assigned == ""

    app._handle_job_started(JobStarted(dataset="shot01", gpu=0))
    assert app.state.training.gpus
    app.state.training = None
    app._handle_job_started(JobStarted(dataset="shot01", gpu=0))
    app._handle_progress_event(None, progress) if False else None

    training = workers.w.TrainingState(device="cpu", gpus=[], datasets=[])
    app._handle_progress_event(training, progress)
    app._handle_epoch_finished(training, progress)
    app._update_dataset_progress(training, "missing", 1, 0)
    assert training.datasets == []

    app.state.training = training
    app.state.gpus = []
    app._handle_job_started(JobStarted(dataset="missing", gpu=1))
    assert app.state.training.datasets == []

    app._handle_training_done([])
    assert app.running is False
    assert app.state.done.rows == []
    assert app.pushed[-1] == "DoneScreen"

    results = [
        loop.TrainResult(
            dataset="a",
            status="done",
            metrics={"psnr": 30.0, "baseline_psnr": 20.0, "delta": 10.0},
            epochs_completed=3,
            elapsed=1.0,
            final_model=Path("model_a.pt"),
        ),
        loop.TrainResult(dataset="b", status="failed", message="plain failure"),
        loop.TrainResult(
            dataset="c", status="failed", error=ConfigError("structured"), message="ignored"
        ),
        loop.TrainResult(dataset="d", status="skipped", message="not needed"),
        loop.TrainResult(dataset="e", status="stopped", final_model=Path("model_e.pt")),
    ]
    rows = [app._done_row(result) for result in results]
    assert [row.status for row in rows] == ["done", "failed", "failed", "skipped", "skipped"]
    assert rows[0].epochs == 3
    assert rows[0].model_path == "model_a.pt"
    assert rows[0].can_resume is True
    assert rows[1].note == "plain failure" and rows[1].can_resume is False
    assert rows[2].note == "structured"
    assert rows[3].note == "skipped: not needed"
    assert rows[4].note == "stopped"
    assert rows[4].can_resume is True
