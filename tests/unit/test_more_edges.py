"""Final unit coverage for remaining branches across modules."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exocat import predict
from exocat.cli import _default_command
from exocat.config import Settings
from exocat.data import dataset as dataset_module
from exocat.errors import DatasetError
from exocat.events import WarningEvent
from exocat.models.wrapper import ModelSpec
from exocat.training import auto, checkpoint, loop, losses
from exocat.training import session as s
from exocat.training.dist import DistContext
from exocat.ui.tui import app as app_module
from exocat.ui.tui import controller, widgets

pytestmark = pytest.mark.unit


def test_cli_default_command_tty_launches_tui(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    launched = []

    def fake_run_tui(**kwargs):
        launched.append(kwargs)
        return 5

    monkeypatch.setattr(app_module, "run_tui", fake_run_tui)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "_work").mkdir()
    assert (
        _default_command(
            SimpleNamespace(no_tui=False, json=False, no_color=True, ascii=True), object()
        )
        == 5
    )
    assert launched == [{"work_dir": tmp_path / "_work", "no_color": True, "ascii_mode": True}]


def test_dataset_empty_without_prepare_and_output_channel_mismatch(tmp_path):
    empty = tmp_path / "_work" / "empty"
    empty.mkdir(parents=True)
    with pytest.raises(DatasetError, match="no EXR files found"):
        dataset_module.DatasetScan.scan(
            "empty", empty, settings=Settings(crop_size=4), prepare=False
        )

    root = tmp_path / "_work" / "bad_out"
    root.mkdir(parents=True)
    inp = np.ones((4, 4, 3), np.float32)
    for frame, out_channels in ((1001, ["R", "G", "B", "A"]), (1002, ["R", "G"])):
        from exocat.data import exr

        exr.write_exr(root / f"a_in_{frame}.exr", inp, ["R", "G", "B"])
        gt = np.ones((4, 4, len(out_channels)), np.float32)
        exr.write_exr(root / f"a_gt_{frame}.exr", gt, out_channels)
    with pytest.raises(DatasetError, match="a_gt_1002.exr"):
        dataset_module.DatasetScan.scan("bad_out", root, settings=Settings(crop_size=4))


def test_predict_unique_folder_increments_past_existing(tmp_path):
    (tmp_path / "predict_base").mkdir()
    assert predict._unique_folder(tmp_path, "base") == tmp_path / "predict_base_2"
    (tmp_path / "predict_base_2").mkdir()
    assert predict._unique_folder(tmp_path, "base") == tmp_path / "predict_base_3"


def test_auto_measure_actual_cuda_and_mps_peak_branches(monkeypatch):
    class DummyModel:
        def __init__(self):
            self.param = torch.nn.Parameter(torch.ones(1))

        def to(self, device):
            return self

        def train(self):
            return self

        def parameters(self):
            return iter([self.param])

        def forward_norm(self, x):
            return x * self.param

    monkeypatch.setattr(auto.ModelSpec, "build", lambda self: DummyModel())
    original_randn = torch.randn

    def cpu_randn(*args, device=None, **kwargs):
        return original_randn(*args, **kwargs)

    monkeypatch.setattr(auto.torch, "randn", cpu_randn)
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda_empty"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: calls.append("reset"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 4096.0)
    assert auto._measure_actual("S", 1, 2, 2, 4, "cuda") == 4096
    assert "reset" in calls and "cuda_empty" in calls

    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps_empty"))
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 1024.0, raising=False)
    assert auto._measure_actual("S", 1, 2, 2, 4, "mps") == 1024
    assert "mps_empty" in calls


def test_checkpoint_skips_orphan_optimizer_state_and_missing_weights_file(tmp_path):
    spec = ModelSpec("S", 1, 1, [1.0], [1.0], False, [])
    model = spec.build()
    extra = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([*model.parameters(), extra], lr=1e-3)
    x = torch.randn(1, 1, 8, 8)
    loss = model.forward_norm(x).pow(2).mean() + extra.pow(2).mean()
    loss.backward()
    optimizer.step()
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    checkpoint.save_checkpoint(
        output_dir=tmp_path,
        suffix="s1",
        epoch=1,
        step=1,
        settings=Settings(),
        spec=spec,
        model=model,
        ema_model=None,
        optimizer=optimizer,
        scaler=scaler,
        ema_state={},
        channels_in=["R"],
        channels_out=["R"],
        norm_in={"R": 1.0},
        norm_out={"R": 1.0},
        amp={"enabled": False},
        versions={},
    )
    (tmp_path / "checkpoint_epoch_00002_s1.json").write_text("{}")
    found = checkpoint.latest_checkpoint(tmp_path, "s1")
    assert found is not None
    assert found[0].name == "checkpoint_epoch_00001_s1.json"


def test_perceptual_loss_freezes_features_parameters():
    class ParamFeatures(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return (x * self.scale,)

    features = ParamFeatures()
    module = losses.PerceptualLoss(weights_path="", device="cpu", features=features)
    assert all(not parameter.requires_grad for parameter in module.parameters())


def test_session_seed_cuda_step_history_and_epoch_stop_branches(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(seed))
    s._seed_everything(7)
    assert calls and all(value == 7 for value in calls)

    from test_session_helpers import make_training_fake

    session, _emitted = make_training_fake(monkeypatch)
    session.step_times = [0.01] * 50
    plan = {0: (0, 0, False, False, False, 1.0), 1: (0, 0, False, False, False, 1.0)}
    s._training_step(session, [0], plan, total_steps=2, epoch=1)
    assert len(session.step_times) == 50

    session, _ = make_training_fake(monkeypatch)
    monkeypatch.setattr(
        s.torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan"))
    )
    session.amp = {
        "enabled": True,
        "dtype": "fp16",
        "dtype_torch": torch.float16,
        "device_type": "cpu",
    }
    session.scaler = torch.amp.GradScaler("cpu", enabled=True)
    state = {"calls": 0}

    original_step = s.torch.nn.utils.clip_grad_norm_

    def flip_clip(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] == 1:
            return torch.tensor(float("nan"))
        session.amp["enabled"] = False
        return torch.tensor(1.0)

    monkeypatch.setattr(s.torch.nn.utils, "clip_grad_norm_", flip_clip)
    s._training_step(session, [0], plan, total_steps=2, epoch=1)
    assert state["calls"] >= 1
    assert original_step is not None

    stop_session = SimpleNamespace(
        settings=Settings(batch_size=1),
        scan=SimpleNamespace(pairs=[1]),
        ctx=DistContext(rank=0, world_size=1, device="cpu"),
        stop_event=threading.Event(),
    )
    stop_session.stop_event.set()
    assert s._train_epoch(stop_session, 1, 1, {}) == "stopped"

    skip_session = SimpleNamespace(
        settings=Settings(batch_size=1),
        scan=SimpleNamespace(pairs=[1]),
        ctx=DistContext(rank=1, world_size=2, device="cpu"),
        stop_event=threading.Event(),
    )
    monkeypatch.setattr(
        s.dist,
        "epoch_batch_indices",
        lambda *a, **k: [[0]],
    )
    monkeypatch.setattr(s.dist, "rank_slice", lambda *a, **k: [])
    assert s._train_epoch(skip_session, 1, 1, {}) == "ok"


def test_tui_app_on_key_and_run_tui(monkeypatch, tmp_path):
    canvas_screen = object.__new__(app_module.CanvasScreen)
    stopped = []

    def handle_key(screen, event):
        stopped.append("handled")
        return True

    app_obj = SimpleNamespace(screen=canvas_screen, handle_key=handle_key)
    event = SimpleNamespace(
        stop=lambda: stopped.append("stop"), prevent_default=lambda: stopped.append("prevent")
    )
    app_module.ExoCatApp.on_key(app_obj, event)
    assert stopped == ["handled", "stop", "prevent"]
    app_obj.screen = object()
    app_module.ExoCatApp.on_key(app_obj, event)
    assert stopped == ["handled", "stop", "prevent"]

    created = {}

    class FakeApp:
        return_code = 3

        def __init__(self, **kwargs):
            created.update(kwargs)

        def run(self):
            created["run"] = True

    monkeypatch.setattr(app_module, "ExoCatApp", FakeApp)
    assert app_module.run_tui(work_dir=tmp_path, no_color=True, ascii_mode=False) == 3
    assert created["run"] is True


def test_widgets_channels_fallback_and_wide_path_wrap():
    assert widgets._channels_short(["verylongchannel"], 2, "…") == "v…"
    wrapped = widgets._wrap_path_lines("漢漢漢漢漢", 3)
    from exocat.ui.theme import cell_width

    assert all(cell_width(chunk) <= 3 for chunk in wrapped)
    assert "".join(wrapped) == "漢漢漢漢漢"


def test_controller_remaining_small_branches(tmp_path):
    from test_tui_controller_unit import FakeApp, key, screen

    app = FakeApp(tmp_path)
    app.running = True
    app.request_quit()
    assert app.exited == []
    app.running = False
    app.request_quit()
    assert app.exited == [0]

    app.sync_setup_rows()
    app._copy_settings_to_all()
    row = SimpleNamespace(name="missing", settings=Settings())
    app._save_row_settings_original = controller.KeyActionsMixin._save_row_settings
    controller.KeyActionsMixin._save_row_settings(app, row)
    (tmp_path / "_work" / "shot01").mkdir(parents=True)
    controller.KeyActionsMixin._save_row_settings(
        app, SimpleNamespace(name="shot01", settings=Settings())
    )

    app.state.edit_buffer = "22"
    state = SimpleNamespace(targets=[object()], field_index=0, epochs_override=None)
    applied = []
    app._apply_resume_number = lambda st, value: applied.append(value)
    controller.KeyActionsMixin._resume_backspace(app, state)
    assert app.state.edit_buffer == "2"
    assert applied == [2]
    assert app.handle_key(screen(app_module.StartScreen), key("q")) is True


def test_workers_remaining_branches(tmp_path, monkeypatch):
    from test_tui_workers_unit import FakeApp, ResumeJob, make_work

    work = make_work(tmp_path)
    (work / "shot01").mkdir()
    app = FakeApp(work)
    monkeypatch.setattr(
        workers_module(),
        "threading",
        SimpleNamespace(
            Thread=lambda target, args=(), daemon=True: SimpleNamespace(
                start=lambda: target(*args)
            ),
            Event=threading.Event,
        ),
    )

    # _operation_choice not found
    assert app._operation_choice("missing", "predict") == (False, "not found", "")

    # open_resume with no checkpoint reason
    app2 = FakeApp(work)
    app2._resume_target_for = lambda name: (None, "no checkpoint", "")
    app2.open_resume("shot01")
    assert app2.errors[-1][1] == "no checkpoint found for shot01"

    # command_selectgpu running and begin_dataset_operation guards
    app2.running = True
    app2.command_selectgpu()
    assert app2.errors[-1][1] == "a training run is active"
    app2.begin_dataset_operation("PREDICT", ["shot01"])
    assert app2.errors[-1][1] == "a training run is active"
    app2.running = False
    app2.begin_dataset_operation("PREDICT", [])
    assert app2.state.log_screen_state is None

    # training worker stop branch
    app3 = FakeApp(work)
    app3.stop_event.set()
    app3._training_worker([("shot01", Settings(), False)], None)
    items = []
    while not app3.queue.empty():
        items.append(app3.queue.get_nowait())
    assert any(isinstance(payload, WarningEvent) for kind, payload in items if kind == "event")
    assert items[-1][1][0].status == "skipped"

    # scheduled training skipped not-started branch
    rows = [
        SimpleNamespace(name="shot01", status="ready", settings=Settings(model_size="S")),
        SimpleNamespace(name="shot02", status="ready", settings=Settings(model_size="S")),
    ]
    monkeypatch.setattr(workers_module(), "job_gpu_preference", lambda settings: "auto")
    monkeypatch.setattr(
        workers_module(),
        "run_scheduled_jobs",
        lambda *a, **k: [loop.TrainResult(dataset="shot01", status="done")],
    )
    app4 = FakeApp(work)
    app4._start_scheduled_training(rows, [0])
    kind, results = app4.queue.get(timeout=1)
    assert kind == "training_done"
    assert [result.status for result in results] == ["done", "skipped"]

    # scheduled resume failure path
    app5 = FakeApp(work)
    monkeypatch.setattr(
        workers_module(),
        "run_scheduled_jobs",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("resume boom")),
    )
    job = ResumeJob(
        dataset="shot01",
        dataset_dir=work / "shot01",
        epochs=2,
        checkpoint_interval=1,
        gpu="auto",
        old_settings=Settings(),
        device="cuda",
    )
    app5._start_scheduled_resume([job], [0])
    kind, results = app5.queue.get(timeout=1)
    assert kind == "training_done"
    assert results[0].status == "failed"

    # begin_resume_jobs cuda branch with and without matching info
    from exocat import gpu

    for infos in ([], [gpu.GpuInfo(0, "a", 8.0)]):
        app6 = FakeApp(work)
        app6.state.gpu_infos = infos
        app6.state.device = "cuda"
        launched = []
        import exocat.ui.tui.workers as real_workers

        monkeypatch.setattr(
            real_workers.threading,
            "Thread",
            lambda target, args=(), daemon=True, launched=launched: SimpleNamespace(
                start=lambda: launched.append((target, args))
            ),
        )
        monkeypatch.setattr(real_workers, "torch_version_short", lambda: "2.16")
        monkeypatch.setattr(real_workers, "amp_label", lambda device: "fp16")
        app6.begin_resume_jobs([job])
        assert app6.state.training.gpus[0].label == "GPU 0"


def workers_module():
    import exocat.ui.tui.workers as real_workers

    return real_workers


def test_preview_state_outside_cwd_and_job_started_fallback(tmp_path, monkeypatch):
    from test_tui_workers_unit import FakeApp, make_work

    import exocat.ui.tui.workers as real_workers

    work = make_work(tmp_path)
    dataset = work / "shot01"
    dataset.mkdir()
    output = dataset / "output"
    (output / "previews_s1").mkdir(parents=True)
    (output / "previews_s1" / "a.png").write_bytes(b"png")
    (output / "contact_sheets_s1").mkdir()
    (output / "contact_sheets_s1" / "s.png").write_bytes(b"png")
    record = SimpleNamespace(suffix="s1", extra={})
    monkeypatch.setattr(
        real_workers, "newest_run_record", lambda output, name: (record, output / "r.json")
    )
    app = FakeApp(work)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    state, reason = app._preview_state_for("shot01")
    assert reason == ""
    assert state.preview_folder.startswith("/")

    block = real_workers.w.GpuProgressState(label="GPU 0", gpu_index=0, amp="fp16")
    app.state.training = real_workers.w.TrainingState(
        device="cuda",
        gpus=[block],
        datasets=[real_workers.w.TrainingDatasetRow("shot01", "queued")],
    )
    app._handle_job_started(real_workers.JobStarted(dataset="shot01", gpu=9))
    assert block.assigned == "shot01"


def test_screens_empty_state_branches_and_canvas_no_color(tmp_path):
    from exocat.ui.tui import screens

    state = app_module.AppState(work_dir=tmp_path, ascii_mode=True, no_color=True)

    class FakeApp:
        pass

    fake_app = FakeApp()
    fake_app.state = state

    def screen_instance(cls):
        class Sub(cls):
            app = fake_app

        return object.__new__(Sub)

    for cls, attr in [
        (screens.DatasetPickerScreen, "dataset_picker"),
        (screens.ResumeScreen, "resume"),
        (screens.GpuSelectScreen, "gpu_select"),
        (screens.InspectScreen, "inspect"),
        (screens.TrainingScreen, "training"),
        (screens.DoneScreen, "done"),
        (screens.PreviewsScreen, "previews"),
        (screens.LogScreen, "log_screen_state"),
    ]:
        setattr(state, attr, None)
        instance = screen_instance(cls)
        assert instance.build_lines(80, 24) == []

    canvas_screen = screen_instance(screens.CanvasScreen)
    with pytest.raises(NotImplementedError):
        canvas_screen.build_lines(80, 24)

    class FakeCanvas(screens.Canvas):
        app = fake_app

        def __init__(self):
            self.plain_lines = []
            self._renderable = None

        def refresh(self, layout=False):
            self.refreshed = layout

    canvas = FakeCanvas()
    canvas.set_lines(["line one"], muted_spans={0: [(0, 4)]})
    assert canvas.plain_lines == ["line one"]
    assert canvas.refreshed is True
