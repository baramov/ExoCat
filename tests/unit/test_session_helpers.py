"""Unit tests for training session helpers, loop control and failure paths."""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exocat.config import Settings
from exocat.errors import ConfigError, DatasetError
from exocat.events import ProgressEvent, WarningEvent
from exocat.training import session as s
from exocat.training.dist import DistContext

pytestmark = pytest.mark.unit


def test_session_scalar_and_device_helpers(monkeypatch):
    assert s.learning_rate_at(1, 0) == s.BASE_LR
    assert s.stage_for_step(0, 0, True) == (0, 1, "full resolution")
    assert s._device_kind("cuda:0") == "cuda"
    assert s._device_kind("mps") == "mps"
    assert s._device_kind("cpu") == "cpu"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    amp = s._amp_config("mps")
    assert amp["enabled"] is True and amp["dtype"] == "fp16"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True, raising=False)
    cuda = s._amp_config("cuda")
    assert cuda["dtype"] == "bf16" and cuda["dtype_torch"] == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False, raising=False)
    cuda16 = s._amp_config("cuda")
    assert cuda16["dtype"] == "fp16"
    disabled = s._amp_config("cpu")
    assert disabled["enabled"] is False and disabled["dtype"] == "fp32"


def test_memory_snapshot_cuda_mps_and_cpu(monkeypatch):
    monkeypatch.setattr(
        s.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=8_000_000_000),
    )
    monkeypatch.setattr(
        s.psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1_000_000_000)),
    )
    used, total = s.memory_snapshot(torch.device("cpu"))
    assert used == pytest.approx(1.0)
    assert total == pytest.approx(8.0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2_000_000_000)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(total_memory=4_000_000_000),
    )
    used, total = s.memory_snapshot(torch.device("cuda"))
    assert used == pytest.approx(2.0)
    assert total == pytest.approx(4.0)

    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 3_000_000_000, raising=False)
    used, _total = s.memory_snapshot(torch.device("mps"))
    assert used == pytest.approx(3.0)

    def broken():
        raise RuntimeError("no mps")

    monkeypatch.setattr(torch.mps, "driver_allocated_memory", broken, raising=False)
    used, _total = s.memory_snapshot(torch.device("mps"))
    assert used == pytest.approx(1.0)


def test_emit_skips_non_main_and_log_event_append(tmp_path, monkeypatch):
    events_out = []
    ctx = DistContext(rank=1, world_size=2, device="cpu")
    s._emit(events_out.append, tmp_path / "log.txt", ctx, WarningEvent(dataset="s", message="x"))
    assert events_out == []
    assert not (tmp_path / "log.txt").exists()

    emitted = []
    monkeypatch.setattr(s, "format_log_lines", lambda event, width=88: ["line"])
    main_ctx = DistContext(rank=0, world_size=1, device="cpu")
    s._emit(emitted.append, tmp_path / "log.txt", main_ctx, WarningEvent(dataset="s", message="x"))
    assert emitted
    assert (tmp_path / "log.txt").read_text() == "line\n"


def test_epoch_plan_with_augmentations_and_build_batch_arrays():
    scan = SimpleNamespace(
        pairs=[1, 2],
        width=20,
        height=20,
        colour_mask_in=[True, False],
        colour_mask_out=[True, False],
    )
    settings = Settings(
        crop_size=8, augmentations=True, seed=5, batch_size=1, resolution_stages=False
    )
    session = SimpleNamespace(scan=scan, settings=settings)
    plan = s._epoch_plan(session, epoch=1)
    assert set(plan) == {0, 1}
    for _x, _y, _fh, _fv, _rot, factor in plan.values():
        assert 0 <= factor < 100

    inputs = []

    class Loader:
        def load_pair(self, index, x, y, crop_size):
            inputs.append(index)
            inp = np.full((crop_size, crop_size, 2), 0.5, dtype=np.float32)
            gt = np.full((crop_size, crop_size, 2), 1.0, dtype=np.float32)
            return inp, gt

    session = SimpleNamespace(
        scan=scan,
        settings=settings,
        loader=Loader(),
    )
    plan = {0: (0, 0, True, False, True, 2.0), 1: (0, 0, False, False, False, 1.0)}
    input_tensor, target_tensor = s._build_batch_arrays(session, [0, 1], plan, divisor=2)
    assert input_tensor.shape == (2, 2, 4, 4)
    assert target_tensor.shape == (2, 2, 4, 4)
    assert set(inputs) == {0, 1}
    plain_x, plain_y = s._build_batch_arrays(session, [1], {1: plan[1]}, divisor=1)
    assert plain_x.shape == (1, 2, 8, 8)
    assert plain_y.shape == (1, 2, 8, 8)


def test_forward_normalised_distributed_uses_train_model():
    def train_model(x):
        return x * 2.0

    session = SimpleNamespace(
        ctx=DistContext(rank=1, world_size=2, device="cpu"),
        train_model=train_model,
        model=SimpleNamespace(forward_norm=lambda x: x),
    )
    out = s._forward_normalised(session, torch.ones(1), torch.tensor(3.0))
    assert out.item() == pytest.approx(6.0)
    session.ctx = DistContext(rank=0, world_size=1, device="cpu")
    session.model = SimpleNamespace(forward_norm=lambda x: x * 5.0)
    assert s._forward_normalised(session, torch.ones(1), torch.tensor(3.0)).item() == pytest.approx(
        5.0
    )


def test_disable_amp_and_ema_update(monkeypatch):
    warnings = []
    monkeypatch.setattr(s, "_emit_event", lambda session, event: warnings.append(event))
    session = SimpleNamespace(
        dataset="shot01",
        amp={"enabled": True, "dtype": "fp16", "dtype_torch": torch.float16},
        device_type="cpu",
        scaler=None,
    )
    s._disable_amp(session)
    assert session.amp["enabled"] is False
    assert session.amp["dtype"] == "fp32"
    assert session.amp["dtype_torch"] is None
    assert session.scaler is not None
    assert any(isinstance(event, WarningEvent) for event in warnings)

    model = torch.nn.Linear(2, 2)
    ema_model = torch.nn.Linear(2, 2)
    settings = Settings(ema=True)
    ema_state = {"enabled": True, "decay": 0.5, "started": False, "updates": 0}
    session = SimpleNamespace(
        ema_model=None,
        settings=settings,
        model=model,
        ema_state=ema_state,
        steps_done=0,
    )
    s._ema_update(session, 100)
    session.ema_model = ema_model
    session.steps_done = 1
    s._ema_update(session, 100)
    assert ema_state["started"] is False
    session.steps_done = 90
    before = ema_model.weight.clone()
    s._ema_update(session, 100)
    assert ema_state["started"] is True
    assert not torch.equal(ema_model.weight, before)
    assert ema_state["updates"] == 1
    s._ema_update(session, 100)
    assert ema_state["updates"] == 2
    session.settings = Settings(ema=False)
    s._ema_update(session, 100)
    assert ema_state["updates"] == 2


def test_ema_update_handles_missing_buffers():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    ema_model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    session = SimpleNamespace(
        ema_model=ema_model,
        settings=Settings(ema=True),
        model=model,
        ema_state={"enabled": True, "decay": 0.5, "started": True, "updates": 0},
        steps_done=5,
    )
    s._ema_update(session, 10)
    assert session.ema_state["updates"] == 1


def test_oom_reduce_branches(monkeypatch):
    warnings = []
    monkeypatch.setattr(s, "_emit_event", lambda session, event: warnings.append(event))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    for device_type in ("cuda", "mps", "cpu"):
        session = SimpleNamespace(
            dataset="shot01",
            device=torch.device(device_type),
            settings=Settings(batch_size=4),
            record=SimpleNamespace(settings=None),
        )
        assert s._oom_reduce(session) is True
        assert session.settings.batch_size == 2
        assert session.record.settings == session.settings
    session = SimpleNamespace(
        dataset="shot01",
        device=torch.device("cpu"),
        settings=Settings(batch_size=1),
        record=SimpleNamespace(settings=None),
    )
    assert s._oom_reduce(session) is False


def make_training_fake(monkeypatch, loss_value=None, grad_value=None):
    class ModelWrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 2, 1)
            self.register_buffer("norm_out", torch.ones(1, 2, 1, 1))

        def forward_norm(self, x):
            return self.conv(x)

    wrapper = ModelWrapper()
    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    emitted = []
    monkeypatch.setattr(s, "_emit_event", lambda session, event: emitted.append(event))
    monkeypatch.setattr(s, "memory_snapshot", lambda device: (1.0, 2.0))

    class Criterion:
        def compute_loss(self, pred, target):
            if loss_value is None:
                return (pred - target).abs().mean()
            return torch.tensor(loss_value)

    class Loader:
        def load_pair(self, index, x, y, crop_size):
            return np.zeros((crop_size, crop_size, 2), np.float32), np.ones(
                (crop_size, crop_size, 2), np.float32
            )

    scan = SimpleNamespace(
        pairs=[1, 2],
        width=8,
        height=8,
        colour_mask_in=[True, True],
        colour_mask_out=[True, True],
    )
    settings = Settings(crop_size=4, batch_size=1, resolution_stages=False, augmentations=False)
    session = SimpleNamespace(
        dataset="shot01",
        suffix="s1",
        scan=scan,
        settings=settings,
        loader=Loader(),
        device=torch.device("cpu"),
        ctx=DistContext(rank=0, world_size=1, device="cpu"),
        model=wrapper,
        train_model=wrapper,
        optimizer=optimizer,
        scaler=scaler,
        criterion=Criterion(),
        amp={"enabled": False, "dtype": "fp32", "dtype_torch": None, "device_type": "cpu"},
        device_type="cpu",
        steps_done=0,
        ema_model=None,
        ema_state={},
        step_times=[],
        target_epochs=1,
        last_metrics={"psnr": 20.0},
        stop_event=threading.Event(),
    )
    return session, emitted


def test_training_step_success_and_non_finite_errors(monkeypatch):
    session, emitted = make_training_fake(monkeypatch)
    plan = {0: (0, 0, False, False, False, 1.0), 1: (0, 0, False, False, False, 1.0)}
    result = s._training_step(session, [0], plan, total_steps=2, epoch=1)
    assert "loss" in result and "lr" in result
    assert session.steps_done == 1
    assert any(isinstance(event, ProgressEvent) for event in emitted)

    nan_session, _ = make_training_fake(monkeypatch, loss_value=float("nan"))
    with pytest.raises(DatasetError, match="training loss became non-finite"):
        s._training_step(nan_session, [0], plan, total_steps=2, epoch=1)

    grad_session, _ = make_training_fake(monkeypatch)
    monkeypatch.setattr(
        s.torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan"))
    )
    with pytest.raises(DatasetError, match="gradient became non-finite"):
        s._training_step(grad_session, [0], plan, total_steps=2, epoch=1)


def test_training_step_disables_amp_and_retries(monkeypatch):
    session, emitted = make_training_fake(monkeypatch, loss_value=float("nan"))
    session.amp = {
        "enabled": True,
        "dtype": "fp16",
        "dtype_torch": torch.float16,
        "device_type": "cpu",
    }
    session.scaler = torch.amp.GradScaler("cpu", enabled=True)
    calls = {"n": 0}

    class Criterion:
        def compute_loss(self, pred, target):
            calls["n"] += 1
            if calls["n"] == 1:
                return torch.tensor(float("nan"))
            return (pred - target).abs().mean()

    session.criterion = Criterion()
    plan = {0: (0, 0, False, False, False, 1.0), 1: (0, 0, False, False, False, 1.0)}
    result = s._training_step(session, [0], plan, total_steps=2, epoch=1)
    assert session.amp["enabled"] is False
    assert "loss" in result


def make_finish_fake(monkeypatch, world_size=1):
    events = []
    saved = []
    rows = []
    monkeypatch.setattr(s, "_emit_event", lambda session, event: events.append(event))
    monkeypatch.setattr(s, "_save_record", lambda record, path: saved.append((record, path)))
    monkeypatch.setattr(s, "append_metrics_row", lambda path, row: rows.append(row))
    monkeypatch.setattr(s, "memory_snapshot", lambda device: (1.0, 2.0))
    monkeypatch.setattr(s.checkpoint, "final_model_path", lambda output, suffix: Path("model.pt"))
    monkeypatch.setattr(
        s.dist,
        "is_main",
        lambda ctx: ctx.rank == 0,
    )
    record = SimpleNamespace(
        epochs_completed=0,
        settings=None,
        extra={},
        status="running",
    )
    metrics = {
        "loss": 0.5,
        "psnr": 30.0,
        "baseline_psnr": 20.0,
        "delta": 10.0,
        "l1": 0.4,
        "l2": 0.0,
        "dice": 0.1,
        "perceptual": 0.0,
    }
    session = SimpleNamespace(
        dataset="shot01",
        suffix="s1",
        device=torch.device("cpu"),
        record=record,
        record_path=Path("record.json"),
        metrics_path=Path("metrics.csv"),
        output_dir=Path("out"),
        settings=Settings(batch_size=1, metrics_interval=100, quality_threshold=35.0),
        ctx=DistContext(rank=0, world_size=world_size, device="cpu"),
        last_metrics={},
        metric_evaluator=SimpleNamespace(evaluate=lambda model, criterion: metrics),
        model=object(),
        criterion=object(),
        started=time.monotonic() - 2.0,
        step_times=[0.5],
        steps_done=1,
        target_epochs=2,
        epoch_stage=(1, 1, "1/4 res"),
        epoch_lr=1e-3,
        last_checkpoint_epoch=0,
        preview_suffix="s1",
        ema_model=None,
        ema_state={},
    )
    return session, events, saved, rows


def test_finish_epoch_warning_branch_and_distributed_barriers(monkeypatch):
    session, events, saved, rows = make_finish_fake(monkeypatch, world_size=2)
    barriers = []
    monkeypatch.setattr(s.dist, "barrier", lambda ctx: barriers.append(ctx))
    s._finish_epoch(session, 1, total_steps=2)
    assert barriers and len(barriers) == 2
    assert any(
        isinstance(event, WarningEvent) and "below quality threshold" in event.message
        for event in events
    )
    assert rows
    assert saved

    session2, _events2, _saved2, rows2 = make_finish_fake(monkeypatch)
    session2.target_epochs = 10
    session2.last_metrics = {
        "loss": 0.5,
        "psnr": 30.0,
        "baseline_psnr": 20.0,
        "delta": 10.0,
        "l1": 0.4,
        "l2": 0.0,
        "dice": 0.1,
        "perceptual": 0.0,
    }
    s._finish_epoch(session2, 2, total_steps=2)
    assert rows2 == []


def test_run_loop_stop_branches_and_oom_errors(monkeypatch):
    stopped_calls = []
    finished_calls = []
    monkeypatch.setattr(
        s, "_soft_stop_checkpoint", lambda session, epoch: stopped_calls.append(epoch)
    )
    monkeypatch.setattr(
        s,
        "_finish_session",
        lambda session, status, epoch, reason: (
            finished_calls.append((status, epoch, reason)) or "result"
        ),
    )
    session = SimpleNamespace(
        start_epoch=1,
        target_epochs=2,
        stop_event=threading.Event(),
        dataset="shot01",
    )
    session.stop_event.set()
    assert s._run_loop(session) == "result"
    assert stopped_calls == [0]
    assert finished_calls[-1][0] == "stopped"

    stopped_calls.clear()
    finished_calls.clear()
    session = SimpleNamespace(
        start_epoch=1,
        target_epochs=2,
        stop_event=threading.Event(),
        dataset="shot01",
    )
    monkeypatch.setattr(s, "_steps_per_epoch", lambda session: 1)
    monkeypatch.setattr(s, "_total_steps_from", lambda session, epoch, steps: 2)
    monkeypatch.setattr(s, "_epoch_plan", lambda session, epoch: {})
    monkeypatch.setattr(s, "_train_epoch", lambda session, epoch, total, plan: "stopped")
    s._run_loop(session)
    assert finished_calls[-1][0] == "stopped"

    finished_calls.clear()
    session = SimpleNamespace(
        start_epoch=1, target_epochs=1, stop_event=threading.Event(), dataset="shot01"
    )

    def oom(*args):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(s, "_train_epoch", oom)
    monkeypatch.setattr(s, "_oom_reduce", lambda session: False)
    with pytest.raises(DatasetError, match="out of memory even with batch size 1"):
        s._run_loop(session)

    def bad(*args):
        raise RuntimeError("unrelated failure")

    monkeypatch.setattr(s, "_train_epoch", bad)
    with pytest.raises(RuntimeError, match="unrelated failure"):
        s._run_loop(session)


def test_soft_stop_checkpoint_and_finish_and_fail_session_paths(monkeypatch):
    events = []
    saved = []
    monkeypatch.setattr(s, "_emit_event", lambda session, event: events.append(event))
    monkeypatch.setattr(s, "_save_record", lambda record, path: saved.append(record))
    monkeypatch.setattr(s.checkpoint, "final_model_path", lambda output, suffix: Path("model.pt"))
    monkeypatch.setattr(s.dist, "is_main", lambda ctx: ctx.rank == 0)
    record = SimpleNamespace(epochs_completed=0, settings=None, extra={}, status="running")
    session = SimpleNamespace(
        dataset="shot01",
        suffix="s1",
        record=record,
        record_path=Path("r.json"),
        output_dir=Path("out"),
        settings=Settings(),
        ctx=DistContext(rank=0, world_size=1, device="cpu"),
        last_checkpoint_epoch=0,
        last_metrics=None,
        started=time.monotonic(),
    )
    function_calls = []
    monkeypatch.setattr(
        s, "_checkpoint_and_previews", lambda session, epoch: function_calls.append(epoch)
    )
    s._soft_stop_checkpoint(session, 1)
    assert len(saved) == 1
    assert record.epochs_completed == 1
    assert function_calls == [1]

    saved.clear()
    session.ctx = DistContext(rank=1, world_size=2, device="cpu")
    s._soft_stop_checkpoint(session, 2)
    assert saved == []

    session.ctx = DistContext(rank=0, world_size=1, device="cpu")
    session.last_checkpoint_epoch = 1
    function_calls.clear()
    s._soft_stop_checkpoint(session, 1)
    assert function_calls == []

    def failing_checkpoint(session, epoch):
        raise ConfigError("checkpoint failed")

    monkeypatch.setattr(s, "_checkpoint_and_previews", failing_checkpoint)
    session.last_checkpoint_epoch = -1
    s._soft_stop_checkpoint(session, 3)
    assert any("checkpoint failed" in getattr(event, "message", "") for event in events)

    events.clear()
    result = s._finish_session(session, "stopped", 4, "stopped by user")
    assert result.status == "stopped"
    assert result.message == "stopped by user"
    result_done = s._finish_session(session, "completed", 5, "")
    assert result_done.status == "done"

    session.ctx = DistContext(rank=1, world_size=2, device="cpu")
    events.clear()
    result_worker = s._finish_session(session, "completed", 6, "")
    assert result_worker.status == "done"
    assert events == []

    error = ConfigError("failure", hint="hint")
    result_fail = s._fail_session(session, error)
    assert result_fail.status == "failed"
    assert events == []
    session.ctx = DistContext(rank=0, world_size=1, device="cpu")
    result_fail2 = s._fail_session(session, error)
    assert result_fail2.error is error
    assert events
