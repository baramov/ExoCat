"""Unit tests for loop orchestration branches and failure handling."""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from exocat import gpu as gpu_config
from exocat.config import RunRecord, Settings
from exocat.errors import ConfigError, DataError, DatasetError
from exocat.models.wrapper import ModelSpec
from exocat.training import loop
from exocat.training.dist import DistContext
from exocat.training.preview import ViewTransform

pytestmark = pytest.mark.unit


def test_setup_cache_distributed_main_and_worker_and_bytes_error(tmp_path, monkeypatch):
    scan = SimpleNamespace(pairs=[], test_files=[])
    ctx = DistContext(rank=1, world_size=2, device="cpu")
    barriers = []
    monkeypatch.setattr(loop.dist, "barrier", lambda ctx: barriers.append(ctx))
    loader, logs = loop._setup_cache(
        dataset="shot01",
        dataset_dir=tmp_path,
        settings=Settings(cache=True),
        scan=scan,
        rebuild_cache=False,
        ctx=ctx,
    )
    assert barriers == [ctx]
    assert logs == []
    assert loader.cache is not None

    barriers.clear()
    monkeypatch.setattr(loop, "estimate_cache_bytes", lambda files: 123)
    ctx_main = DistContext(rank=0, world_size=2, device="cpu")
    loader, logs = loop._setup_cache(
        dataset="shot01",
        dataset_dir=tmp_path,
        settings=Settings(cache=True),
        scan=scan,
        rebuild_cache=False,
        ctx=ctx_main,
    )
    assert barriers == [ctx_main]
    assert any("0.00 GB required" in line for line in logs)
    assert loader.cache is not None

    def failing_estimate(files):
        raise DataError("cannot stat")

    monkeypatch.setattr(loop, "estimate_cache_bytes", failing_estimate)
    with pytest.raises(DatasetError, match="cannot stat"):
        loop._setup_cache(
            dataset="shot01",
            dataset_dir=tmp_path,
            settings=Settings(cache=True),
            scan=scan,
            rebuild_cache=False,
            ctx=DistContext(rank=0, world_size=1, device="cpu"),
        )


def test_build_criterion_with_perceptual_loss(monkeypatch):
    created = {}

    class FakePerceptual:
        def __init__(self, path, device):
            created["path"] = path
            created["device"] = device

    monkeypatch.setattr(loop.vgg, "resolve_weights_path", lambda settings: Path("vgg/weights.pth"))
    monkeypatch.setattr(loop, "PerceptualLoss", FakePerceptual)
    scan = SimpleNamespace(matte_mask_out=[False], colour_mask_out=[True])
    criterion = loop._build_criterion(
        Settings(perceptual_loss=True, loss_domain="linear", symlog_b=0.2),
        scan,
        "cpu",
    )
    assert isinstance(criterion.perceptual, FakePerceptual)
    assert created == {"path": "vgg/weights.pth", "device": "cpu"}


def test_build_session_builds_missing_model_and_optimizer(tmp_path, monkeypatch):
    class TinyModel(torch.nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.linear = torch.nn.Linear(cin, cout)

        def forward(self, x):
            return x

    spec = ModelSpec("S", 2, 2, [1.0, 1.0], [1.0, 1.0], False, [])
    monkeypatch.setattr(ModelSpec, "build", lambda self: TinyModel(2, 2))
    scan = SimpleNamespace(
        pairs=[1, 2],
        width=16,
        height=16,
        channels_in=["R", "G"],
        channels_out=["R", "G"],
        norm_in={"R": 1.0, "G": 1.0},
        norm_out={"R": 1.0, "G": 1.0},
        matte_mask_out=[False, False],
        colour_mask_out=[True, True],
    )
    monkeypatch.setattr(loop, "_setup_cache", lambda **kwargs: (SimpleNamespace(), ["cache log"]))
    monkeypatch.setattr(loop, "MetricEvaluator", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(loop, "choose_metric_crops", lambda *a, **k: [])
    record = SimpleNamespace(suffix="s1")
    session = loop._build_session(
        dataset="shot01",
        dataset_dir=tmp_path,
        settings=Settings(model_size="S", batch_size=1, epochs=1, perceptual_loss=False),
        scan=scan,
        record=record,
        record_path=tmp_path / "r.json",
        log_path=tmp_path / "train.log",
        metrics_path=tmp_path / "metrics.csv",
        ctx=DistContext(rank=0, world_size=1, device="cpu"),
        emit=lambda event: None,
        stop_event=threading.Event(),
        rebuild_cache=False,
        start_epoch=1,
        steps_done=0,
        model=None,
        ema_model=None,
        optimizer=None,
        scaler=None,
        amp={"enabled": False, "dtype": "fp32", "device_type": "cpu"},
        ema_state={},
        spec=spec,
        view=ViewTransform(kind="symlog_srgb"),
        started=1.0,
    )
    assert isinstance(session.model, TinyModel)
    assert isinstance(session.optimizer, torch.optim.AdamW)
    assert session.scaler is not None
    assert session.startup_logs == ["cache log"]


def test_scan_dataset_coordinated_main_and_worker(monkeypatch):
    calls = []
    barriers = []

    def fake_scan(dataset, dataset_dir, settings, prepare):
        calls.append(prepare)
        return SimpleNamespace(prepare=prepare)

    monkeypatch.setattr(loop.DatasetScan, "scan", staticmethod(fake_scan))
    monkeypatch.setattr(loop.dist, "barrier", lambda ctx: barriers.append(ctx))
    monkeypatch.setattr(loop.dist, "is_main", lambda ctx: ctx.rank == 0)
    settings = Settings()
    main_ctx = DistContext(rank=0, world_size=2, device="cpu")
    scan = loop._scan_dataset_coordinated("d", Path("/tmp/d"), settings, main_ctx)
    assert scan.prepare is True
    assert barriers == [main_ctx]
    barriers.clear()
    calls.clear()
    worker_ctx = DistContext(rank=1, world_size=2, device="cpu")
    scan = loop._scan_dataset_coordinated("d", Path("/tmp/d"), settings, worker_ctx)
    assert scan.prepare is False
    assert barriers == [worker_ctx]
    calls.clear()
    barriers.clear()
    single = loop._scan_dataset_coordinated(
        "d", Path("/tmp/d"), settings, DistContext(rank=0, world_size=1, device="cpu")
    )
    assert single.prepare is True
    assert barriers == []


def test_check_gpu_selection_branches(tmp_path, monkeypatch):
    loop._check_gpu_selection(tmp_path, "cpu", 1, None)
    loop._check_gpu_selection(tmp_path, "cuda", 1, 0)
    monkeypatch.setattr(loop.dist, "is_torchrun_env", lambda: True)
    loop._check_gpu_selection(tmp_path, "cuda", 1, None)
    monkeypatch.setattr(loop.dist, "is_torchrun_env", lambda: False)

    monkeypatch.setattr(gpu_config, "detect_cuda_gpus", lambda: [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(gpu_config, "load_enabled_gpus", lambda work_dir, ids: [0, 1])
    captured = {}

    def bad_preference(kind, pref, enabled):
        captured["args"] = (kind, pref, enabled)
        return "GPU disabled"

    monkeypatch.setattr(loop, "check_gpu_preference", bad_preference)
    with pytest.raises(ConfigError, match="GPU disabled") as info:
        loop._check_gpu_selection(tmp_path, "cuda", 0, None)
    assert captured["args"] == ("cuda", 0, [0, 1])
    assert info.value.hint is not None

    def broken_available():
        raise RuntimeError("driver error")

    monkeypatch.setattr(torch.cuda, "is_available", broken_available)
    monkeypatch.setattr(gpu_config, "load_enabled_gpus", lambda work_dir, ids: list(ids))
    monkeypatch.setattr(loop, "check_gpu_preference", lambda kind, pref, enabled: None)
    loop._check_gpu_selection(tmp_path, "cuda", 0, None)


def test_run_created_session_converts_exceptions(tmp_path, monkeypatch):
    failures = []
    cleaned = []
    session = SimpleNamespace(
        ctx=DistContext(rank=0, world_size=1, device="cpu"),
        startup_logs=[],
        dataset="shot01",
    )
    monkeypatch.setattr(loop, "_emit_initial_events", lambda *a, **k: None)
    monkeypatch.setattr(loop, "_log", lambda *a, **k: None)
    monkeypatch.setattr(loop.dist, "cleanup", lambda ctx: cleaned.append(ctx))

    def fail_session(session_arg, exc):
        failures.append(exc)
        return "failed"

    monkeypatch.setattr(loop, "_fail_session", fail_session)

    def raise_config(*args):
        raise ConfigError("bad train")

    monkeypatch.setattr(loop, "_run_loop", raise_config)
    assert loop._run_created_session(session, warnings=[], moved=0) == "failed"
    assert isinstance(failures[-1], ConfigError)
    assert cleaned

    def raise_unexpected(*args):
        raise RuntimeError("surprise")

    monkeypatch.setattr(loop, "_run_loop", raise_unexpected)
    assert loop._run_created_session(session, warnings=[], moved=0) == "failed"
    assert isinstance(failures[-1], DatasetError)
    assert "surprise" in failures[-1].message


def test_fail_after_record_main_and_worker(tmp_path, monkeypatch):
    events = []
    saved = []
    cleaned = []
    monkeypatch.setattr(loop.dist, "cleanup", lambda ctx: cleaned.append(ctx))
    record = SimpleNamespace(status="running", extra={}, save=lambda path: saved.append(path))
    monkeypatch.setattr(loop.dist, "is_main", lambda ctx: True)
    result = loop._fail_after_record(
        "shot01",
        record,
        tmp_path / "record.json",
        ConfigError("boom", hint="fix"),
        events.append,
        DistContext(rank=0, world_size=1, device="cpu"),
    )
    assert result.status == "failed"
    assert record.status == "failed"
    assert record.extra["error"] == {"message": "boom", "hint": "fix"}
    assert saved
    assert len(events) == 2
    assert cleaned

    saved.clear()
    events.clear()
    monkeypatch.setattr(loop.dist, "is_main", lambda ctx: False)
    loop._fail_after_record(
        "shot01",
        record,
        tmp_path / "record.json",
        ConfigError("boom"),
        events.append,
        DistContext(rank=1, world_size=2, device="cpu"),
    )
    assert saved == []
    assert events == []


def test_train_dataset_auto_probe_and_build_failure(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "_work" / "shot01"
    dataset_dir.mkdir(parents=True)
    scan = SimpleNamespace(
        pairs=[1, 2],
        width=16,
        height=16,
        warnings=[],
        moved_count=0,
        channels_in=["R"],
        channels_out=["G"],
        norm_in={"R": 1.0},
        norm_out={"G": 1.0},
        residual=False,
        residual_map=[],
        matte_mask_out=[False],
        colour_mask_out=[True],
    )
    ctx = DistContext(rank=0, world_size=1, device="cpu")
    settings = Settings(model_size="auto", batch_size="auto", device="cpu")
    monkeypatch.setattr(loop.vgg, "apply_perceptual_fallback", lambda value: (value, None))
    monkeypatch.setattr(loop, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(loop, "_check_gpu_selection", lambda *a, **k: None)
    monkeypatch.setattr(loop.dist, "init_distributed", lambda *a, **k: ctx)
    monkeypatch.setattr(loop.dist, "is_main", lambda context: True)
    monkeypatch.setattr(loop, "_scan_dataset_coordinated", lambda *a, **k: scan)
    monkeypatch.setattr(
        loop,
        "resolve_auto",
        lambda *a, **k: SimpleNamespace(model_size="S", batch_size=1, probe={"mode": "auto"}),
    )
    monkeypatch.setattr(loop, "save_dataset_settings", lambda *a, **k: None)
    monkeypatch.setattr(loop, "detect_view_transform", lambda: ViewTransform(kind="symlog_srgb"))
    monkeypatch.setattr(loop, "_amp_config", lambda device: {"enabled": False})
    monkeypatch.setattr(loop.checkpoint, "collect_versions", lambda: {"exocat": "1.0.0"})
    monkeypatch.setattr(
        loop,
        "_build_model_spec",
        lambda effective, scan_arg: (_ for _ in ()).throw(ConfigError("build failed")),
    )
    emitted = []
    result = loop.train_dataset("shot01", dataset_dir, settings, emit=emitted.append)
    assert result.status == "failed"
    assert "build failed" in result.message
    assert any("build failed" in getattr(event, "message", "") for event in emitted)
    records = list((dataset_dir / "output").glob("shot01_*.json"))
    assert records
    saved = RunRecord.load(records[-1])
    assert saved.status == "failed"
    assert saved.extra["probe"] == {"mode": "auto"}


def test_resume_dataset_early_failures_and_channel_change(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "_work" / "shot01"
    dataset_dir.mkdir(parents=True)
    events = []

    result = loop.resume_dataset("shot01", dataset_dir, emit=events.append)
    assert result.status == "failed"
    assert "no run record found" in result.message

    record = SimpleNamespace(
        suffix="s1",
        settings=Settings(epochs=5, checkpoint_interval=2, gpu="auto", device="cpu"),
        device="cpu",
        channels_in=["R"],
        channels_out=["G"],
        norm_in={"R": 1.0},
        norm_out={"G": 1.0},
    )
    monkeypatch.setattr(
        loop, "newest_run_record", lambda output, name: (record, output / "record.json")
    )
    events.clear()
    result = loop.resume_dataset("shot01", dataset_dir, emit=events.append)
    assert result.status == "failed"
    assert "no checkpoint found" in result.message

    pair = (tmp_path / "checkpoint.json", tmp_path / "weights.safetensors")
    monkeypatch.setattr(loop.checkpoint, "latest_checkpoint", lambda output, suffix: pair)

    def failing_resolve(device):
        raise ConfigError("bad device")

    monkeypatch.setattr(loop, "resolve_device", failing_resolve)
    events.clear()
    result = loop.resume_dataset("shot01", dataset_dir, emit=events.append)
    assert result.status == "failed"
    assert "bad device" in result.message

    monkeypatch.setattr(loop, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(loop, "_check_gpu_selection", lambda *a, **k: None)
    monkeypatch.setattr(loop.dist, "init_distributed", lambda *a, **k: DistContext())
    monkeypatch.setattr(
        loop.checkpoint,
        "restore_checkpoint",
        lambda path, device: SimpleNamespace(epoch=1, step=2, metadata={}, ema_state={}),
    )
    scan = SimpleNamespace(channels_in=["B"], channels_out=["G"])
    monkeypatch.setattr(loop, "_scan_dataset_coordinated", lambda *a, **k: scan)
    events.clear()
    result = loop.resume_dataset("shot01", dataset_dir, emit=events.append)
    assert result.status == "failed"
    assert "dataset channels changed" in result.message
