import io
import threading
from pathlib import Path

import pytest

from exocat import cli, gpu
from exocat.config import Settings
from exocat.training import auto, loop
from exocat.training.loop import TrainResult
from exocat.training.runner import WorkerJob
from exocat.ui.plain import PlainReporter

pytestmark = pytest.mark.unit


def reporter_buffer():
    stream = io.StringIO()
    return PlainReporter(stream, width=120), stream


def test_prepare_train_jobs_skips_empty_and_invalid_datasets(tmp_path):
    empty = tmp_path / "_work" / "empty"
    empty.mkdir(parents=True)
    shot = tmp_path / "_work" / "shot01"
    (shot / "input").mkdir(parents=True)
    reporter, _stream = reporter_buffer()
    results, jobs = cli._prepare_train_jobs(
        [empty, shot],
        {},
        reporter,
        rebuild_cache=False,
    )
    assert results["empty"].status == "skipped"
    assert [job.dataset for job in jobs] == ["shot01"]
    assert jobs[0].settings is not None
    results, jobs = cli._prepare_train_jobs(
        [empty, shot],
        {"perceptual_loss": True},
        reporter,
        rebuild_cache=False,
    )
    assert results["shot01"].status == "failed"
    assert jobs == []


def test_sequential_jobs_clear_pending_after_stop(monkeypatch):
    reporter, stream = reporter_buffer()
    stop_event = threading.Event()
    calls = []

    def fake_train_dataset(dataset, dataset_dir, settings, **kwargs):
        calls.append(dataset)
        if dataset == "a":
            stop_event.set()
            return TrainResult(dataset=dataset, status="stopped", message="stopped by user")
        raise AssertionError("second job should not start after stop")

    monkeypatch.setattr(cli, "train_dataset", fake_train_dataset)
    jobs = [
        WorkerJob("a", Path("/tmp/a"), settings=Settings(device="cpu")),
        WorkerJob("b", Path("/tmp/b"), settings=Settings(device="cpu")),
    ]
    results = cli._run_sequential_jobs(jobs, reporter, stop_event)
    assert calls == ["a"]
    assert results["a"].status == "stopped"
    assert results["b"].status == "skipped"
    assert results["b"].message == "not started (stopped)"
    assert "b: skipped: not started (stopped)" in stream.getvalue()


def test_train_cli_uses_scheduler_on_multi_gpu(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "_work" / "shot01" / "input").mkdir(parents=True)
    monkeypatch.setattr(
        cli.gpu,
        "detect_cuda_gpus",
        lambda: [gpu.GpuInfo(0, "GPU 0", 24.0), gpu.GpuInfo(1, "GPU 1", 24.0)],
    )
    monkeypatch.setattr(auto, "resolve_device", lambda device: "cuda")
    captured = {}

    def fake_scheduled(jobs, enabled_gpus, **kwargs):
        captured["jobs"] = jobs
        captured["enabled"] = enabled_gpus
        captured["kwargs"] = kwargs
        return [TrainResult(dataset=job.dataset, status="done") for job in jobs]

    monkeypatch.setattr(cli, "run_scheduled_jobs", fake_scheduled)
    code = cli.main(
        [
            "train",
            "--only",
            "shot01",
            "--device",
            "cuda",
            "--gpu",
            "1",
            "--epochs",
            "1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert captured["enabled"] == [0, 1]
    assert [job.dataset for job in captured["jobs"]] == ["shot01"]
    assert captured["jobs"][0].gpu_preference == 1
    assert "summary   1 done, 0 failed, 0 skipped, 0 stopped" in out


def test_train_cli_keeps_sequential_path_for_torchrun(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "_work" / "shot01" / "input").mkdir(parents=True)
    monkeypatch.setattr(
        cli.gpu,
        "detect_cuda_gpus",
        lambda: [gpu.GpuInfo(0, "GPU 0", 24.0), gpu.GpuInfo(1, "GPU 1", 24.0)],
    )
    monkeypatch.setattr(cli.dist, "is_torchrun_env", lambda env=None: True)
    monkeypatch.setattr(
        cli,
        "run_scheduled_jobs",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("scheduler used")),
    )
    called = []

    def fake_train_dataset(dataset, dataset_dir, settings, **kwargs):
        called.append(dataset)
        return TrainResult(dataset=dataset, status="done")

    monkeypatch.setattr(cli, "train_dataset", fake_train_dataset)
    code = cli.main(["train", "--only", "shot01", "--device", "cpu", "--epochs", "1"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert called == ["shot01"]


def test_train_dataset_rejects_disabled_gpu_before_creating_outputs(tmp_path, monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    work = tmp_path / "_work"
    dataset = work / "shot01"
    dataset.mkdir(parents=True)
    (work / ".exocat.json").write_text('{"enabled_gpus": [0]}', encoding="utf-8")
    monkeypatch.setattr(
        gpu,
        "detect_cuda_gpus",
        lambda: [gpu.GpuInfo(0, "GPU 0", 24.0), gpu.GpuInfo(1, "GPU 1", 24.0)],
    )
    monkeypatch.setattr(loop, "resolve_device", lambda device: "cuda")
    events = []
    result = loop.train_dataset(
        "shot01",
        dataset,
        Settings(device="cuda", gpu=1),
        emit=events.append,
    )
    assert result.status == "failed"
    assert result.error is not None
    assert "disabled or unavailable" in result.error.message
    assert not (dataset / "output").exists()
