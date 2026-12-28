import argparse
import io
import json
import threading
from pathlib import Path

import pytest

from exocat import cli, gpu
from exocat.config import RunRecord, Settings
from exocat.data import shots
from exocat.training import auto, loop
from exocat.training.loop import TrainResult
from exocat.training.runner import WorkerJob
from exocat.ui.plain import PlainReporter

pytestmark = pytest.mark.unit


def write_resume_fixture(
    root: Path,
    name: str,
    *,
    epoch: int = 1,
    settings: Settings | None = None,
    checkpoint: bool = True,
) -> Path:
    dataset = root / "_work" / name
    output = dataset / "output"
    output.mkdir(parents=True, exist_ok=True)
    suffix = "20260101_000000"
    record = RunRecord.create(
        dataset=name,
        suffix=suffix,
        settings=settings or Settings(epochs=5, checkpoint_interval=2),
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B", "A"],
        norm_in={"R": 1.0, "G": 1.0, "B": 1.0},
        norm_out={"R": 1.0, "G": 1.0, "B": 1.0, "A": 1.0},
        versions={"exocat": "1.0.0"},
        device="cpu",
        view_transform="symlog_srgb",
    )
    record.status = "completed"
    record.epochs_completed = epoch
    record.save(output / f"{name}_{suffix}.json")
    if checkpoint:
        stem = f"checkpoint_epoch_{epoch:05d}_{suffix}"
        (output / f"{stem}.json").write_text(json.dumps({"epoch": epoch}), encoding="utf-8")
        (output / f"{stem}.safetensors").write_bytes(b"")
    return dataset


def resume_args(**overrides):
    values = {
        "dataset": None,
        "resume_all": True,
        "epochs": None,
        "checkpoint_interval": None,
        "gpu": None,
        "rebuild_cache": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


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
        {"crop_size": 0},
        reporter,
        rebuild_cache=False,
    )
    assert results["shot01"].status == "failed"
    assert jobs == []


def test_prepare_train_jobs_disables_missing_perceptual_weights_with_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shot = tmp_path / "_work" / "shot01"
    (shot / "input").mkdir(parents=True)
    reporter, stream = reporter_buffer()
    results, jobs = cli._prepare_train_jobs(
        [shot],
        {"perceptual_loss": True},
        reporter,
        rebuild_cache=False,
    )
    assert results == {}
    assert len(jobs) == 1
    assert jobs[0].settings is not None
    assert jobs[0].settings.perceptual_loss is False
    assert "perceptual loss disabled" in stream.getvalue()
    assert "vgg16-397923af.pth" in stream.getvalue()


def test_prepare_train_jobs_keeps_perceptual_loss_when_vgg_weights_exist(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shot = tmp_path / "_work" / "shot01"
    (shot / "input").mkdir(parents=True)
    (tmp_path / "vgg").mkdir()
    (tmp_path / "vgg" / "vgg16-397923af.pth").write_bytes(b"")
    reporter, stream = reporter_buffer()
    results, jobs = cli._prepare_train_jobs(
        [shot],
        {"perceptual_loss": True},
        reporter,
        rebuild_cache=False,
    )
    assert results == {}
    assert len(jobs) == 1
    assert jobs[0].settings is not None
    assert jobs[0].settings.perceptual_loss is True
    assert "perceptual loss disabled" not in stream.getvalue()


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


def test_prepare_resume_all_jobs_uses_record_defaults_and_skips_unavailable(tmp_path):
    write_resume_fixture(
        tmp_path, "shot01", epoch=5, settings=Settings(epochs=5, checkpoint_interval=2)
    )
    (tmp_path / "_work" / "shot02").mkdir(parents=True)
    write_resume_fixture(tmp_path, "shot03", epoch=1, checkpoint=False)
    reporter, stream = reporter_buffer()
    work_dir = tmp_path / "_work"
    results, jobs = cli._prepare_resume_all_jobs(
        resume_args(),
        shots.list_datasets(work_dir),
        reporter,
    )
    assert results["shot02"].status == "skipped"
    assert results["shot02"].message == "no run record"
    assert results["shot03"].status == "skipped"
    assert results["shot03"].message == "no checkpoint"
    assert "no run record" in stream.getvalue()
    assert "no checkpoint" in stream.getvalue()
    assert [job.dataset for job in jobs] == ["shot01"]
    job = jobs[0]
    assert job.mode == "resume"
    assert job.resume_epochs == 6
    assert job.resume_interval == 2
    assert job.resume_gpu == "auto"


def test_prepare_resume_all_jobs_applies_overrides_and_reports_invalid_epochs(tmp_path):
    write_resume_fixture(
        tmp_path, "shot01", epoch=5, settings=Settings(epochs=5, checkpoint_interval=2)
    )
    write_resume_fixture(
        tmp_path, "shot02", epoch=2, settings=Settings(epochs=4, checkpoint_interval=1)
    )
    reporter, stream = reporter_buffer()
    work_dir = tmp_path / "_work"
    results, jobs = cli._prepare_resume_all_jobs(
        resume_args(epochs=2),
        shots.list_datasets(work_dir),
        reporter,
    )
    assert results["shot01"].status == "failed"
    assert "larger than the current epoch" in results["shot01"].message
    assert results["shot02"].status == "failed"
    assert "larger than the current epoch" in stream.getvalue()
    assert jobs == []
    results, jobs = cli._prepare_resume_all_jobs(
        resume_args(epochs=20, checkpoint_interval=3, gpu="0"),
        shots.list_datasets(work_dir),
        reporter,
    )
    assert "shot01" not in results and "shot02" not in results
    assert [
        (job.dataset, job.resume_epochs, job.resume_interval, job.resume_gpu) for job in jobs
    ] == [
        ("shot01", 20, 3, 0),
        ("shot02", 20, 3, 0),
    ]


def test_resume_all_cli_runs_sequential_jobs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write_resume_fixture(tmp_path, "shot01", epoch=1)
    write_resume_fixture(tmp_path, "shot02", epoch=1)
    monkeypatch.setattr(cli.gpu, "detect_cuda_gpus", lambda: [])
    calls = []

    def fake_resume_dataset(dataset, dataset_dir, **kwargs):
        calls.append((dataset, kwargs))
        return TrainResult(dataset=dataset, status="done", epochs_completed=2)

    monkeypatch.setattr(cli, "resume_dataset", fake_resume_dataset)
    code = cli.main(
        ["resume", "--all", "--epochs", "2", "--checkpoint-interval", "1", "--gpu", "0"]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert [dataset for dataset, _kwargs in calls] == ["shot01", "shot02"]
    assert all(kwargs["epochs"] == 2 for _dataset, kwargs in calls)
    assert all(kwargs["checkpoint_interval"] == 1 for _dataset, kwargs in calls)
    assert all(kwargs["gpu"] == 0 for _dataset, kwargs in calls)
    assert "summary   2 done, 0 failed, 0 skipped, 0 stopped" in out


def test_resume_cli_rejects_all_with_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = cli.main(["resume", "shot01", "--all"])
    out = capsys.readouterr().out
    assert code == 1
    assert "use either" in out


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
