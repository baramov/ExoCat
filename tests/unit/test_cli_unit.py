"""Unit tests for CLI helpers, reporting, signal handling and error paths."""

import threading
from types import SimpleNamespace

import pytest

from exocat import cli
from exocat.config import Settings
from exocat.errors import ConfigError, ExternalToolError
from exocat.events import ErrorEvent, LogEvent, WarningEvent
from exocat.training.loop import TrainResult

pytestmark = pytest.mark.unit


def test_documented_device_follows_available_hardware(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert cli._documented_device() == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cli._documented_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert cli._documented_device() == "cpu"


def test_doctor_reports_export_pin_failure_and_mismatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    events = []
    monkeypatch.setattr(cli, "probe_export_env", lambda: {"torch": "2.7.1", "pin_ok": False})
    assert cli._doctor(SimpleNamespace(), events.append) == 1
    assert any("mismatch" in event.message for event in events if isinstance(event, LogEvent))

    events.clear()

    def fail_probe():
        raise ExternalToolError("no export env", hint="run setup")

    monkeypatch.setattr(cli, "probe_export_env", fail_probe)
    assert cli._doctor(SimpleNamespace(), events.append) == 1
    assert any(isinstance(event, ErrorEvent) and event.hint == "run setup" for event in events)


def test_emit_inspect_reports_every_entry_status():
    events = []
    reporter = events.append
    cli._emit_inspect([], reporter)
    assert isinstance(events[-1], WarningEvent)
    assert events[-1].message == "no datasets in _work"

    events.clear()
    entries = [
        SimpleNamespace(name="empty", status="empty", error=None, notes=[]),
        SimpleNamespace(name="bad", status="failed", error="broken", notes=["broken"]),
        SimpleNamespace(
            name="shot",
            status="ok",
            pairs=2,
            tests=1,
            width=16,
            height=8,
            dtype="float",
            channels_in=["R"],
            channels_out=["R"],
            norm_in={"R": 1.0},
            norm_out={"R": 0.5},
            ranges_in={"R": (0.0, 1.0)},
            ranges_out={},
            notes=["norm out R 0.5"],
        ),
    ]
    cli._emit_inspect(entries, reporter)
    warning_messages = [event.message for event in events if isinstance(event, WarningEvent)]
    error_messages = [event.message for event in events if isinstance(event, ErrorEvent)]
    log_messages = [event.message for event in events if isinstance(event, LogEvent)]
    assert "empty, skipped" in warning_messages
    assert "broken" in error_messages
    assert "norm out R 0.5" in warning_messages
    assert log_messages == ["in R 0..1"]


def test_parse_channel_classes_and_setting_overrides():
    assert cli._parse_channel_classes(None) == {}
    assert cli._parse_channel_classes(["A=matte", "Z=data"]) == {"A": "matte", "Z": "data"}
    with pytest.raises(ConfigError, match="NAME=CLASS"):
        cli._parse_channel_classes(["A"])
    with pytest.raises(ConfigError, match="invalid channel class"):
        cli._parse_channel_classes(["=matte"])
    with pytest.raises(ConfigError, match="invalid channel class"):
        cli._parse_channel_classes(["A=unknown"])
    args = SimpleNamespace(
        epochs=None,
        checkpoint_interval=None,
        metrics_interval=None,
        model_size=None,
        batch_size=None,
        crop_size=None,
        loss_domain=None,
        symlog_b=None,
        perceptual_loss=None,
        perceptual_weights=None,
        ema=None,
        resolution_stages=None,
        cache=None,
        augmentations=None,
        seed=None,
        device=None,
        gpu=None,
        quality_threshold=None,
        residual=None,
        channel_class=["A=matte"],
    )
    assert cli._setting_overrides(args) == {"channel_classes": {"A": "matte"}}


def test_sigint_handler_soft_stops_then_terminates_children():
    stop_event = threading.Event()
    terminated = []
    processes = [SimpleNamespace(terminate=lambda: terminated.append("a"))]
    handler = cli._sigint_handler(stop_event, processes)
    handler(2, None)
    assert stop_event.is_set()
    assert terminated == []

    def fake_exit(code):
        raise SystemExit(code)

    original = cli.os._exit
    cli.os._exit = fake_exit
    try:
        with pytest.raises(SystemExit) as info:
            handler(2, None)
        assert info.value.code == 130
        assert terminated == ["a"]
    finally:
        cli.os._exit = original


def test_summary_returns_status_codes_and_reports_reasons():
    events = []
    results = [
        TrainResult(dataset="a", status="done"),
        TrainResult(dataset="b", status="failed", message="m", error=ConfigError("bad")),
        TrainResult(dataset="c", status="skipped", message="skip reason"),
        TrainResult(dataset="d", status="stopped"),
    ]
    assert cli._summary(results, events.append) == 1
    messages = [event.message for event in events if isinstance(event, LogEvent)]
    assert "1 done, 1 failed, 1 skipped, 1 stopped" in messages
    assert "failed b: bad" in messages
    assert "skipped c: skip reason" in messages
    assert cli._summary([results[0]], events.append) == 0
    assert cli._summary([results[3]], events.append) == 130
    assert cli._summary([results[0]], events.append, forced_stopped=True) == 130


def test_train_and_resume_report_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    events = []
    assert cli._train(SimpleNamespace(only="missing"), events.append) == 1
    assert any(e.dataset == "missing" for e in events if isinstance(e, ErrorEvent))

    events.clear()
    assert cli._train(SimpleNamespace(only=None), events.append) == 0
    assert isinstance(events[-1], WarningEvent)
    assert events[-1].message == "no datasets in _work"

    events.clear()
    assert cli._resume(SimpleNamespace(resume_all=False, dataset=None), events.append) == 1
    assert "usage: resume" in events[-1].message

    events.clear()
    assert cli._resume(SimpleNamespace(resume_all=False, dataset="absent"), events.append) == 1
    assert "not found in _work" in events[-1].message

    events.clear()
    assert cli._resume(SimpleNamespace(resume_all=False, dataset="a"), events.append) == 1


def test_resume_all_without_datasets_warns(monkeypatch):
    monkeypatch.setattr(cli.shots, "list_datasets", lambda work_dir: [])
    events = []
    assert cli._resume_all(SimpleNamespace(), events.append) == 0
    assert isinstance(events[-1], WarningEvent)
    assert events[-1].message == "no datasets in _work"


def test_prepare_resume_all_handles_corrupt_checkpoint_epoch(tmp_path, monkeypatch):
    record = SimpleNamespace(
        suffix="s1",
        settings=Settings(epochs=5, checkpoint_interval=2, gpu="auto", device="cpu"),
        device="cpu",
        epochs_completed=3,
    )
    dataset_dir = tmp_path / "shot01"
    output = dataset_dir / "output"
    output.mkdir(parents=True)
    corrupt = output / "checkpoint_epoch_00003_s1.json"
    corrupt.write_text("{broken")
    monkeypatch.setattr(cli, "newest_run_record", lambda output, name: (record, output / "r.json"))
    monkeypatch.setattr(
        cli.checkpoint, "latest_checkpoint", lambda output, suffix: (corrupt, corrupt)
    )
    events = []
    args = SimpleNamespace(epochs=None, checkpoint_interval=None, gpu=None, rebuild_cache=False)
    results, jobs = cli._prepare_resume_all_jobs(args, [dataset_dir], events.append)
    assert results == {}
    assert len(jobs) == 1
    assert jobs[0].resume_epochs == 5
    assert jobs[0].resume_interval == 2
    assert jobs[0].resume_gpu == "auto"


def test_resume_all_uses_scheduler_when_multiple_gpus_available(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "shot01"
    dataset_dir.mkdir()
    job = SimpleNamespace(dataset="shot01", mode="resume")
    monkeypatch.setattr(cli.shots, "list_datasets", lambda work_dir: [dataset_dir])
    monkeypatch.setattr(cli, "_prepare_resume_all_jobs", lambda args, all_ds, reporter: ({}, [job]))
    monkeypatch.setattr(
        cli.gpu,
        "detect_cuda_gpus",
        lambda: [SimpleNamespace(index=0), SimpleNamespace(index=1)],
    )
    monkeypatch.setattr(cli.gpu, "load_enabled_gpus", lambda work_dir, ids: [0, 1])
    monkeypatch.setattr(cli.dist, "is_torchrun_env", lambda: False)
    scheduled = {}

    def fake_schedule(jobs, enabled_gpus, **kwargs):
        scheduled["jobs"] = jobs
        scheduled["enabled"] = enabled_gpus
        return [TrainResult(dataset="shot01", status="done")]

    monkeypatch.setattr(cli, "run_scheduled_jobs", fake_schedule)
    events = []
    assert cli._resume_all(SimpleNamespace(), events.append) == 0
    assert scheduled == {"jobs": [job], "enabled": [0, 1]}


def test_default_command_reports_disabled_and_non_terminal(monkeypatch):
    events = []

    class Reporter:
        def __init__(self):
            self.raw = []

        def write_raw(self, text):
            self.raw.append(text)

    reporter = Reporter()
    assert cli._default_command(SimpleNamespace(no_tui=True, json=False), reporter) == 0
    assert "interactive TUI disabled" in reporter.raw[-1]
    assert cli._default_command(SimpleNamespace(no_tui=False, json=True), reporter) == 0
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: False)
    assert cli._default_command(SimpleNamespace(no_tui=False, json=False), reporter) == 0
    assert "not a terminal" in reporter.raw[-1]
    assert events == []


def test_main_catches_exocat_errors(monkeypatch):
    events = []

    def fail(args, reporter):
        raise ConfigError("boom", hint="fix")

    monkeypatch.setattr(cli, "_doctor", fail)
    monkeypatch.setattr(cli, "_make_reporter", lambda args: events.append)
    assert cli.main(["doctor"]) == 1
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].message == "boom"
    assert events[-1].hint == "fix"
