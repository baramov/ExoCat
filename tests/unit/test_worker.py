import io
import json
import signal
import threading
from pathlib import Path

import pytest
import torch

from exocat.config import Settings
from exocat.errors import ExoCatError
from exocat.events import LogEvent
from exocat.training import worker
from exocat.training.session import TrainResult

pytestmark = pytest.mark.unit


def make_result(**overrides) -> TrainResult:
    values = {
        "dataset": "shot01",
        "status": "done",
        "run_suffix": "run_01",
        "run_record": Path("_work/shot01/output/run.json"),
        "final_model": Path("_work/shot01/output/model_epoch_00001_run_01.pt"),
        "epochs_completed": 3,
        "elapsed": 1.5,
        "metrics": {"loss": 0.25, "psnr": 30.0},
        "error": None,
        "message": "ok",
    }
    values.update(overrides)
    return TrainResult(**values)


def test_result_roundtrip_preserves_fields_paths_metrics_and_error():
    error = ExoCatError("boom", hint="fix it")
    result = make_result(error=error)
    payload = worker.result_to_dict(result)
    restored = worker.result_from_dict(payload)
    assert restored.dataset == "shot01"
    assert restored.status == "done"
    assert restored.run_suffix == "run_01"
    assert restored.run_record == Path("_work/shot01/output/run.json")
    assert restored.final_model == Path("_work/shot01/output/model_epoch_00001_run_01.pt")
    assert restored.epochs_completed == 3
    assert restored.elapsed == pytest.approx(1.5)
    assert restored.metrics == {"loss": 0.25, "psnr": 30.0}
    assert restored.error is not None
    assert restored.error.message == "boom"
    assert restored.error.hint == "fix it"
    assert restored.message == "ok"


def test_result_from_dict_handles_missing_fields_and_non_dict_values():
    restored = worker.result_from_dict(
        {
            "dataset": "shot02",
            "metrics": [1, 2],
            "error": "plain string",
            "run_record": None,
            "final_model": "",
        }
    )
    assert restored.dataset == "shot02"
    assert restored.status == "failed"
    assert restored.run_suffix is None
    assert restored.run_record is None
    assert restored.final_model is None
    assert restored.epochs_completed == 0
    assert restored.elapsed == 0.0
    assert restored.metrics is None
    assert restored.error is None
    assert restored.message == ""


def test_result_to_dict_serialises_missing_error_and_metrics():
    payload = worker.result_to_dict(
        make_result(final_model=None, run_record=None, metrics=None, error=None)
    )
    assert payload["run_record"] is None
    assert payload["final_model"] is None
    assert payload["metrics"] is None
    assert payload["error"] is None


def test_encode_event_wraps_event_dict_as_json_line():
    line = worker.encode_event(LogEvent(tag="train", message="hello"))
    data = json.loads(line)
    assert data["kind"] == "event"
    assert data["event"]["message"] == "hello"
    assert data["event"]["type"] == "log"


def test_watch_stop_stdin_sets_event_only_for_stop_words(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("progress\n  STOP \n"))
    stop_event = threading.Event()
    worker._watch_stop_stdin(stop_event)
    assert stop_event.is_set()
    monkeypatch.setattr("sys.stdin", io.StringIO("wait\n"))
    quiet = threading.Event()
    worker._watch_stop_stdin(quiet)
    assert not quiet.is_set()


def test_watch_stop_stdin_swallows_read_errors(monkeypatch):
    class Broken:
        def __iter__(self):
            raise OSError("closed")

    monkeypatch.setattr("sys.stdin", Broken())
    stop_event = threading.Event()
    worker._watch_stop_stdin(stop_event)
    assert not stop_event.is_set()


def test_install_stop_signals_registers_handler_that_sets_event(monkeypatch):
    registered = {}
    monkeypatch.setattr(signal, "signal", lambda sig, handler: registered.setdefault(sig, handler))
    stop_event = threading.Event()
    worker._install_stop_signals(stop_event)
    assert signal.SIGINT in registered
    assert signal.SIGTERM in registered
    registered[signal.SIGINT](signal.SIGINT, None)
    assert stop_event.is_set()


def test_run_worker_training_mode_emits_events_and_result(monkeypatch):
    captured = {}

    def fake_train(dataset, dataset_dir, settings, **kwargs):
        captured["dataset"] = dataset
        captured["dataset_dir"] = dataset_dir
        captured["settings"] = settings
        captured["kwargs"] = kwargs
        kwargs["emit"](LogEvent(tag="train", message="step"))
        return make_result(dataset=dataset)

    monkeypatch.setattr("exocat.training.loop.train_dataset", fake_train)
    monkeypatch.delenv("EXOCAT_WORKER_THREADS", raising=False)
    protocol = io.StringIO()
    code = worker._run_worker(
        {
            "dataset": "shot01",
            "dataset_dir": "/tmp/shot01",
            "settings": {"epochs": 5},
            "mode": "train",
            "rebuild_cache": True,
            "physical_gpu": 1,
        },
        protocol,
    )
    assert code == 0
    assert captured["dataset"] == "shot01"
    assert captured["dataset_dir"] == Path("/tmp/shot01")
    assert captured["settings"].epochs == 5
    assert captured["kwargs"]["rebuild_cache"] is True
    assert captured["kwargs"]["physical_gpu"] == 1
    lines = [json.loads(line) for line in protocol.getvalue().splitlines()]
    assert lines[0]["kind"] == "event"
    assert lines[0]["event"]["message"] == "step"
    assert lines[1]["kind"] == "result"
    assert lines[1]["result"]["status"] == "done"


def test_run_worker_resume_mode_passes_resume_options_and_sets_threads(monkeypatch):
    captured = {}
    monkeypatch.setenv("EXOCAT_WORKER_THREADS", "2")
    monkeypatch.setattr(
        "exocat.training.loop.resume_dataset",
        lambda dataset, dataset_dir, **kwargs: (
            captured.update(dataset=dataset, dataset_dir=dataset_dir, kwargs=kwargs)
            or make_result(dataset=dataset)
        ),
    )
    protocol = io.StringIO()
    code = worker._run_worker(
        {
            "dataset": "shot01",
            "dataset_dir": "/tmp/shot01",
            "mode": "resume",
            "epochs": 10,
            "checkpoint_interval": 5,
            "gpu": 1,
            "rebuild_cache": True,
            "physical_gpu": 0,
        },
        protocol,
    )
    assert code == 0
    assert captured["kwargs"]["epochs"] == 10
    assert captured["kwargs"]["checkpoint_interval"] == 5
    assert captured["kwargs"]["gpu"] == 1
    assert captured["kwargs"]["rebuild_cache"] is True
    assert captured["kwargs"]["physical_gpu"] == 0
    assert json.loads(protocol.getvalue().splitlines()[-1])["result"]["dataset"] == "shot01"


def test_run_worker_reports_failed_training_as_error_events_and_result(monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr("exocat.training.loop.train_dataset", fail)
    monkeypatch.delenv("EXOCAT_WORKER_THREADS", raising=False)
    protocol = io.StringIO()
    code = worker._run_worker({"dataset": "shot01", "dataset_dir": "/tmp/shot01"}, protocol)
    assert code == 0
    lines = [json.loads(line) for line in protocol.getvalue().splitlines()]
    assert [line["kind"] for line in lines] == ["event", "event", "result"]
    assert lines[0]["event"]["type"] == "error_event"
    assert "kaboom" in lines[0]["event"]["message"]
    assert lines[1]["event"]["type"] == "run_finished"
    assert lines[1]["event"]["status"] == "failed"
    result = lines[2]["result"]
    assert result["status"] == "failed"
    assert result["error"]["message"] == "RuntimeError: kaboom"


def test_main_validates_arguments_and_returns_worker_exit_code(monkeypatch):
    monkeypatch.setattr("sys.stdout", io.StringIO())
    monkeypatch.setattr("sys.stderr", io.StringIO())
    assert worker.main([]) == 2
    assert "usage:" in __import__("sys").stderr.getvalue()
    assert worker.main(["{not json"]) == 2
    assert worker.main(["[1, 2]"]) == 2

    captured = {}

    def fake_run(payload, protocol_out):
        captured["payload"] = payload
        captured["out"] = protocol_out
        return 7

    monkeypatch.setattr(worker, "_run_worker", fake_run)
    code = worker.main(['{"dataset": "shot01"}'])
    assert code == 7
    assert captured["payload"] == {"dataset": "shot01"}


def test_result_from_dict_defaults_when_error_dict_lacks_fields():
    restored = worker.result_from_dict({"error": {"hint": "h"}})
    assert restored.dataset == ""
    assert restored.status == "failed"
    assert restored.message == ""
    assert restored.error is not None
    assert restored.error.message == ""
    assert restored.error.hint == "h"
    empty = worker.result_from_dict({})
    assert empty.dataset == ""
    assert empty.status == "failed"


def test_encode_message_keeps_unicode_literal():
    line = worker.encode_message({"message": "привет"})
    assert "привет" in line
    assert "\\u" not in line


def test_watch_stop_stdin_accepts_quit_and_case_insensitive(monkeypatch):
    for text in ("quit\n", "QUIT\n"):
        monkeypatch.setattr("sys.stdin", io.StringIO(text))
        event = threading.Event()
        worker._watch_stop_stdin(event)
        assert event.is_set()


def test_install_stop_signals_registers_sigbreak_and_suppresses_signal_errors(monkeypatch):
    registered = []
    monkeypatch.setattr(worker.signal, "SIGBREAK", 99, raising=False)

    def fake_signal(sig, handler):
        registered.append(sig)
        if sig == signal.SIGINT:
            raise OSError("cannot register")

    monkeypatch.setattr(worker.signal, "signal", fake_signal)
    stop_event = threading.Event()
    worker._install_stop_signals(stop_event)
    assert registered == [signal.SIGINT, signal.SIGTERM, 99]


def test_run_worker_payload_defaults_and_thread_setup(monkeypatch):
    captured = {}
    threads = []

    class FakeThread:
        def __init__(self, **kwargs):
            captured["thread"] = kwargs
            threads.append(kwargs)

        def start(self):
            captured["started"] = True

    class FakeEvent:
        def set(self):
            captured["stop_set"] = True

        def is_set(self):
            return False

    signals = []
    monkeypatch.setattr(worker, "_install_stop_signals", lambda event: signals.append(event))
    monkeypatch.setattr(worker.threading, "Event", FakeEvent)
    monkeypatch.setattr(worker.threading, "Thread", FakeThread)
    monkeypatch.setattr(worker, "_watch_stop_stdin", lambda event: None)
    monkeypatch.delenv("EXOCAT_WORKER_THREADS", raising=False)
    train_calls = []

    def fake_train(dataset, dataset_dir, settings, **kwargs):
        train_calls.append((dataset, dataset_dir, settings, kwargs))
        return make_result(dataset=dataset)

    monkeypatch.setattr("exocat.training.loop.train_dataset", fake_train)
    protocol = io.StringIO()
    assert worker._run_worker({}, protocol) == 0
    assert signals and isinstance(signals[0], FakeEvent)
    assert captured["started"] is True
    assert captured["thread"]["target"] is worker._watch_stop_stdin
    assert captured["thread"]["args"] == (signals[0],)
    assert captured["thread"]["daemon"] is True
    dataset, dataset_dir, settings, kwargs = train_calls[0]
    assert dataset == ""
    assert dataset_dir == Path(".")
    assert settings == Settings()
    assert kwargs["emit"].__name__ == "emit"
    assert kwargs["stop_event"] is signals[0]
    assert kwargs["rebuild_cache"] is False
    assert kwargs["physical_gpu"] is None
    assert json.loads(protocol.getvalue().splitlines()[-1])["result"]["dataset"] == ""


def test_run_worker_thread_env_parsing(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda count: calls.append(count))
    monkeypatch.setattr(worker, "_install_stop_signals", lambda event: None)
    monkeypatch.setattr(worker, "_watch_stop_stdin", lambda event: None)
    monkeypatch.setattr("exocat.training.loop.train_dataset", lambda *a, **k: make_result())
    for value, expected in (("0", []), ("1", [1]), ("2", [2]), ("abc", []), ("", [])):
        calls.clear()
        monkeypatch.setenv("EXOCAT_WORKER_THREADS", value)
        worker._run_worker({"dataset": "shot01"}, io.StringIO())
        assert calls == expected


def test_run_worker_preserves_exocat_error_details(monkeypatch):
    monkeypatch.setattr(worker, "_install_stop_signals", lambda event: None)
    monkeypatch.setattr(worker, "_watch_stop_stdin", lambda event: None)
    monkeypatch.delenv("EXOCAT_WORKER_THREADS", raising=False)
    error = ExoCatError("custom failure", hint="do this")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr("exocat.training.loop.train_dataset", fail)
    protocol = io.StringIO()
    worker._run_worker({"dataset": "shot01", "dataset_dir": "/tmp/shot01"}, protocol)
    lines = [json.loads(line) for line in protocol.getvalue().splitlines()]
    error_event = lines[0]["event"]
    finished_event = lines[1]["event"]
    result = lines[2]["result"]
    assert error_event["type"] == "error_event"
    assert error_event["dataset"] == "shot01"
    assert error_event["message"] == "custom failure"
    assert error_event["hint"] == "do this"
    assert finished_event["type"] == "run_finished"
    assert finished_event["dataset"] == "shot01"
    assert finished_event["reason"] == "custom failure"
    assert result["dataset"] == "shot01"
    assert result["message"] == "custom failure"
    assert result["error"]["hint"] == "do this"


def test_main_sys_argv_and_exact_error_messages(monkeypatch):
    out = io.StringIO()
    err = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr("sys.stderr", err)
    monkeypatch.setattr("sys.argv", ["worker", '{"dataset": "shot01"}'])
    seen = {}

    def fake_run(payload, protocol_out):
        seen["payload"] = payload
        seen["out"] = protocol_out
        seen["stdout_after"] = __import__("sys").stdout
        return 3

    monkeypatch.setattr(worker, "_run_worker", fake_run)
    assert worker.main() == 3
    assert seen["payload"] == {"dataset": "shot01"}
    assert seen["out"] is out
    assert seen["stdout_after"] is err


@pytest.mark.parametrize(
    ("argv", "expected_error"),
    [
        ([], "usage: python -m exocat.training.worker <job-json>\n"),
        (["{bad"], None),
        (["[1]"], "worker payload must be a JSON object\n"),
    ],
)
def test_main_validation_messages_exact(monkeypatch, argv, expected_error):
    out = io.StringIO()
    err = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr("sys.stderr", err)
    assert worker.main(argv) == 2
    if expected_error is not None:
        assert err.getvalue() == expected_error
    else:
        assert err.getvalue().startswith("invalid worker payload: ")
