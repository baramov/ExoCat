import json
import os
import threading
import time
from pathlib import Path

import pytest

from exocat.config import Settings
from exocat.errors import ConfigError
from exocat.events import (
    ErrorEvent,
    JobStarted,
    ProgressEvent,
    RunFinished,
    WarningEvent,
    event_from_dict,
)
from exocat.training.runner import (
    ScheduledRunner,
    WorkerJob,
    worker_environment,
    worker_thread_count,
)
from exocat.training.session import TrainResult
from exocat.training.worker import result_from_dict, result_to_dict

pytestmark = pytest.mark.unit


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met in time")


def test_worker_thread_count_scales_safely_with_host_cores():
    assert worker_thread_count(1) == 1
    assert worker_thread_count(4) == 1
    assert worker_thread_count(8) == 2
    assert worker_thread_count(16) == 4


def test_worker_environment_sets_gpu_threads_and_pythonpath():
    env = worker_environment(2, 4, base_env={"PATH": "/bin", "PYTHONPATH": "old"})
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "4"
    assert env["NUMEXPR_NUM_THREADS"] == "4"
    assert env["VECLIB_MAXIMUM_THREADS"] == "4"
    assert env["EXOCAT_WORKER_THREADS"] == "4"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PYTHONPATH"].endswith("old")
    assert env["PYTHONPATH"].split(os.pathsep)[0].endswith("src")
    unmasked = worker_environment(None, 2, base_env={"PATH": "/bin"})
    assert "CUDA_VISIBLE_DEVICES" not in unmasked


def test_worker_job_payload_train_and_resume():
    train = WorkerJob(
        dataset="shot",
        dataset_dir=Path("/tmp/_work/shot"),
        settings=Settings(epochs=3, gpu=1),
        gpu_preference=1,
        rebuild_cache=True,
    )
    payload = train.payload(1)
    assert payload["mode"] == "train"
    assert payload["physical_gpu"] == 1
    assert payload["settings"]["epochs"] == 3
    assert payload["rebuild_cache"] is True
    resume = WorkerJob(
        dataset="shot",
        dataset_dir=Path("/tmp/_work/shot"),
        mode="resume",
        resume_epochs=5,
        resume_interval=2,
        resume_gpu="auto",
        gpu_preference="auto",
    )
    resume_payload = resume.payload(0)
    assert resume_payload["mode"] == "resume"
    assert resume_payload["epochs"] == 5
    assert resume_payload["checkpoint_interval"] == 2
    assert resume_payload["gpu"] == "auto"


def test_result_dict_roundtrip():
    result = TrainResult(
        dataset="shot",
        status="done",
        run_suffix="20261227_000000",
        run_record=Path("_work/shot/output/shot.json"),
        final_model=Path("_work/shot/output/model.pt"),
        epochs_completed=4,
        elapsed=12.5,
        metrics={"psnr": 33.0},
        message="ok",
    )
    payload = json.loads(json.dumps(result_to_dict(result)))
    restored = result_from_dict(payload)
    assert restored.dataset == "shot"
    assert restored.status == "done"
    assert restored.final_model == Path("_work/shot/output/model.pt")
    assert restored.metrics == {"psnr": 33.0}
    assert restored.error is None
    failed = TrainResult(
        dataset="bad",
        status="failed",
        error=ConfigError("boom", hint="fix"),
        message="boom",
    )
    restored_failed = result_from_dict(result_to_dict(failed))
    assert restored_failed.error is not None
    assert restored_failed.error.message == "boom"
    assert restored_failed.error.hint == "fix"


def test_event_from_dict_roundtrip_keeps_gpu_and_message():
    events = [
        JobStarted(dataset="shot", gpu=1),
        ProgressEvent(
            dataset="shot",
            epoch=1,
            total_epochs=2,
            step=1,
            total_steps=2,
            loss=0.5,
            gpu=1,
        ),
        WarningEvent(dataset="shot", message="note"),
        RunFinished(dataset="shot", status="skipped", reason="not started", gpu=0),
        ErrorEvent(dataset="shot", message="bad", hint="fix"),
    ]
    for event in events:
        restored = event_from_dict(json.loads(json.dumps(event.to_dict())))
        assert restored.to_dict() == event.to_dict()
    assert event_from_dict(events[0].to_dict()).message == "shot -> cuda:1"


def test_event_from_dict_rejects_unknown_type():
    with pytest.raises(ValueError):
        event_from_dict({"type": "missing"})


class FakeHandle:
    def __init__(self, job, gpu, out_queue):
        self.job = job
        self.gpu = gpu
        self.out_queue = out_queue
        self.process = None
        self.stop_events = []

    def send_stop(self):
        self.stop_events.append(True)

    def complete(self, status="done", message=""):
        result = TrainResult(dataset=self.job.dataset, status=status, message=message)
        self.out_queue.put(
            (
                self.job.dataset,
                {"kind": "result", "result": result_to_dict(result)},
            )
        )
        self.out_queue.put((self.job.dataset, {"kind": "_exit", "code": 0}))

    def crash(self, code=7):
        self.out_queue.put((self.job.dataset, {"kind": "_exit", "code": code}))


def make_runner(jobs, gpus, spawned, *, emit_events=None, stop_event=None):
    events = [] if emit_events is None else emit_events

    def fake_spawn(job, gpu, out_queue):
        handle = FakeHandle(job, gpu, out_queue)
        spawned.append(handle)
        return handle

    runner = ScheduledRunner(
        jobs,
        gpus,
        emit=events.append,
        stop_event=stop_event,
        spawn_worker=fake_spawn,
    )
    return runner, events


def test_runner_schedules_parallel_workers_and_refills_slots():
    jobs = [
        WorkerJob("a", Path("/tmp/a")),
        WorkerJob("b", Path("/tmp/b")),
        WorkerJob("c", Path("/tmp/c")),
    ]
    spawned = []
    runner, events = make_runner(jobs, [0, 1], spawned)
    thread = threading.Thread(target=lambda: setattr(runner, "output", runner.run()))
    thread.start()
    wait_until(lambda: len(spawned) == 2)
    assert [(h.job.dataset, h.gpu) for h in spawned] == [("a", 0), ("b", 1)]
    spawned[0].complete()
    wait_until(lambda: len(spawned) == 3)
    assert (spawned[2].job.dataset, spawned[2].gpu) == ("c", 0)
    spawned[1].complete()
    spawned[2].complete()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert [result.status for result in runner.output] == ["done", "done", "done"]
    started = [event for event in events if isinstance(event, JobStarted)]
    assert [(event.dataset, event.gpu) for event in started] == [
        ("a", 0),
        ("b", 1),
        ("c", 0),
    ]


def test_runner_stop_stops_active_workers_and_clears_queue():
    jobs = [WorkerJob("a", Path("/tmp/a")), WorkerJob("b", Path("/tmp/b"))]
    stop = threading.Event()
    spawned = []
    runner, events = make_runner(jobs, [0, 1], spawned, stop_event=stop)
    output = {}
    thread = threading.Thread(target=lambda: output.setdefault("results", runner.run()))
    thread.start()
    wait_until(lambda: len(spawned) == 2)
    stop.set()
    wait_until(lambda: all(handle.stop_events for handle in spawned))
    for handle in spawned:
        handle.complete(status="stopped", message="stopped by user")
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    results = output["results"]
    assert [result.status for result in results] == ["stopped", "stopped"]


def test_runner_stop_skips_queued_jobs_and_emits_finished_events():
    jobs = [WorkerJob("a", Path("/tmp/a")), WorkerJob("b", Path("/tmp/b"))]
    stop = threading.Event()
    spawned = []
    runner, events = make_runner(jobs, [0], spawned, stop_event=stop)
    output = {}
    thread = threading.Thread(target=lambda: output.setdefault("results", runner.run()))
    thread.start()
    wait_until(lambda: len(spawned) == 1)
    stop.set()
    wait_until(lambda: spawned[0].stop_events)
    spawned[0].complete(status="stopped", message="stopped by user")
    thread.join(timeout=5.0)
    results = output["results"]
    assert [result.status for result in results] == ["stopped", "skipped"]
    assert results[1].message == "not started (stopped)"
    skipped_events = [
        event for event in events if isinstance(event, RunFinished) and event.dataset == "b"
    ]
    assert len(skipped_events) == 1 and skipped_events[0].status == "skipped"
    assert any(isinstance(event, WarningEvent) and event.dataset == "b" for event in events)


def test_runner_records_disabled_gpu_failure_without_spawning_it():
    jobs = [
        WorkerJob("a", Path("/tmp/a"), gpu_preference=2),
        WorkerJob("b", Path("/tmp/b"), gpu_preference="auto"),
    ]
    spawned = []
    runner, events = make_runner(jobs, [0, 1], spawned)
    output = {}
    thread = threading.Thread(target=lambda: output.setdefault("results", runner.run()))
    thread.start()
    wait_until(lambda: len(spawned) == 1)
    assert spawned[0].job.dataset == "b"
    spawned[0].complete()
    thread.join(timeout=5.0)
    results = output["results"]
    assert [result.status for result in results] == ["failed", "done"]
    assert "disabled or unavailable" in results[0].message
    assert any(isinstance(event, ErrorEvent) and event.dataset == "a" for event in events)


def test_runner_worker_crash_without_result_is_reported_as_failed():
    jobs = [WorkerJob("a", Path("/tmp/a")), WorkerJob("b", Path("/tmp/b"))]
    spawned = []
    runner, events = make_runner(jobs, [0], spawned)
    output = {}
    thread = threading.Thread(target=lambda: output.setdefault("results", runner.run()))
    thread.start()
    wait_until(lambda: len(spawned) == 1)
    spawned[0].crash(code=9)
    wait_until(lambda: len(spawned) == 2)
    spawned[1].complete()
    thread.join(timeout=5.0)
    results = output["results"]
    assert [result.status for result in results] == ["failed", "done"]
    assert "code 9" in results[0].message
    assert any(isinstance(event, ErrorEvent) and event.dataset == "a" for event in events)
    assert any(
        isinstance(event, RunFinished) and event.dataset == "a" and event.status == "failed"
        for event in events
    )


def test_runner_spawn_failure_marks_failed_and_releases_slot():
    jobs = [WorkerJob("a", Path("/tmp/a")), WorkerJob("b", Path("/tmp/b"))]
    spawned = []
    attempts = {"n": 0}

    def fake_spawn(job, gpu, out_queue):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OSError("exec failed")
        handle = FakeHandle(job, gpu, out_queue)
        spawned.append(handle)
        return handle

    runner = ScheduledRunner(jobs, [0], emit=lambda _event: None, spawn_worker=fake_spawn)
    output = {}
    thread = threading.Thread(target=lambda: output.setdefault("results", runner.run()))
    thread.start()
    wait_until(lambda: len(spawned) == 1)
    assert spawned[0].job.dataset == "b"
    spawned[0].complete()
    thread.join(timeout=5.0)
    results = output["results"]
    assert [result.status for result in results] == ["failed", "done"]
    assert "failed to start worker" in results[0].message


def test_runner_job_started_event_and_plain_event_serialization():
    job = WorkerJob("a", Path("/tmp/a"))
    spawned = []
    runner, events = make_runner([job], [0], spawned)
    output = {}
    thread = threading.Thread(target=lambda: output.setdefault("results", runner.run()))
    thread.start()
    wait_until(lambda: len(spawned) == 1)
    spawned[0].out_queue.put(
        (
            "a",
            {"kind": "event", "event": WarningEvent(dataset="a", message="hello").to_dict()},
        )
    )
    spawned[0].complete()
    thread.join(timeout=5.0)
    assert any(isinstance(event, JobStarted) for event in events)
    assert any(
        isinstance(event, WarningEvent) and event.dataset == "a" and event.message == "hello"
        for event in events
    )
