"""Parent-side orchestration of scheduled training worker processes."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from exocat.config import Settings
from exocat.errors import ConfigError, ExoCatError
from exocat.events import (
    ErrorEvent,
    Event,
    JobStarted,
    RunFinished,
    WarningEvent,
    event_from_dict,
)
from exocat.training.scheduler import ScheduledJob, ScheduleEvent, Scheduler
from exocat.training.session import TrainResult
from exocat.training.worker import result_from_dict


@dataclass
class WorkerJob:
    dataset: str
    dataset_dir: Path
    settings: Settings | None = None
    mode: str = "train"
    gpu_preference: int | str = "auto"
    rebuild_cache: bool = False
    resume_epochs: int | None = None
    resume_interval: int | None = None
    resume_gpu: int | str | None = None

    def payload(self, physical_gpu: int | None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "mode": self.mode,
            "dataset": self.dataset,
            "dataset_dir": str(self.dataset_dir),
            "physical_gpu": physical_gpu,
            "rebuild_cache": self.rebuild_cache,
        }
        if self.mode == "resume":
            data["epochs"] = self.resume_epochs
            data["checkpoint_interval"] = self.resume_interval
            data["gpu"] = self.resume_gpu
        else:
            data["settings"] = (
                self.settings.to_dict() if self.settings is not None else Settings().to_dict()
            )
        return data


def job_gpu_preference(settings: Settings) -> int | str:
    from exocat.training import auto

    try:
        device_kind = auto.resolve_device(settings.device)
    except ExoCatError:
        return "auto"
    if device_kind != "cuda":
        return "auto"
    return settings.gpu


def worker_thread_count(cpu_count: int | None = None) -> int:
    count = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    return max(1, int(count) // 4)


def worker_environment(
    physical_gpu: int | None,
    cpu_threads: int,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    if physical_gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    threads = str(max(1, int(cpu_threads)))
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = threads
    env["EXOCAT_WORKER_THREADS"] = threads
    env["PYTHONUNBUFFERED"] = "1"
    src_root = str(Path(__file__).resolve().parents[2])
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_root if not existing else src_root + os.pathsep + existing
    return env


class WorkerHandle:
    def __init__(
        self,
        job: WorkerJob,
        gpu: int | None,
        process: Any,
    ) -> None:
        self.job = job
        self.gpu = gpu
        self.process = process

    def send_stop(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            if self.process is not None and self.process.stdin is not None:
                self.process.stdin.write("stop\n")
                self.process.stdin.flush()

    def terminate(self) -> None:
        with contextlib.suppress(OSError):
            if self.process is not None:
                self.process.terminate()


@dataclass
class _RunnerState:
    results: dict[str, TrainResult] = field(default_factory=dict)
    handles: dict[str, Any] = field(default_factory=dict)


class ScheduledRunner:
    def __init__(
        self,
        jobs: list[WorkerJob],
        enabled_gpus: list[int],
        *,
        emit: Callable[[Event], None],
        stop_event: threading.Event | None = None,
        process_registry: list[subprocess.Popen[Any]] | None = None,
        cpu_count: int | None = None,
        spawn_worker: Callable[[WorkerJob, int | None, queue.Queue[Any]], Any] | None = None,
    ) -> None:
        self.jobs = list(jobs)
        self.enabled_gpus = list(enabled_gpus)
        self.emit = emit
        self.stop_event = stop_event
        self.process_registry = process_registry
        self.cpu_threads = worker_thread_count(cpu_count)
        self._spawn = spawn_worker or self._spawn_worker
        self._queue: queue.Queue[Any] = queue.Queue()
        self._scheduler = Scheduler(
            [ScheduledJob(job.dataset, job.gpu_preference) for job in self.jobs],
            self.enabled_gpus,
        )
        self._job_map = {job.dataset: job for job in self.jobs}
        self._state = _RunnerState()
        self._stop_sent = False

    def run(self) -> list[TrainResult]:
        self._apply_events(self._scheduler.schedule())
        while self._state.handles or not self._scheduler.is_idle():
            self._handle_stop()
            self._drain_queue()
            if not self._state.handles and self._scheduler.pending:
                self._apply_events(self._scheduler.schedule())
            if not self._state.handles and self._scheduler.is_idle():
                break
            if not self._state.handles and self._scheduler.pending:
                self._apply_events(self._scheduler.schedule())
                if not self._state.handles and self._scheduler.is_idle():
                    break
            try:
                dataset, message = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            self._handle_message(dataset, message)
        return [
            self._state.results.get(
                job.dataset,
                TrainResult(dataset=job.dataset, status="skipped", message="not started"),
            )
            for job in self.jobs
        ]

    def _handle_stop(self) -> None:
        if self._stop_sent or self.stop_event is None or not self.stop_event.is_set():
            return
        self._stop_sent = True
        for handle in list(self._state.handles.values()):
            handle.send_stop()
        self._apply_events(self._scheduler.clear_pending("not started (stopped)"))

    def _drain_queue(self) -> None:
        while True:
            try:
                dataset, message = self._queue.get_nowait()
            except queue.Empty:
                return
            self._handle_message(dataset, message)

    def _apply_events(self, events: list[ScheduleEvent]) -> None:
        work: deque[ScheduleEvent] = deque(events)
        while work:
            event = work.popleft()
            if event.kind == "failed":
                self._record_failure(event.dataset, event.reason)
            elif event.kind == "skipped":
                self._record_skipped(event.dataset, event.reason)
            elif event.kind == "start":
                work.extend(self._start_job(event.dataset, int(event.gpu)))

    def _record_failure(self, dataset: str, reason: str) -> None:
        error = ConfigError(
            reason,
            hint="enable the GPU in the Select GPU menu or choose an enabled GPU in SETUP",
        )
        self._state.results[dataset] = TrainResult(
            dataset=dataset,
            status="failed",
            error=error,
            message=reason,
        )
        self.emit(ErrorEvent(dataset=dataset, message=error.message, hint=error.hint))
        self.emit(RunFinished(dataset=dataset, status="failed", reason=reason))

    def _record_skipped(self, dataset: str, reason: str) -> None:
        self._state.results[dataset] = TrainResult(
            dataset=dataset,
            status="skipped",
            message=reason,
        )
        self.emit(WarningEvent(dataset=dataset, message=reason))
        self.emit(RunFinished(dataset=dataset, status="skipped", reason=reason))

    def _start_job(self, dataset: str, gpu: int) -> list[ScheduleEvent]:
        job = self._job_map[dataset]
        try:
            handle = self._spawn(job, gpu, self._queue)
        except Exception as exc:
            reason = f"failed to start worker: {exc}"
            self._record_failure(dataset, reason)
            return self._scheduler.release(dataset, reason)
        self._state.handles[dataset] = handle
        self.emit(JobStarted(dataset=dataset, gpu=gpu))
        return []

    def _spawn_worker(
        self,
        job: WorkerJob,
        gpu: int | None,
        out_queue: queue.Queue[Any],
    ) -> WorkerHandle:
        env = worker_environment(gpu, self.cpu_threads)
        payload = json.dumps(job.payload(gpu), separators=(",", ":"))
        command = [sys.executable, "-m", "exocat.training.worker", payload]
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        if self.process_registry is not None:
            self.process_registry.append(process)

        def reader() -> None:
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        message = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(message, dict):
                        out_queue.put((job.dataset, message))
            finally:
                code = process.wait()
                out_queue.put((job.dataset, {"kind": "_exit", "code": code}))

        threading.Thread(target=reader, daemon=True).start()
        return WorkerHandle(job, gpu, process)

    def _handle_message(self, dataset: str, message: dict[str, Any]) -> None:
        kind = message.get("kind")
        if kind == "event":
            data = message.get("event")
            if isinstance(data, dict):
                try:
                    event = event_from_dict(data)
                except (TypeError, ValueError):
                    return
                self.emit(event)
            return
        if kind == "result":
            data = message.get("result")
            if isinstance(data, dict):
                self._state.results[dataset] = result_from_dict(data)
            return
        if kind == "_exit":
            self._handle_exit(dataset, int(message.get("code", 0)))

    def _handle_exit(self, dataset: str, code: int) -> None:
        handle = self._state.handles.pop(dataset, None)
        if handle is not None and self.process_registry is not None:
            process = getattr(handle, "process", None)
            if process in self.process_registry:
                self.process_registry.remove(process)
            with contextlib.suppress(OSError):
                if getattr(process, "stdin", None) is not None:
                    process.stdin.close()
        if dataset not in self._state.results:
            message = f"worker exited with code {code} without a result"
            error = ConfigError(message)
            self._state.results[dataset] = TrainResult(
                dataset=dataset,
                status="failed",
                error=error,
                message=message,
            )
            self.emit(ErrorEvent(dataset=dataset, message=message))
            self.emit(RunFinished(dataset=dataset, status="failed", reason=message))
        self._apply_events(self._scheduler.release(dataset, f"exit {code}"))


def run_scheduled_jobs(
    jobs: list[WorkerJob],
    enabled_gpus: list[int],
    *,
    emit: Callable[[Event], None],
    stop_event: threading.Event | None = None,
    process_registry: list[subprocess.Popen[Any]] | None = None,
    cpu_count: int | None = None,
    spawn_worker: Callable[[WorkerJob, int | None, queue.Queue[Any]], Any] | None = None,
) -> list[TrainResult]:
    runner = ScheduledRunner(
        jobs,
        enabled_gpus,
        emit=emit,
        stop_event=stop_event,
        process_registry=process_registry,
        cpu_count=cpu_count,
        spawn_worker=spawn_worker,
    )
    return runner.run()
