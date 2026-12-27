"""Pure multi-GPU job scheduler independent of torch and filesystem I/O."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduledJob:
    dataset: str
    gpu: int | str = "auto"


@dataclass(frozen=True)
class ScheduleEvent:
    kind: str
    dataset: str
    gpu: int | None = None
    reason: str = ""


def gpu_selection_error(gpu: int | str) -> str:
    return f"GPU {gpu} is disabled or unavailable in the global GPU selection"


def check_gpu_preference(device_kind: str, gpu: int | str, enabled_gpus: list[int]) -> str | None:
    if device_kind != "cuda" or gpu == "auto":
        return None
    if isinstance(gpu, int) and not isinstance(gpu, bool) and gpu in set(enabled_gpus):
        return None
    return gpu_selection_error(gpu)


class Scheduler:
    def __init__(self, jobs: list[ScheduledJob], enabled_gpus: list[int]) -> None:
        self.enabled_gpus = sorted(
            {
                gpu
                for gpu in enabled_gpus
                if isinstance(gpu, int) and not isinstance(gpu, bool) and gpu >= 0
            }
        )
        self._pending: deque[ScheduledJob] = deque(jobs)
        self._running: dict[int, ScheduledJob] = {}
        self._waited: set[str] = set()

    @property
    def pending(self) -> list[ScheduledJob]:
        return list(self._pending)

    @property
    def running(self) -> dict[int, ScheduledJob]:
        return dict(self._running)

    @property
    def has_active(self) -> bool:
        return bool(self._running)

    def is_idle(self) -> bool:
        return not self._pending and not self._running

    def schedule(self) -> list[ScheduleEvent]:
        events: list[ScheduleEvent] = []
        free = [gpu for gpu in self.enabled_gpus if gpu not in self._running]
        remaining: deque[ScheduledJob] = deque()
        while self._pending:
            job = self._pending.popleft()
            if job.gpu == "auto":
                if not self.enabled_gpus:
                    events.append(
                        ScheduleEvent(
                            "failed",
                            job.dataset,
                            None,
                            "no enabled CUDA GPUs",
                        )
                    )
                elif free:
                    gpu = free.pop(0)
                    self._running[gpu] = job
                    events.append(ScheduleEvent("start", job.dataset, gpu))
                else:
                    remaining.append(job)
                    self._wait_event(events, job, None, "waiting for a free GPU")
                continue
            if not isinstance(job.gpu, int) or job.gpu not in self.enabled_gpus:
                events.append(
                    ScheduleEvent(
                        "failed",
                        job.dataset,
                        None,
                        gpu_selection_error(job.gpu),
                    )
                )
                continue
            if job.gpu in free:
                free.remove(job.gpu)
                self._running[job.gpu] = job
                events.append(ScheduleEvent("start", job.dataset, job.gpu))
            else:
                remaining.append(job)
                self._wait_event(events, job, job.gpu, f"waiting for GPU {job.gpu}")
        self._pending = remaining
        return events

    def _wait_event(
        self,
        events: list[ScheduleEvent],
        job: ScheduledJob,
        gpu: int | None,
        reason: str,
    ) -> None:
        if job.dataset in self._waited:
            return
        self._waited.add(job.dataset)
        events.append(ScheduleEvent("wait", job.dataset, gpu, reason))

    def release(self, dataset: str, reason: str = "") -> list[ScheduleEvent]:
        events: list[ScheduleEvent] = []
        for gpu, job in list(self._running.items()):
            if job.dataset == dataset:
                del self._running[gpu]
                events.append(ScheduleEvent("finish", dataset, gpu, reason))
                break
        events.extend(self.schedule())
        return events

    def clear_pending(self, reason: str = "stopped") -> list[ScheduleEvent]:
        events = [
            ScheduleEvent(
                "skipped",
                job.dataset,
                job.gpu if isinstance(job.gpu, int) else None,
                reason,
            )
            for job in self._pending
        ]
        self._pending.clear()
        return events
