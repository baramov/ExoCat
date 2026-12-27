from dataclasses import FrozenInstanceError

import pytest

from exocat.training.scheduler import (
    ScheduledJob,
    ScheduleEvent,
    Scheduler,
    check_gpu_preference,
    gpu_selection_error,
)

pytestmark = pytest.mark.unit


def kinds(events):
    return [(event.kind, event.dataset, event.gpu) for event in events]


def test_one_gpu_runs_jobs_sequentially():
    scheduler = Scheduler(
        [ScheduledJob("b"), ScheduledJob("a"), ScheduledJob("c")],
        [0],
    )
    first = scheduler.schedule()
    assert kinds(first) == [("start", "b", 0), ("wait", "a", None), ("wait", "c", None)]
    assert [job.dataset for job in scheduler.pending] == ["a", "c"]
    assert scheduler.running[0].dataset == "b"

    second = scheduler.release("b")
    assert kinds(second) == [("finish", "b", 0), ("start", "a", 0)]
    third = scheduler.release("a")
    assert kinds(third) == [("finish", "a", 0), ("start", "c", 0)]
    fourth = scheduler.release("c")
    assert kinds(fourth) == [("finish", "c", 0)]
    assert scheduler.is_idle()


def test_multiple_gpus_run_parallel_and_refill_slots():
    scheduler = Scheduler(
        [ScheduledJob(name) for name in ("a", "b", "c", "d")],
        [0, 1],
    )
    events = scheduler.schedule()
    starts = [event for event in events if event.kind == "start"]
    assert [(event.dataset, event.gpu) for event in starts] == [("a", 0), ("b", 1)]
    assert [job.dataset for job in scheduler.pending] == ["c", "d"]

    refill = scheduler.release("a")
    assert ("start", "c", 0) in kinds(refill)
    assert scheduler.running == {
        0: ScheduledJob("c"),
        1: ScheduledJob("b"),
    }
    release_b = scheduler.release("b")
    assert ("start", "d", 1) in kinds(release_b)
    scheduler.release("c")
    scheduler.release("d")
    assert scheduler.is_idle()


def test_auto_uses_free_gpu_and_pinned_waits_for_its_gpu():
    scheduler = Scheduler(
        [
            ScheduledJob("a", "auto"),
            ScheduledJob("b", 0),
            ScheduledJob("c", "auto"),
        ],
        [0, 1],
    )
    events = scheduler.schedule()
    assert kinds(events) == [
        ("start", "a", 0),
        ("wait", "b", 0),
        ("start", "c", 1),
    ]
    assert [job.dataset for job in scheduler.pending] == ["b"]
    released = scheduler.release("a")
    assert kinds(released) == [("finish", "a", 0), ("start", "b", 0)]


def test_pinned_gpu_gets_priority_over_auto_when_free():
    scheduler = Scheduler([ScheduledJob("a", 1), ScheduledJob("b", "auto")], [0, 1])
    events = scheduler.schedule()
    assert kinds(events) == [("start", "a", 1), ("start", "b", 0)]


def test_explicit_disabled_gpu_fails_without_occupying_slot():
    scheduler = Scheduler(
        [ScheduledJob("a", 2), ScheduledJob("b", "auto"), ScheduledJob("c", 1)],
        [0, 1],
    )
    events = scheduler.schedule()
    assert kinds(events) == [
        ("failed", "a", None),
        ("start", "b", 0),
        ("start", "c", 1),
    ]
    failed = events[0]
    assert failed.reason == gpu_selection_error(2)
    assert "disabled or unavailable" in failed.reason
    assert [job.dataset for job in scheduler.pending] == []


def test_no_enabled_gpus_fails_jobs_clearly():
    scheduler = Scheduler([ScheduledJob("a", "auto"), ScheduledJob("b", 1)], [])
    events = scheduler.schedule()
    assert kinds(events) == [("failed", "a", None), ("failed", "b", None)]
    assert "no enabled CUDA GPUs" in events[0].reason
    assert "disabled or unavailable" in events[1].reason
    assert scheduler.is_idle()


def test_clear_pending_marks_not_started_and_keeps_running_job():
    scheduler = Scheduler(
        [ScheduledJob("a"), ScheduledJob("b"), ScheduledJob("c")],
        [0],
    )
    scheduler.schedule()
    cleared = scheduler.clear_pending("not started (stopped)")
    assert kinds(cleared) == [
        ("skipped", "b", None),
        ("skipped", "c", None),
    ]
    assert all(event.reason == "not started (stopped)" for event in cleared)
    assert scheduler.pending == []
    assert scheduler.running[0].dataset == "a"
    done = scheduler.release("a")
    assert kinds(done) == [("finish", "a", 0)]
    assert scheduler.is_idle()


def test_wait_event_is_emitted_once_per_job():
    scheduler = Scheduler([ScheduledJob("a"), ScheduledJob("b"), ScheduledJob("c")], [0])
    first = scheduler.schedule()
    assert [event.kind for event in first].count("wait") == 2
    second = scheduler.schedule()
    assert second == []


def test_check_gpu_preference_only_applies_to_cuda():
    assert check_gpu_preference("cpu", 5, [0]) is None
    assert check_gpu_preference("mps", 5, []) is None
    assert check_gpu_preference("cuda", "auto", [0]) is None
    assert check_gpu_preference("cuda", 0, [0, 1]) is None
    assert check_gpu_preference("cuda", 1, [0]) == gpu_selection_error(1)


def test_schedule_event_is_immutable():
    event = ScheduleEvent("start", "a", 0)
    with pytest.raises(FrozenInstanceError):
        event.kind = "finish"  # type: ignore[misc]
