"""Commands, background workers and queue handling for the Textual TUI."""

from __future__ import annotations

import contextlib
import copy
import json
import queue
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from exocat import gpu, vgg
from exocat.config import (
    Settings,
    load_dataset_settings,
    newest_run_record,
    save_dataset_settings,
    validate_resume_change,
)
from exocat.contract import parse_shot_filename
from exocat.data import exr, shots
from exocat.data.dataset import inspect_datasets
from exocat.errors import ConfigError, ExoCatError
from exocat.events import (
    EpochFinished,
    ErrorEvent,
    Event,
    JobStarted,
    LogEvent,
    ProgressEvent,
    RunFinished,
    WarningEvent,
    now_time,
)
from exocat.export.verify import _emit_verify_result, verify_dataset
from exocat.predict import predict_dataset
from exocat.training import auto as auto_module
from exocat.training import checkpoint, dist, loop
from exocat.training.runner import WorkerJob, job_gpu_preference, run_scheduled_jobs
from exocat.ui.tui import widgets as w
from exocat.ui.tui.screens import (
    DatasetPickerScreen,
    DoneScreen,
    GpuSelectScreen,
    InspectScreen,
    LogScreen,
    PreviewsScreen,
    ResumeScreen,
    SetupScreen,
    TrainingScreen,
    torch_version_short,
)


@dataclass
class ResumeJob:
    dataset: str
    dataset_dir: Path
    epochs: int
    checkpoint_interval: int
    gpu: int | str
    old_settings: Settings
    device: str = ""


def best_device() -> str:
    try:
        return auto_module.resolve_device("auto")
    except ExoCatError:
        return "cpu"


def amp_label(device: str) -> str:
    kind = device.split(":")[0]
    if kind in {"mps", "cuda"}:
        return (
            "bf16"
            if kind == "cuda"
            and getattr(__import__("torch").cuda, "is_bf16_supported", lambda: False)()
            else "fp16"
        )
    return "fp32"


class SessionActionsMixin:
    def _dataset_dir(self, name: str) -> Path | None:
        if not shots.is_valid_dataset_name(name):
            return None
        candidate = self.state.work_dir / name
        return candidate if candidate.is_dir() else None

    def command_inspect(self) -> None:
        def worker() -> None:
            entries = inspect_datasets(self.state.work_dir)
            self.queue.put(("inspect_done", entries))

        threading.Thread(target=worker, daemon=True).start()

    def open_setup(self) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        self._refresh_datasets()
        rows = [self._build_setup_row(name) for name in self.state.datasets]
        self.state.setup_rows = rows
        self.state.setup_selected = 0
        self.state.setup_form_focus = False
        self.state.setup_field = 0
        self.push_canvas(SetupScreen())

    def _build_setup_row(self, name: str) -> w.SetupRow:
        dataset_dir = self.state.work_dir / name
        status = shots.dataset_root_status(dataset_dir)
        output_dir = dataset_dir / "output"
        newest = newest_run_record(output_dir, name)
        saved = load_dataset_settings(dataset_dir)
        if saved is not None:
            settings = saved
        elif newest is not None:
            settings = newest[0].settings
        else:
            settings = Settings()
        root = dataset_dir.parent.parent
        settings = self._sanitize_setup_settings(settings, root)
        gpu_selectable = len(getattr(self.state, "gpu_infos", [])) > 1
        perceptual_available = vgg.weights_available(settings, root)
        if saved is not None and settings != saved:
            with contextlib.suppress(OSError, ConfigError):
                save_dataset_settings(dataset_dir, settings)
        if status == "empty":
            status_label = "empty"
        elif newest is not None and newest[0].status == "completed":
            status_label = "done"
        elif newest is not None and newest[0].status == "failed":
            status_label = "failed"
        else:
            status_label = status if status != "empty" else "empty"
        pairs, tests, width, height, dtype = self._quick_summary(dataset_dir)
        device = settings.device
        if device == "auto":
            try:
                device = auto_module.resolve_device("auto")
            except ExoCatError:
                device = "cpu"
        return w.SetupRow(
            name=name,
            status=status_label,
            pairs=pairs,
            tests=tests,
            width=width,
            height=height,
            settings=copy.deepcopy(settings),
            device=device,
            edited=settings != Settings(),
            perceptual_available=perceptual_available,
            gpu_selectable=gpu_selectable,
        )

    def _sanitize_setup_settings(self, settings: Settings, root: Path) -> Settings:
        settings, _ignored = vgg.apply_perceptual_fallback(settings, root)
        if len(getattr(self.state, "gpu_infos", [])) <= 1 and settings.gpu != "auto":
            settings = replace(settings, gpu="auto")
        if settings.device not in auto_module.available_devices():
            settings = replace(settings, device="auto")
        return settings

    def _quick_summary(
        self, dataset_dir: Path
    ) -> tuple[int | None, int | None, int | None, int | None, str | None]:
        source = dataset_dir / "input" if (dataset_dir / "input").is_dir() else dataset_dir
        files = shots.list_exr_files(source)
        if not files:
            return None, None, None, None, None
        classify = shots.classify_files(dataset_dir.name, files)
        frame_sets = []
        for kind in ("in", "gt", "test"):
            frames = set()
            for path in classify[kind]:
                parsed = parse_shot_filename(path.name)
                if parsed is not None:
                    frames.add(parsed.frame)
            frame_sets.append(frames)
        pairs = len(frame_sets[0] & frame_sets[1]) if frame_sets[0] & frame_sets[1] else None
        tests = len(frame_sets[2]) if frame_sets[2] else 0
        first = classify["in"][0] if classify["in"] else files[0]
        try:
            info = exr.read_info(first)
            return pairs, tests, info.width, info.height, info.dtype
        except ExoCatError:
            return pairs, tests, None, None, None

    def start_training_from_setup(self) -> None:
        if self.running:
            return
        rows = self.state.setup_rows
        if not rows:
            return
        for row in rows:
            if row.status != "empty":
                try:
                    row.settings.validate()
                except ConfigError as exc:
                    self.push_error(row.name, exc.message, exc.hint)
                    return
        self.begin_training(rows)

    def _training_gpu_plan(self) -> tuple[bool, list[int]]:
        available_ids = [info.index for info in self.state.gpu_infos]
        if not available_ids:
            return False, []
        enabled_ids = gpu.load_enabled_gpus(self.state.work_dir, available_ids)
        use_scheduler = not dist.is_torchrun_env() and len(available_ids) >= 2 and bool(enabled_ids)
        return use_scheduler, enabled_ids if use_scheduler else []

    def _make_gpu_blocks(
        self,
        use_scheduler: bool,
        enabled_ids: list[int],
    ) -> list[w.GpuProgressState]:
        info_by_id = {info.index: info for info in self.state.gpu_infos}
        if use_scheduler:
            blocks = []
            for gpu_index in enabled_ids:
                info = info_by_id.get(gpu_index)
                blocks.append(
                    w.GpuProgressState(
                        label=f"GPU {gpu_index}",
                        name=info.name if info is not None else "",
                        gpu_index=gpu_index,
                        amp=amp_label("cuda"),
                    )
                )
            return blocks
        if len(self.state.gpu_infos) == 1 and self.state.device == "cuda":
            info = self.state.gpu_infos[0]
            return [
                w.GpuProgressState(
                    label=f"GPU {info.index}",
                    name=info.name,
                    gpu_index=info.index,
                    amp=amp_label("cuda"),
                )
            ]
        return [
            w.GpuProgressState(
                label=self.state.device,
                name="",
                gpu_index=None,
                amp=amp_label(self.state.device),
            )
        ]

    def begin_training(self, rows: list[w.SetupRow]) -> None:
        self.running = True
        self.stop_event = threading.Event()
        self._training_started = time.monotonic()
        self._training_elapsed = 0.0
        self.state.last_results = []
        if hasattr(self, "active_processes"):
            self.active_processes.clear()
        use_scheduler, enabled_ids = self._training_gpu_plan()
        blocks = self._make_gpu_blocks(use_scheduler, enabled_ids)
        datasets = []
        for row in rows:
            if row.status == "empty":
                datasets.append(w.TrainingDatasetRow(row.name, "skipped", "empty"))
            else:
                pinned = (
                    row.settings.gpu
                    if use_scheduler and isinstance(row.settings.gpu, int)
                    else None
                )
                datasets.append(
                    w.TrainingDatasetRow(
                        row.name,
                        "queued",
                        "",
                        gpu=pinned,
                        gpu_label=f"GPU {pinned}" if pinned is not None else "",
                    )
                )
        first_name = next(
            (row.name for row in rows if row.status != "empty"),
            rows[0].name if rows else "",
        )
        self.state.training = w.TrainingState(
            device=self.state.device,
            gpus=blocks,
            datasets=datasets,
            torch_version=torch_version_short(),
            elapsed_seconds=0.0,
            ascii_mode=self.state.ascii_mode,
        )
        self.state.last_run_dataset = first_name
        self.push_canvas(TrainingScreen())
        if use_scheduler:
            self._start_scheduled_training(rows, enabled_ids)
        else:
            local_gpu_index = blocks[0].gpu_index if len(blocks) == 1 else None
            settings_rows = [(row.name, row.settings, row.status == "empty") for row in rows]
            threading.Thread(
                target=self._training_worker,
                args=(settings_rows, local_gpu_index),
                daemon=True,
            ).start()

    def _start_scheduled_training(self, rows: list[w.SetupRow], enabled_ids: list[int]) -> None:
        pre_results = {
            row.name: loop.TrainResult(
                dataset=row.name,
                status="skipped",
                message="no EXR files",
            )
            for row in rows
            if row.status == "empty"
        }
        jobs = [
            WorkerJob(
                dataset=row.name,
                dataset_dir=self.state.work_dir / row.name,
                settings=copy.deepcopy(row.settings),
                gpu_preference=job_gpu_preference(row.settings),
            )
            for row in rows
            if row.status != "empty"
        ]

        def emit_callback(event: Event) -> None:
            self.queue.put(("event", event))

        def worker() -> None:
            try:
                scheduled = run_scheduled_jobs(
                    jobs,
                    enabled_ids,
                    emit=emit_callback,
                    stop_event=self.stop_event,
                    process_registry=getattr(self, "active_processes", None),
                )
            except Exception as exc:
                message = f"training worker failed: {type(exc).__name__}: {exc}"
                error = ConfigError(message)
                scheduled = [
                    loop.TrainResult(
                        dataset=job.dataset,
                        status="failed",
                        error=error,
                        message=message,
                    )
                    for job in jobs
                ]
            by_name = {result.dataset: result for result in scheduled}
            final_results = []
            for row in rows:
                if row.name in by_name:
                    final_results.append(by_name[row.name])
                elif row.name in pre_results:
                    final_results.append(pre_results[row.name])
                else:
                    final_results.append(
                        loop.TrainResult(
                            dataset=row.name,
                            status="skipped",
                            message="not started",
                        )
                    )
            self.queue.put(("training_done", final_results))

        threading.Thread(target=worker, daemon=True).start()

    def _training_worker(
        self,
        rows: list[tuple[str, Settings, bool]],
        local_gpu_index: int | None,
    ) -> None:
        results: list[loop.TrainResult] = []
        for name, settings, is_empty in rows:
            if is_empty:
                timestamp = now_time()
                warning = WarningEvent(
                    timestamp=timestamp, dataset=name, message="no EXR files, skipped"
                )
                finished = RunFinished(
                    timestamp=timestamp, dataset=name, status="skipped", reason="no EXR files"
                )
                self.queue.put(("event", warning))
                self.queue.put(("event", finished))
                results.append(
                    loop.TrainResult(dataset=name, status="skipped", message="no EXR files")
                )
                continue
            if self.stop_event.is_set():
                reason = "not started (stopped)"
                timestamp = now_time()
                warning = WarningEvent(timestamp=timestamp, dataset=name, message=reason)
                finished = RunFinished(
                    timestamp=timestamp, dataset=name, status="skipped", reason=reason
                )
                self.queue.put(("event", warning))
                self.queue.put(("event", finished))
                results.append(loop.TrainResult(dataset=name, status="skipped", message=reason))
                continue
            dataset_dir = self.state.work_dir / name
            self.queue.put(("event", JobStarted(dataset=name, gpu=local_gpu_index)))

            def emit(event: Event) -> None:
                self.queue.put(("event", event))

            result = loop.train_dataset(
                name,
                dataset_dir,
                settings,
                emit=emit,
                stop_event=self.stop_event,
            )
            results.append(result)
        self.queue.put(("training_done", results))

    def _resume_target_for(self, name: str) -> tuple[w.ResumeTarget | None, str, str]:
        dataset_dir = self._dataset_dir(name)
        if dataset_dir is None:
            return None, "not found", ""
        found = newest_run_record(dataset_dir / "output", name)
        if found is None:
            return None, "no run record", ""
        record, _path = found
        checkpoint_pair = checkpoint.latest_checkpoint(dataset_dir / "output", record.suffix)
        if checkpoint_pair is None:
            return None, "no checkpoint", f"run {record.suffix}"
        try:
            epoch = int(json.loads(checkpoint_pair[0].read_text())["epoch"])
        except Exception:
            epoch = record.epochs_completed
        target = w.ResumeTarget(
            dataset=name,
            suffix=record.suffix,
            old_settings=record.settings,
            current_epoch=epoch,
            default_epochs=max(record.settings.epochs, epoch + 1),
            device=record.device,
        )
        return target, "", f"run {record.suffix}, checkpoint epoch {epoch}"

    def _operation_choice(self, name: str, mode: str) -> tuple[bool, str, str]:
        dataset_dir = self._dataset_dir(name)
        if dataset_dir is None:
            return False, "not found", ""
        output_dir = dataset_dir / "output"
        found = newest_run_record(output_dir, name)
        if found is None:
            return False, "no run record", ""
        record, _path = found
        final_model = checkpoint.final_model_path(output_dir, record.suffix)
        if final_model is None:
            return False, "no final model", ""
        return True, "", f"model {final_model.name}"

    def _preview_choice(self, name: str) -> tuple[bool, str, str]:
        state, reason = self._preview_state_for(name)
        if state is None:
            return False, reason, ""
        folder = state.preview_folder.rstrip("/").rsplit("/", 1)[-1]
        return True, "", folder

    def open_dataset_picker(self, mode: str, *, preselect_all: bool = False) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        self._refresh_datasets()
        entries: list[w.DatasetChoice] = []
        for name in self.state.datasets:
            if mode == "resume":
                target, reason, detail = self._resume_target_for(name)
                available = target is not None
            elif mode == "previews":
                available, reason, detail = self._preview_choice(name)
            else:
                available, reason, detail = self._operation_choice(name, mode)
            entries.append(
                w.DatasetChoice(
                    name=name,
                    available=available,
                    selected=bool(preselect_all and available and mode != "previews"),
                    reason=reason,
                    detail=detail,
                )
            )
        self.state.dataset_picker = w.DatasetPickerState(
            mode=mode,
            entries=entries,
            selected=0,
            ascii_mode=self.state.ascii_mode,
            multi=mode != "previews",
        )
        self.push_canvas(DatasetPickerScreen())

    def _open_resume_state(self, targets: list[w.ResumeTarget]) -> None:
        if not targets:
            return
        first = targets[0]
        if len(targets) == 1:
            self.state.resume = w.ResumeState(
                dataset=first.dataset,
                suffix=first.suffix,
                old_settings=first.old_settings,
                new_epochs=first.default_epochs,
                new_interval=first.old_settings.checkpoint_interval,
                new_gpu=first.old_settings.gpu,
                ascii_mode=self.state.ascii_mode,
                targets=targets,
            )
        else:
            self.state.resume = w.ResumeState(
                dataset=f"{len(targets)} datasets",
                suffix="",
                old_settings=first.old_settings,
                new_epochs=first.default_epochs,
                new_interval=first.old_settings.checkpoint_interval,
                new_gpu=first.old_settings.gpu,
                ascii_mode=self.state.ascii_mode,
                targets=targets,
            )
        self.push_canvas(ResumeScreen())

    def open_resume_for_datasets(self, names: list[str]) -> None:
        targets: list[w.ResumeTarget] = []
        for name in names:
            target, reason, _detail = self._resume_target_for(name)
            if target is None:
                if reason == "not found":
                    message = f"dataset {name!r} not found in _work"
                else:
                    message = f"{reason} found for {name}"
                self.push_error(name, message)
                return
            targets.append(target)
        self._open_resume_state(targets)

    def command_resume(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.open_dataset_picker("resume")
            return
        if dataset.lower() == "all":
            self.open_dataset_picker("resume", preselect_all=True)
            return
        self.open_resume(dataset)

    def open_resume(self, dataset: str) -> None:
        target, reason, _detail = self._resume_target_for(dataset)
        if target is None:
            if reason == "not found":
                message = f"dataset {dataset!r} not found in _work"
            elif reason == "no run record":
                message = f"no run record found for {dataset}"
            else:
                message = f"no checkpoint found for {dataset}"
            self.push_error(dataset, message)
            return
        self._open_resume_state([target])

    def submit_resume(self) -> None:
        state = self.state.resume
        if state is None or not state.targets:
            return
        batch = len(state.targets) > 1
        jobs: list[ResumeJob] = []
        for target in state.targets:
            if batch:
                epochs = (
                    state.epochs_override
                    if state.epochs_override is not None
                    else target.default_epochs
                )
                interval = (
                    state.interval_override
                    if state.interval_override is not None
                    else target.old_settings.checkpoint_interval
                )
                gpu_value = (
                    state.gpu_override
                    if state.gpu_override is not None
                    else target.old_settings.gpu
                )
            else:
                epochs = state.new_epochs
                interval = state.new_interval
                gpu_value = state.new_gpu
            candidate = replace(
                target.old_settings,
                epochs=epochs,
                checkpoint_interval=interval,
                gpu=gpu_value,
            )
            try:
                validate_resume_change(target.old_settings, candidate, target.current_epoch)
            except ConfigError as exc:
                self.push_error(target.dataset, exc.message, exc.hint)
                return
            jobs.append(
                ResumeJob(
                    dataset=target.dataset,
                    dataset_dir=self.state.work_dir / target.dataset,
                    epochs=int(epochs),
                    checkpoint_interval=int(interval),
                    gpu=gpu_value,
                    old_settings=target.old_settings,
                    device=target.device,
                )
            )
        self.begin_resume_jobs(jobs)

    def begin_resume_jobs(self, jobs: list[ResumeJob]) -> None:
        if self.running or not jobs:
            return
        self.running = True
        self.stop_event = threading.Event()
        self._training_started = time.monotonic()
        self._training_elapsed = 0.0
        self.state.last_results = []
        if hasattr(self, "active_processes"):
            self.active_processes.clear()
        use_scheduler, enabled_ids = self._training_gpu_plan()
        if use_scheduler:
            blocks = self._make_gpu_blocks(True, enabled_ids)
            device = self.state.device
        else:
            first = jobs[0]
            base_device = first.device or self.state.device
            effective_gpu = (
                first.gpu
                if isinstance(first.gpu, int)
                else (first.old_settings.gpu if isinstance(first.old_settings.gpu, int) else None)
            )
            device = gpu.device_label(base_device, effective_gpu)
            if base_device.split(":")[0] == "cuda":
                gpu_index = (
                    int(effective_gpu)
                    if isinstance(effective_gpu, int) and not isinstance(effective_gpu, bool)
                    else 0
                )
                info = next(
                    (item for item in self.state.gpu_infos if item.index == gpu_index),
                    None,
                )
                blocks = [
                    w.GpuProgressState(
                        label=f"GPU {gpu_index}",
                        name=info.name if info is not None else "",
                        gpu_index=gpu_index,
                        amp=amp_label("cuda"),
                    )
                ]
            else:
                blocks = [
                    w.GpuProgressState(
                        label=device,
                        name="",
                        gpu_index=None,
                        amp=amp_label(device),
                    )
                ]
        datasets = []
        for job in jobs:
            pinned = job.gpu if use_scheduler and isinstance(job.gpu, int) else None
            datasets.append(
                w.TrainingDatasetRow(
                    job.dataset,
                    "queued",
                    "",
                    gpu=pinned,
                    gpu_label=f"GPU {pinned}" if pinned is not None else "",
                )
            )
        self.state.training = w.TrainingState(
            device=device,
            gpus=blocks,
            datasets=datasets,
            torch_version=torch_version_short(),
            elapsed_seconds=0.0,
            ascii_mode=self.state.ascii_mode,
        )
        self.state.last_run_dataset = jobs[0].dataset
        self.push_canvas(TrainingScreen())
        if use_scheduler:
            self._start_scheduled_resume(jobs, enabled_ids)
        else:
            local_gpu_index = blocks[0].gpu_index if len(blocks) == 1 else None
            threading.Thread(
                target=self._resume_worker,
                args=(jobs, local_gpu_index),
                daemon=True,
            ).start()

    def _start_scheduled_resume(self, jobs: list[ResumeJob], enabled_ids: list[int]) -> None:
        worker_jobs = [
            WorkerJob(
                dataset=job.dataset,
                dataset_dir=job.dataset_dir,
                mode="resume",
                resume_epochs=job.epochs,
                resume_interval=job.checkpoint_interval,
                resume_gpu=job.gpu,
                gpu_preference=job_gpu_preference(
                    replace(
                        job.old_settings,
                        device=job.device or job.old_settings.device,
                        gpu=job.gpu,
                    )
                ),
            )
            for job in jobs
        ]

        def emit_callback(event: Event) -> None:
            self.queue.put(("event", event))

        def worker() -> None:
            try:
                scheduled = run_scheduled_jobs(
                    worker_jobs,
                    enabled_ids,
                    emit=emit_callback,
                    stop_event=self.stop_event,
                    process_registry=getattr(self, "active_processes", None),
                )
            except Exception as exc:
                message = f"training worker failed: {type(exc).__name__}: {exc}"
                error = ConfigError(message)
                scheduled = [
                    loop.TrainResult(
                        dataset=job.dataset,
                        status="failed",
                        error=error,
                        message=message,
                    )
                    for job in worker_jobs
                ]
            by_name = {result.dataset: result for result in scheduled}
            final_results = [
                by_name.get(
                    job.dataset,
                    loop.TrainResult(dataset=job.dataset, status="skipped", message="not started"),
                )
                for job in jobs
            ]
            self.queue.put(("training_done", final_results))

        threading.Thread(target=worker, daemon=True).start()

    def _resume_worker(self, jobs: list[ResumeJob], local_gpu_index: int | None) -> None:
        results: list[loop.TrainResult] = []
        for job in jobs:
            if self.stop_event.is_set():
                reason = "not started (stopped)"
                timestamp = now_time()
                self.queue.put(
                    (
                        "event",
                        WarningEvent(timestamp=timestamp, dataset=job.dataset, message=reason),
                    )
                )
                self.queue.put(
                    (
                        "event",
                        RunFinished(
                            timestamp=timestamp,
                            dataset=job.dataset,
                            status="skipped",
                            reason=reason,
                        ),
                    )
                )
                results.append(
                    loop.TrainResult(dataset=job.dataset, status="skipped", message=reason)
                )
                continue
            self.queue.put(("event", JobStarted(dataset=job.dataset, gpu=local_gpu_index)))

            def emit(event: Event) -> None:
                self.queue.put(("event", event))

            result = loop.resume_dataset(
                job.dataset,
                job.dataset_dir,
                epochs=job.epochs,
                checkpoint_interval=job.checkpoint_interval,
                gpu=job.gpu,
                emit=emit,
                stop_event=self.stop_event,
            )
            results.append(result)
        self.queue.put(("training_done", results))

    def resume_last(self) -> None:
        last = self.state.last_run_dataset
        if not last and self.state.done is not None and self.state.done.rows:
            last = self.state.done.rows[self.state.done.selected].dataset
        if not last:
            self.push_error("", "no run to resume")
            return
        self.open_resume(last)

    def command_predict_for_last(self) -> None:
        name = self.state.last_run_dataset or (
            self.state.datasets[0] if self.state.datasets else ""
        )
        self.command_predict(name)

    def command_verify_for_last(self) -> None:
        name = self.state.last_run_dataset or (
            self.state.datasets[0] if self.state.datasets else ""
        )
        self.command_verify(name)

    def command_stop(self) -> None:
        if self.running:
            self.stop_event.set()
        else:
            self.push_error("", "no active run to stop")

    def command_selectgpu(self) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        infos = self.state.gpu_infos
        if not infos:
            self.state.gpu_select = w.GpuSelectState(
                entries=[],
                selected=0,
                ascii_mode=self.state.ascii_mode,
            )
            self.push_canvas(GpuSelectScreen())
            return
        available = [info.index for info in infos]
        enabled = gpu.load_enabled_gpus(self.state.work_dir, available)
        entries = [
            w.GpuEntry(
                index=info.index,
                name=info.name,
                memory_gb=info.memory_gb,
                enabled=info.index in enabled,
            )
            for info in infos
        ]
        self.state.gpu_select = w.GpuSelectState(
            entries=entries,
            selected=0,
            ascii_mode=self.state.ascii_mode,
        )
        self.push_canvas(GpuSelectScreen())

    def _save_gpu_selection(self) -> bool:
        state = self.state.gpu_select
        if state is None:
            return False
        available = [info.index for info in self.state.gpu_infos]
        enabled = [entry.index for entry in state.entries if entry.enabled]
        try:
            gpu.save_enabled_gpus(self.state.work_dir, enabled, available)
        except ConfigError as exc:
            self.push_error("", exc.message, exc.hint)
            return False
        self.pop_canvas()
        return True

    def command_predict(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.open_dataset_picker("predict")
            return
        dataset_dir = self._dataset_dir(dataset)
        if dataset_dir is None:
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        self.begin_dataset_operation("PREDICT", [dataset])

    def command_verify(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.open_dataset_picker("verify")
            return
        dataset_dir = self._dataset_dir(dataset)
        if dataset_dir is None:
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        self.begin_dataset_operation("VERIFY", [dataset])

    def begin_dataset_operation(self, mode: str, datasets: list[str]) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not datasets:
            return
        title = datasets[0] if len(datasets) == 1 else f"{len(datasets)} datasets"
        self.state.log_screen_state = (mode, title, [])
        self.state.log_scroll = 0
        self.push_canvas(LogScreen())
        threading.Thread(
            target=self._dataset_operation_worker,
            args=(mode, list(datasets)),
            daemon=True,
        ).start()

    @staticmethod
    def _prefix_operation_event(event: Event, dataset: str) -> Event:
        message = f"{dataset}: {event.message}"
        if isinstance(event, ErrorEvent):
            return replace(event, dataset=event.dataset or dataset, message=message)
        return replace(event, message=message)

    def _dataset_operation_worker(self, mode: str, datasets: list[str]) -> None:
        title = datasets[0] if len(datasets) == 1 else f"{len(datasets)} datasets"
        events: list[Event] = []
        multiple = len(datasets) > 1
        for dataset in datasets:
            if multiple:
                events.append(LogEvent(tag=mode.lower(), message=f"{dataset}: start"))
                self.queue.put(("operation_log", (mode, title, list(events))))
            dataset_events: list[Event] = []
            try:
                if mode == "PREDICT":
                    result = predict_dataset(dataset, self.state.work_dir / dataset)
                    dataset_events.extend(
                        LogEvent(tag="predict", message=f"{path.parent.name}/{path.name}")
                        for path in result.files
                    )
                    dataset_events.append(
                        LogEvent(
                            tag="predict",
                            message=f"{len(result.files)} frames written to {result.folder}",
                        )
                    )
                else:
                    result = verify_dataset(dataset, self.state.work_dir / dataset)
                    _emit_verify_result(result, dataset_events.append)
            except ExoCatError as exc:
                if not multiple:
                    self.queue.put(("operation_error", (dataset, exc.message, exc.hint)))
                    return
                events.append(
                    ErrorEvent(
                        dataset=dataset,
                        message=f"{dataset}: {exc.message}",
                        hint=exc.hint,
                    )
                )
                self.queue.put(("operation_log", (mode, title, list(events))))
                continue
            if multiple:
                dataset_events = [
                    self._prefix_operation_event(event, dataset) for event in dataset_events
                ]
            events.extend(dataset_events)
            self.queue.put(("operation_log", (mode, title, list(events))))
        self.queue.put(("operation_log", (mode, title, events)))

    def _preview_state_for(self, name: str) -> tuple[w.PreviewsState | None, str]:
        dataset_dir = self._dataset_dir(name)
        if dataset_dir is None:
            return None, "not found"
        found = newest_run_record(dataset_dir / "output", name)
        if found is None:
            return None, "no run record"
        record, _path = found
        suffix = record.suffix
        output_dir = dataset_dir / "output"
        results = [r for r in self.state.last_results if r.dataset == name]
        if results and results[-1].run_suffix:
            suffix = results[-1].run_suffix
        preview_name = record.extra.get("previews_folder") if suffix == record.suffix else None
        sheets_name = record.extra.get("contact_sheets_folder") if suffix == record.suffix else None
        preview_dir = output_dir / str(preview_name or f"previews_{suffix}")
        sheets_dir = output_dir / str(sheets_name or f"contact_sheets_{suffix}")
        previews = (
            [
                w.PreviewFile(
                    path.name,
                    "input | output, view transform"
                    if path.suffix == ".png"
                    else "output channels, scene-linear",
                )
                for path in sorted(preview_dir.glob("*"))
            ]
            if preview_dir.is_dir()
            else []
        )
        sheets = (
            [
                w.PreviewFile(path.name, "input | gt | output")
                for path in sorted(sheets_dir.glob("*.png"))
            ]
            if sheets_dir.is_dir()
            else []
        )
        if not previews and not sheets:
            return None, "no previews"
        try:
            rel_preview = preview_dir.relative_to(Path.cwd())
        except ValueError:
            rel_preview = preview_dir
        try:
            rel_sheets = sheets_dir.relative_to(Path.cwd())
        except ValueError:
            rel_sheets = sheets_dir
        state = w.PreviewsState(
            dataset=name,
            preview_folder=str(rel_preview) + "/",
            previews=previews,
            sheets_folder=str(rel_sheets) + "/" if sheets else "",
            sheets=sheets,
            ascii_mode=self.state.ascii_mode,
        )
        return state, ""

    def command_preview(self, dataset: str) -> None:
        if not dataset:
            self.open_dataset_picker("previews")
            return
        state, reason = self._preview_state_for(dataset)
        if state is None:
            if reason == "not found":
                message = f"dataset {dataset!r} not found in _work"
            elif reason == "no run record":
                message = f"no run record found for {dataset}"
            else:
                message = "no previews found for this dataset"
            self.push_error(dataset, message)
            return
        self.state.previews = state
        self.push_canvas(PreviewsScreen())

    def _drain_queue(self) -> None:
        if self.running:
            self._training_elapsed = time.monotonic() - self._training_started
        changed = False
        while True:
            try:
                kind, payload = self.queue.get_nowait()
            except queue.Empty:
                break
            changed = True
            self._handle_queue_item(kind, payload)
        if changed:
            self.refresh_all()

    def _handle_queue_item(self, kind: str, payload: Any) -> None:
        if kind == "event":
            self._handle_event(payload)
        elif kind == "training_done":
            self._handle_training_done(payload)
        elif kind == "inspect_done":
            self.state.inspect = w.InspectState(entries=payload, ascii_mode=self.state.ascii_mode)
            self.push_canvas(InspectScreen())
        elif kind == "operation_log":
            mode, dataset, events = payload
            self.state.log_screen_state = (mode, dataset, events)
            self.refresh_all()
        elif kind == "operation_error":
            dataset, message, hint = payload
            self.push_error(dataset, message, hint)

    @staticmethod
    def _gpu_for_dataset(training: w.TrainingState, dataset: str) -> w.GpuProgressState | None:
        for block in training.gpus:
            if block.assigned == dataset:
                return block
        return None

    def _handle_job_started(self, event: JobStarted) -> None:
        training = self.state.training
        if training is None:
            return
        block = None
        if event.gpu is not None:
            block = next(
                (item for item in training.gpus if item.gpu_index == event.gpu),
                None,
            )
        if block is None:
            block = next(
                (item for item in training.gpus if item.gpu_index is None),
                None,
            )
        if block is None and training.gpus:
            block = training.gpus[0]
        if block is not None:
            block.start_dataset(event.dataset)
        label = (
            block.label
            if block is not None
            else (f"GPU {event.gpu}" if event.gpu is not None else training.device)
        )
        for row in training.datasets:
            if row.name == event.dataset:
                row.status = "training"
                row.detail = "…"
                row.gpu = event.gpu
                row.gpu_label = label
                break
        self.state.last_run_dataset = event.dataset

    @staticmethod
    def _update_block_from_progress(
        block: w.GpuProgressState,
        event: ProgressEvent | EpochFinished,
    ) -> None:
        block.epoch = event.epoch
        block.total_epochs = event.total_epochs
        block.step = event.step
        block.total_steps = event.total_steps
        block.loss = event.loss
        block.psnr = event.psnr
        block.baseline_psnr = event.baseline_psnr
        block.delta = event.delta
        block.speed = event.speed
        block.eta_seconds = event.eta
        block.stage = event.stage
        block.stage_count = event.stage_count
        block.stage_label = event.stage_label
        block.memory_used_gb = event.memory_used_gb
        block.memory_total_gb = event.memory_total_gb
        block.batch = event.batch
        block.crop = event.crop
        block.has_progress = True

    def _handle_progress_event(
        self,
        training: w.TrainingState,
        event: ProgressEvent,
    ) -> None:
        block = self._gpu_for_dataset(training, event.dataset)
        if block is None:
            return
        self._update_block_from_progress(block, event)
        block.sparkline_values.append(event.loss)
        block.sparkline_values = block.sparkline_values[-16:]
        block.sparkline = ""
        if not block.loss_first:
            block.loss_first = event.loss
        block.loss_last = event.loss
        self._update_dataset_progress(
            training,
            event.dataset,
            event.epoch,
            event.total_epochs,
        )

    def _handle_epoch_finished(
        self,
        training: w.TrainingState,
        event: EpochFinished,
    ) -> None:
        block = self._gpu_for_dataset(training, event.dataset)
        if block is None:
            return
        self._update_block_from_progress(block, event)
        self._update_dataset_progress(
            training,
            event.dataset,
            event.epoch,
            event.total_epochs,
        )

    def _handle_run_finished(
        self,
        training: w.TrainingState,
        event: RunFinished,
    ) -> None:
        status_map = {
            "done": "done",
            "failed": "failed",
            "skipped": "skipped",
            "stopped": "stopped",
        }
        for row in training.datasets:
            if row.name == event.dataset:
                row.status = status_map.get(event.status, event.status)
                row.detail = (
                    f"{event.epochs_completed} ep" if event.status == "done" else event.reason
                )
                break
        block = self._gpu_for_dataset(training, event.dataset)
        if block is not None:
            block.stop_dataset()

    def _handle_event(self, event: Event) -> None:
        training = self.state.training
        if training is None:
            return
        if isinstance(event, JobStarted):
            self._handle_job_started(event)
        elif isinstance(event, ProgressEvent):
            self._handle_progress_event(training, event)
        elif isinstance(event, EpochFinished):
            self._handle_epoch_finished(training, event)
        elif isinstance(event, RunFinished):
            self._handle_run_finished(training, event)

    @staticmethod
    def _update_dataset_progress(
        training: w.TrainingState,
        dataset: str,
        epoch: int,
        total: int,
    ) -> None:
        percent = int(round(100 * epoch / total)) if total else 0
        for row in training.datasets:
            if row.name == dataset:
                row.status = "training"
                row.detail = f"{percent}%"

    def _handle_training_done(self, results: list[loop.TrainResult]) -> None:
        self.running = False
        self._training_elapsed = time.monotonic() - self._training_started
        self.state.last_results = results
        if self.state.training is not None:
            self.state.training.elapsed_seconds = self._training_elapsed
        if hasattr(self, "active_processes"):
            self.active_processes.clear()
        rows = [self._done_row(result) for result in results]
        self.state.done = w.DoneState(rows=rows, selected=0, ascii_mode=self.state.ascii_mode)
        self.push_canvas(DoneScreen())
        if results:
            self.state.last_run_dataset = results[-1].dataset

    def _done_row(self, result: loop.TrainResult) -> w.DoneRow:
        status = (
            "done"
            if result.status == "done"
            else "failed"
            if result.status == "failed"
            else "skipped"
            if result.status == "skipped"
            else "skipped"
        )
        note = ""
        if result.status == "failed":
            note = result.error.message if result.error is not None else result.message
        elif result.status == "skipped":
            note = f"skipped: {result.message}"
        elif result.status == "stopped":
            note = "stopped"
        metrics = result.metrics or {}
        model_path = ""
        if result.final_model is not None:
            try:
                model_path = str(result.final_model.relative_to(Path.cwd()))
            except ValueError:
                model_path = str(result.final_model)
        return w.DoneRow(
            dataset=result.dataset,
            status=status,
            psnr=metrics.get("psnr"),
            baseline=metrics.get("baseline_psnr"),
            delta=metrics.get("delta"),
            epochs=result.epochs_completed if result.status == "done" else None,
            elapsed_seconds=result.elapsed if result.status == "done" else None,
            note=note,
            model_path=model_path,
            can_resume=result.final_model is not None and result.status in {"done", "stopped"},
        )
