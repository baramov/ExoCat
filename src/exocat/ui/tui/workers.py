"""Commands, background workers and queue handling for the Textual TUI."""

from __future__ import annotations

import copy
import queue
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from exocat import __version__, gpu
from exocat.config import (
    Settings,
    load_dataset_settings,
    newest_run_record,
    validate_resume_change,
)
from exocat.contract import parse_shot_filename
from exocat.data import exr, shots
from exocat.data.dataset import inspect_datasets
from exocat.errors import ConfigError, ExoCatError
from exocat.events import (
    EpochFinished,
    Event,
    LogEvent,
    ProgressEvent,
    RunFinished,
    WarningEvent,
    now_time,
)
from exocat.export.verify import _emit_verify_result, verify_dataset
from exocat.predict import predict_dataset
from exocat.training import auto as auto_module
from exocat.training import checkpoint, loop
from exocat.ui.tui import widgets as w
from exocat.ui.tui.screens import (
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
        )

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

    def begin_training(self, rows: list[w.SetupRow]) -> None:
        self.running = True
        self.stop_event = threading.Event()
        self.exit_after_stop = False
        self._training_started = time.monotonic()
        self._training_elapsed = 0.0
        self.state.last_results = []
        datasets = []
        first_index = self._first_trainable_index(rows)
        for index, row in enumerate(rows):
            if row.status == "empty":
                datasets.append(w.TrainingDatasetRow(row.name, "skipped", "empty"))
            elif index == first_index:
                datasets.append(w.TrainingDatasetRow(row.name, "training", "0%"))
            else:
                datasets.append(w.TrainingDatasetRow(row.name, "queued", ""))
        first_row = rows[first_index] if rows else None
        first_name = first_row.name if first_row is not None else ""
        display_device = gpu.device_label(
            self.state.device, first_row.settings.gpu if first_row is not None else None
        )
        self.state.training = w.TrainingState(
            version=__version__,
            dataset=first_name,
            device=display_device,
            datasets=datasets,
            torch_version=torch_version_short(),
            amp=amp_label(display_device),
            ascii_mode=self.state.ascii_mode,
            input_text="",
        )
        self.state.last_run_dataset = first_name
        self.push_canvas(TrainingScreen())
        settings_rows = [(row.name, row.settings) for row in rows]
        threading.Thread(target=self._training_worker, args=(settings_rows,), daemon=True).start()

    @staticmethod
    def _first_trainable_index(rows: list[w.SetupRow]) -> int:
        for index, row in enumerate(rows):
            if row.status != "empty":
                return index
        return 0

    def _training_worker(self, rows: list[tuple[str, Settings]]) -> None:
        results: list[loop.TrainResult] = []
        for name, settings in rows:
            if self.stop_event.is_set():
                break
            dataset_dir = self.state.work_dir / name
            self.queue.put(("dataset_started", (name, settings)))
            if shots.dataset_root_status(dataset_dir) == "empty":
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
            if result.status == "stopped":
                break
        self.queue.put(("training_done", results))

    def begin_resume(
        self,
        dataset: str,
        epochs: int,
        checkpoint_interval: int,
        gpu_value: int | str = "auto",
    ) -> None:
        if self.running:
            return
        self.running = True
        self.stop_event = threading.Event()
        self.exit_after_stop = False
        self._training_started = time.monotonic()
        self._training_elapsed = 0.0
        record = self.state.resume_record
        base_device = record.device if record is not None else self.state.device
        effective_gpu = (
            gpu_value
            if isinstance(gpu_value, int)
            else (record.gpu if record is not None else None)
        )
        device = gpu.device_label(base_device, effective_gpu)
        self.state.training = w.TrainingState(
            version=__version__,
            dataset=dataset,
            device=device,
            datasets=[w.TrainingDatasetRow(dataset, "training", "0%")],
            torch_version=torch_version_short(),
            amp=amp_label(device),
            ascii_mode=self.state.ascii_mode,
            input_text="",
        )
        self.state.last_run_dataset = dataset
        self.push_canvas(TrainingScreen())

        def worker() -> None:
            self.queue.put(("dataset_started", (dataset, None)))

            def emit(event: Event) -> None:
                self.queue.put(("event", event))

            result = loop.resume_dataset(
                dataset,
                self.state.work_dir / dataset,
                epochs=epochs,
                checkpoint_interval=checkpoint_interval,
                gpu=gpu_value,
                emit=emit,
                stop_event=self.stop_event,
            )
            self.queue.put(("training_done", [result]))

        threading.Thread(target=worker, daemon=True).start()

    def command_resume(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.push_error("", "usage: /resume <dataset>")
            return
        self.open_resume(dataset)

    def open_resume(self, dataset: str) -> None:
        dataset_dir = self._dataset_dir(dataset)
        if dataset_dir is None:
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        found = newest_run_record(dataset_dir / "output", dataset)
        if found is None:
            self.push_error(dataset, f"no run record found for {dataset}")
            return
        record, _path = found
        checkpoint_pair = checkpoint.latest_checkpoint(dataset_dir / "output", record.suffix)
        if checkpoint_pair is None:
            self.push_error(dataset, f"no checkpoint found for {dataset}")
            return

        meta_path = checkpoint_pair[0]
        try:
            import json

            epoch = int(json.loads(meta_path.read_text())["epoch"])
        except Exception:
            epoch = record.epochs_completed
        self.state.resume_record = record
        self.state.resume_current_epoch = epoch
        self.state.resume = w.ResumeState(
            dataset=dataset,
            suffix=record.suffix,
            old_settings=record.settings,
            new_epochs=max(record.settings.epochs, epoch + 1),
            new_interval=record.settings.checkpoint_interval,
            new_gpu=record.settings.gpu,
            ascii_mode=self.state.ascii_mode,
        )
        self.push_canvas(ResumeScreen())

    def submit_resume(self) -> None:
        state = self.state.resume
        record = self.state.resume_record
        if state is None or record is None:
            return
        candidate = replace(
            record.settings,
            epochs=state.new_epochs,
            checkpoint_interval=state.new_interval,
            gpu=state.new_gpu,
        )
        try:
            validate_resume_change(record.settings, candidate, self.state.resume_current_epoch)
        except ConfigError as exc:
            self.push_error(state.dataset, exc.message, exc.hint)
            return
        self.begin_resume(
            state.dataset,
            state.new_epochs,
            state.new_interval,
            state.new_gpu,
        )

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
        if len(infos) <= 1:
            self.push_error(
                "",
                "no GPU selection available",
                "GPU selection requires more than one CUDA GPU",
            )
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
            self.push_error("", "usage: /predict <dataset>")
            return
        dataset_dir = self._dataset_dir(dataset)
        if dataset_dir is None:
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        self.state.log_screen_state = ("PREDICT", dataset, [])
        self.push_canvas(LogScreen())
        threading.Thread(target=self._predict_worker, args=(dataset,), daemon=True).start()

    def _predict_worker(self, dataset: str) -> None:
        try:
            result = predict_dataset(dataset, self.state.work_dir / dataset)
            events: list[Event] = [
                LogEvent(tag="predict", message=f"{path.parent.name}/{path.name}")
                for path in result.files
            ]
            events.append(
                LogEvent(
                    tag="predict", message=f"{len(result.files)} frames written to {result.folder}"
                )
            )
            self.queue.put(("operation_log", ("PREDICT", dataset, events)))
        except ExoCatError as exc:
            self.queue.put(("operation_error", (dataset, exc.message, exc.hint)))

    def command_verify(self, dataset: str) -> None:
        if self.running:
            self.push_error("", "a training run is active")
            return
        if not dataset:
            self.push_error("", "usage: /verify <dataset>")
            return
        dataset_dir = self._dataset_dir(dataset)
        if dataset_dir is None:
            self.push_error(dataset, f"dataset {dataset!r} not found in _work")
            return
        self.state.log_screen_state = ("VERIFY", dataset, [])
        self.push_canvas(LogScreen())
        threading.Thread(target=self._verify_worker, args=(dataset,), daemon=True).start()

    def _verify_worker(self, dataset: str) -> None:
        events: list[Event] = []

        class Collector:
            def __call__(self, event: Event) -> None:
                events.append(event)

        try:
            result = verify_dataset(dataset, self.state.work_dir / dataset)
            _emit_verify_result(result, Collector())
            self.queue.put(("operation_log", ("VERIFY", dataset, events)))
        except ExoCatError as exc:
            self.queue.put(("operation_error", (dataset, exc.message, exc.hint)))

    def command_preview(self, dataset: str) -> None:
        name = dataset or self.state.last_run_dataset
        if not name:
            self._refresh_datasets()
            name = self.state.datasets[0] if self.state.datasets else ""
        if not name:
            self.push_error("", "no dataset selected for previews")
            return
        dataset_dir = self._dataset_dir(name)
        if dataset_dir is None:
            self.push_error(name, f"dataset {name!r} not found in _work")
            return
        found = newest_run_record(dataset_dir / "output", name)
        if found is None:
            self.push_error(name, f"no run record found for {name}")
            return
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
            self.push_error(name, "no previews found for this dataset")
            return
        try:
            rel_preview = preview_dir.relative_to(Path.cwd())
        except ValueError:
            rel_preview = preview_dir
        try:
            rel_sheets = sheets_dir.relative_to(Path.cwd())
        except ValueError:
            rel_sheets = sheets_dir
        self.state.previews = w.PreviewsState(
            dataset=name,
            preview_folder=str(rel_preview) + "/",
            previews=previews,
            sheets_folder=str(rel_sheets) + "/" if sheets else "",
            sheets=sheets,
            ascii_mode=self.state.ascii_mode,
        )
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
        elif kind == "dataset_started":
            self._handle_dataset_started(payload)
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

    def _handle_dataset_started(self, payload: tuple[str, Settings | None]) -> None:
        name, settings = payload
        training = self.state.training
        if training is None:
            return
        training.dataset = name
        training.events = []
        training.epoch = 0
        training.step = 0
        training.loss = 0.0
        training.sparkline_values = []
        training.sparkline = ""
        if settings is not None:
            training.total_epochs = settings.epochs
            training.batch = int(settings.batch_size) if settings.batch_size != "auto" else 1
            training.crop = settings.crop_size
            training.device = gpu.device_label(self.state.device, settings.gpu)
            training.amp = amp_label(training.device)
        for row in training.datasets:
            if row.name == name:
                row.status = "training"
                row.detail = "0%"
            elif row.status == "training":
                row.status = "queued"
        self.state.last_run_dataset = name

    def _handle_event(self, event: Event) -> None:
        training = self.state.training
        if training is not None and isinstance(event, Event):
            if not isinstance(event, RunFinished):
                training.events.append(event)
            if len(training.events) > 500:
                training.events = training.events[-500:]
        if isinstance(event, ProgressEvent) and training is not None:
            training.epoch = event.epoch
            training.total_epochs = event.total_epochs
            training.step = event.step
            training.total_steps = event.total_steps
            training.loss = event.loss
            training.sparkline_values.append(event.loss)
            training.sparkline_values = training.sparkline_values[-16:]
            training.sparkline = ""
            if not training.loss_first:
                training.loss_first = event.loss
            training.loss_last = event.loss
            training.psnr = event.psnr
            training.baseline_psnr = event.baseline_psnr
            training.delta = event.delta
            training.speed = event.speed
            training.eta_seconds = event.eta
            training.stage = event.stage
            training.stage_count = event.stage_count
            training.stage_label = event.stage_label
            training.memory_used_gb = event.memory_used_gb
            training.memory_total_gb = event.memory_total_gb
            training.batch = event.batch
            training.crop = event.crop
            self._update_dataset_progress(training, event.epoch, event.total_epochs)
        elif isinstance(event, EpochFinished) and training is not None:
            training.epoch = event.epoch
            training.total_epochs = event.total_epochs
            training.step = event.step
            training.total_steps = event.total_steps
            training.loss = event.loss
            training.psnr = event.psnr
            training.baseline_psnr = event.baseline_psnr
            training.delta = event.delta
            training.lr = getattr(event, "lr", 1e-3)
            training.speed = event.speed
            training.eta_seconds = event.eta
            training.stage = event.stage
            training.stage_label = event.stage_label
            training.memory_used_gb = event.memory_used_gb
            training.memory_total_gb = event.memory_total_gb
            training.batch = event.batch
            training.crop = event.crop
            self._update_dataset_progress(training, event.epoch, event.total_epochs)
        elif isinstance(event, RunFinished) and training is not None:
            status_map = {
                "done": "done",
                "failed": "failed",
                "skipped": "skipped",
                "stopped": "queued",
            }
            for row in training.datasets:
                if row.name == event.dataset:
                    row.status = status_map.get(event.status, event.status)
                    row.detail = (
                        f"{event.epochs_completed} ep" if event.status == "done" else event.reason
                    )

    @staticmethod
    def _update_dataset_progress(training: w.TrainingState, epoch: int, total: int) -> None:
        percent = int(round(100 * epoch / total)) if total else 0
        for row in training.datasets:
            if row.name == training.dataset:
                row.status = "training"
                row.detail = f"{percent}%"

    def _handle_training_done(self, results: list[loop.TrainResult]) -> None:
        self.running = False
        self._training_elapsed = time.monotonic() - self._training_started
        self.state.last_results = results
        if self.state.training is not None:
            self.state.training.elapsed_seconds = self._training_elapsed
        rows = [self._done_row(result) for result in results]
        self.state.done = w.DoneState(rows=rows, selected=0, ascii_mode=self.state.ascii_mode)
        if self.exit_after_stop:
            self.exit(130)
            return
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
