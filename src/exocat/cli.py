"""Command-line entry point for ExoCat."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import signal
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

from exocat import __version__, gpu, vgg
from exocat.config import (
    Settings,
    apply_cli_overrides,
    newest_run_record,
    parse_gpu,
    validate_resume_change,
)
from exocat.data import shots
from exocat.data.dataset import InspectEntry, inspect_datasets
from exocat.errors import ConfigError, ExoCatError
from exocat.events import (
    ChannelsReported,
    DatasetScanned,
    ErrorEvent,
    LogEvent,
    RunFinished,
    WarningEvent,
)
from exocat.export.torchscript import probe_export_env
from exocat.training import checkpoint, dist
from exocat.training.loop import TrainResult, resume_dataset, train_dataset
from exocat.training.runner import WorkerJob, job_gpu_preference, run_scheduled_jobs
from exocat.ui.plain import PlainReporter

TRAIN_SETTING_FLAGS = (
    "epochs",
    "checkpoint_interval",
    "metrics_interval",
    "model_size",
    "batch_size",
    "crop_size",
    "loss_domain",
    "symlog_b",
    "perceptual_loss",
    "perceptual_weights",
    "ema",
    "resolution_stages",
    "cache",
    "augmentations",
    "seed",
    "device",
    "gpu",
    "quality_threshold",
    "residual",
)


def _add_common(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    def default(value: Any) -> Any:
        return argparse.SUPPRESS if suppress_defaults else value

    parser.add_argument("--no-tui", action="store_true", default=default(False))
    parser.add_argument("--json", action="store_true", default=default(False))
    parser.add_argument("--no-color", action="store_true", default=default(False))
    parser.add_argument("--ascii", action="store_true", default=default(False))


def _add_setting_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--metrics-interval", type=int, default=None)
    parser.add_argument("--model-size", choices=["auto", "S", "M", "L"], default=None)
    parser.add_argument("--batch-size", default=None)
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument("--loss-domain", choices=["symlog", "linear"], default=None)
    parser.add_argument("--symlog-b", type=float, default=None)
    parser.add_argument("--perceptual-loss", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--perceptual-weights", default=None)
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resolution-stages", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--augmentations", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default=None)
    parser.add_argument("--gpu", metavar="auto|N", default=None)
    parser.add_argument("--quality-threshold", type=float, default=None)
    parser.add_argument("--residual", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--channel-class",
        action="append",
        metavar="NAME=CLASS",
        default=None,
    )


def build_parser() -> argparse.ArgumentParser:
    common_main = argparse.ArgumentParser(add_help=False)
    _add_common(common_main, suppress_defaults=False)
    common_sub = argparse.ArgumentParser(add_help=False)
    _add_common(common_sub, suppress_defaults=True)
    parser = argparse.ArgumentParser(prog="exocat", parents=[common_main])
    parser.add_argument("--version", action="version", version=f"exocat {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("doctor", parents=[common_sub])

    subparsers.add_parser("inspect", parents=[common_sub])

    train_parser = subparsers.add_parser("train", parents=[common_sub])
    _add_setting_flags(train_parser)
    train_parser.add_argument("--only", default=None, metavar="DATASET")
    train_parser.add_argument("--rebuild-cache", action="store_true")

    resume_parser = subparsers.add_parser("resume", parents=[common_sub])
    resume_parser.add_argument("dataset", nargs="?")
    resume_parser.add_argument("--all", dest="resume_all", action="store_true")
    resume_parser.add_argument("--epochs", type=int, default=None)
    resume_parser.add_argument("--checkpoint-interval", type=int, default=None)
    resume_parser.add_argument("--gpu", metavar="auto|N", default=None)
    resume_parser.add_argument("--rebuild-cache", action="store_true")

    predict_parser = subparsers.add_parser("predict", parents=[common_sub])
    predict_parser.add_argument("dataset")

    verify_parser = subparsers.add_parser("verify", parents=[common_sub])
    verify_parser.add_argument("dataset")

    return parser


def _work_dir() -> Path:
    return Path.cwd() / "_work"


def _valid_dataset_name(name: str) -> bool:
    return (
        bool(name)
        and name not in {".", ".."}
        and not name.startswith(".")
        and Path(name).name == name
    )


def _dataset_dir(name: str) -> Path | None:
    if not _valid_dataset_name(name):
        return None
    candidate = _work_dir() / name
    return candidate if candidate.is_dir() else None


def _make_reporter(args: argparse.Namespace) -> PlainReporter:
    return PlainReporter(
        json_mode=bool(getattr(args, "json", False)),
        no_color=bool(getattr(args, "no_color", False)),
    )


def _documented_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _doctor(args: argparse.Namespace, reporter: PlainReporter) -> int:
    import OpenImageIO as oiio
    import torch

    reporter(
        LogEvent(tag="doctor", message=f"exocat {__version__}, python {platform.python_version()}")
    )
    reporter(
        LogEvent(
            tag="doctor",
            message=f"torch {torch.__version__}, device {_documented_device()}",
        )
    )
    reporter(
        LogEvent(
            tag="doctor",
            message=f"openimageio {oiio.VERSION_STRING}, ocio {'yes' if oiio.supportsOpenColorIO else 'no'}",
        )
    )
    pin_ok = False
    try:
        pin = probe_export_env()
        version = str(pin.get("torch", "unknown"))
        pin_ok = bool(pin.get("pin_ok", version.startswith("2.7.1")))
        reporter(
            LogEvent(
                tag="doctor", message=f"export pin torch {version} {'ok' if pin_ok else 'mismatch'}"
            )
        )
    except ExoCatError as exc:
        reporter(ErrorEvent(dataset="", message=exc.message, hint=exc.hint))
    datasets = shots.list_datasets(_work_dir())
    reporter(LogEvent(tag="doctor", message=f"datasets in _work: {len(datasets)}"))
    return 0 if pin_ok else 1


def _emit_inspect(entries: list[InspectEntry], reporter: PlainReporter) -> None:
    if not entries:
        reporter(WarningEvent(dataset="", message="no datasets in _work"))
        return
    for entry in entries:
        if entry.status == "empty":
            reporter(WarningEvent(dataset=entry.name, message="empty, skipped"))
            continue
        if entry.status == "failed":
            reporter(ErrorEvent(dataset=entry.name, message=entry.error or "failed"))
            continue
        reporter(
            DatasetScanned(
                dataset=entry.name,
                pairs=int(entry.pairs or 0),
                tests=int(entry.tests or 0),
                width=int(entry.width or 0),
                height=int(entry.height or 0),
                dtype=str(entry.dtype or ""),
            )
        )
        reporter(
            ChannelsReported(
                dataset=entry.name,
                channels_in=entry.channels_in,
                channels_out=entry.channels_out,
                norm_in=entry.norm_in,
                norm_out=entry.norm_out,
            )
        )
        for note in entry.notes:
            reporter(WarningEvent(dataset=entry.name, message=note))
        for side, ranges in (("in", entry.ranges_in), ("out", entry.ranges_out)):
            if ranges:
                text = ", ".join(
                    f"{name} {low:.4g}..{high:.4g}" for name, (low, high) in ranges.items()
                )
                reporter(LogEvent(tag="ranges", message=f"{side} {text}"))


def _inspect(args: argparse.Namespace, reporter: PlainReporter) -> int:
    entries = inspect_datasets(_work_dir())
    _emit_inspect(entries, reporter)
    return 0


def _parse_channel_classes(values: list[str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in values or []:
        if "=" not in item:
            raise ConfigError(f"channel class must look like NAME=CLASS, got {item!r}")
        name, cls = item.split("=", 1)
        if not name or cls not in {"colour", "matte", "data"}:
            raise ConfigError(f"invalid channel class {item!r}")
        result[name] = cls
    return result


def _setting_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for name in TRAIN_SETTING_FLAGS:
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    classes = _parse_channel_classes(getattr(args, "channel_class", None))
    if classes:
        overrides["channel_classes"] = classes
    return overrides


def _sigint_handler(
    stop_event: threading.Event,
    active_processes: list[Any] | None = None,
):
    state = {"count": 0}

    def handler(_signum, _frame):
        state["count"] += 1
        if state["count"] == 1:
            stop_event.set()
        else:
            for process in list(active_processes or []):
                with contextlib.suppress(Exception):
                    process.terminate()
            os._exit(130)

    return handler


def _summary(
    results: list[TrainResult],
    reporter: PlainReporter,
    *,
    forced_stopped: bool = False,
) -> int:
    done = sum(1 for r in results if r.status == "done")
    failed = sum(1 for r in results if r.status == "failed")
    skipped = sum(1 for r in results if r.status == "skipped")
    stopped = sum(1 for r in results if r.status == "stopped")
    reporter(
        LogEvent(
            tag="summary",
            message=f"{done} done, {failed} failed, {skipped} skipped, {stopped} stopped",
        )
    )
    for result in results:
        if result.status in {"failed", "skipped"}:
            reason = result.error.message if result.error is not None else result.message
            reporter(LogEvent(tag="summary", message=f"{result.status} {result.dataset}: {reason}"))
    if failed:
        return 1
    if stopped or forced_stopped:
        return 130
    return 0


def _prepare_train_jobs(
    selected: list[Path],
    overrides: dict[str, Any],
    reporter: PlainReporter,
    *,
    rebuild_cache: bool,
) -> tuple[dict[str, TrainResult], list[WorkerJob]]:
    results: dict[str, TrainResult] = {}
    jobs: list[WorkerJob] = []
    for dataset_dir in selected:
        name = dataset_dir.name
        if shots.dataset_root_status(dataset_dir) == "empty":
            reporter(WarningEvent(dataset=name, message="no EXR files, skipped"))
            reporter(RunFinished(dataset=name, status="skipped", reason="no EXR files"))
            results[name] = TrainResult(dataset=name, status="skipped", message="no EXR files")
            continue
        newest = newest_run_record(dataset_dir / "output", name)
        base = newest[0].settings if newest is not None else Settings()
        try:
            settings = apply_cli_overrides(base, overrides)
        except ConfigError as exc:
            reporter(ErrorEvent(dataset=name, message=exc.message, hint=exc.hint))
            reporter(RunFinished(dataset=name, status="failed", reason=exc.message))
            results[name] = TrainResult(
                dataset=name,
                status="failed",
                error=exc,
                message=exc.message,
            )
            continue
        settings, perceptual_warning = vgg.apply_perceptual_fallback(settings)
        if perceptual_warning:
            reporter(WarningEvent(dataset=name, message=perceptual_warning))
        jobs.append(
            WorkerJob(
                dataset=name,
                dataset_dir=dataset_dir,
                settings=settings,
                gpu_preference=job_gpu_preference(settings),
                rebuild_cache=rebuild_cache,
            )
        )
    return results, jobs


def _run_sequential_jobs(
    jobs: list[WorkerJob],
    reporter: PlainReporter,
    stop_event: threading.Event,
) -> dict[str, TrainResult]:
    results: dict[str, TrainResult] = {}
    for job in jobs:
        if stop_event.is_set():
            reason = "not started (stopped)"
            reporter(WarningEvent(dataset=job.dataset, message=reason))
            reporter(RunFinished(dataset=job.dataset, status="skipped", reason=reason))
            results[job.dataset] = TrainResult(
                dataset=job.dataset,
                status="skipped",
                message=reason,
            )
            continue
        if job.mode == "resume":
            results[job.dataset] = resume_dataset(
                job.dataset,
                job.dataset_dir,
                epochs=job.resume_epochs,
                checkpoint_interval=job.resume_interval,
                gpu=job.resume_gpu,
                emit=reporter,
                stop_event=stop_event,
                rebuild_cache=job.rebuild_cache,
            )
        else:
            results[job.dataset] = train_dataset(
                job.dataset,
                job.dataset_dir,
                job.settings if job.settings is not None else Settings(),
                emit=reporter,
                stop_event=stop_event,
                rebuild_cache=job.rebuild_cache,
            )
    return results


def _train(args: argparse.Namespace, reporter: PlainReporter) -> int:
    work_dir = _work_dir()
    all_datasets = shots.list_datasets(work_dir)
    if args.only:
        name = args.only
        selected = [p for p in all_datasets if p.name == name]
        if not selected:
            reporter(
                ErrorEvent(
                    dataset=name,
                    message=f"dataset {name!r} not found in _work",
                    hint="put the dataset folder into _work",
                )
            )
            reporter(
                RunFinished(
                    dataset=name, status="failed", reason=f"dataset {name!r} not found in _work"
                )
            )
            return 1
    else:
        selected = all_datasets
    if not selected:
        reporter(WarningEvent(dataset="", message="no datasets in _work"))
        return 0
    try:
        overrides = _setting_overrides(args)
        apply_cli_overrides(Settings(), overrides)
    except ConfigError as exc:
        reporter(ErrorEvent(dataset="", message=exc.message, hint=exc.hint))
        return 1
    stop_event = threading.Event()
    active_processes: list[Any] = []
    previous_handler = None
    try:
        previous_handler = signal.signal(
            signal.SIGINT,
            _sigint_handler(stop_event, active_processes),
        )
    except ValueError:  # pragma: no cover - not main thread
        previous_handler = None
    available_ids = [info.index for info in gpu.detect_cuda_gpus()]
    enabled_gpus = gpu.load_enabled_gpus(work_dir, available_ids) if available_ids else []
    use_scheduler = not dist.is_torchrun_env() and len(available_ids) >= 2
    try:
        results_map, jobs = _prepare_train_jobs(
            selected,
            overrides,
            reporter,
            rebuild_cache=bool(args.rebuild_cache),
        )
        if use_scheduler and jobs:
            scheduled = run_scheduled_jobs(
                jobs,
                enabled_gpus,
                emit=reporter,
                stop_event=stop_event,
                process_registry=active_processes,
            )
            results_map.update({result.dataset: result for result in scheduled})
        else:
            results_map.update(_run_sequential_jobs(jobs, reporter, stop_event))
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
    results = [results_map[path.name] for path in selected if path.name in results_map]
    return _summary(results, reporter, forced_stopped=stop_event.is_set())


def _resume(args: argparse.Namespace, reporter: PlainReporter) -> int:
    if getattr(args, "resume_all", False):
        if args.dataset:
            reporter(
                ErrorEvent(
                    dataset="",
                    message="use either `resume <dataset>` or `resume --all`",
                )
            )
            return 1
        return _resume_all(args, reporter)
    if not args.dataset:
        reporter(
            ErrorEvent(
                dataset="",
                message="usage: resume <dataset> | resume --all",
            )
        )
        return 1
    dataset_dir = _dataset_dir(args.dataset)
    if dataset_dir is None:
        reporter(
            ErrorEvent(
                dataset=args.dataset,
                message=f"dataset {args.dataset!r} not found in _work",
            )
        )
        return 1
    stop_event = threading.Event()
    previous_handler = None
    try:
        previous_handler = signal.signal(signal.SIGINT, _sigint_handler(stop_event))
    except ValueError:  # pragma: no cover - not main thread
        previous_handler = None
    try:
        result = resume_dataset(
            args.dataset,
            dataset_dir,
            epochs=args.epochs,
            checkpoint_interval=args.checkpoint_interval,
            gpu=args.gpu,
            emit=reporter,
            stop_event=stop_event,
            rebuild_cache=bool(args.rebuild_cache),
        )
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
    return _summary([result], reporter)


def _skip_resume_all_dataset(
    reporter: PlainReporter,
    results_map: dict[str, TrainResult],
    name: str,
    reason: str,
) -> None:
    reporter(WarningEvent(dataset=name, message=reason))
    reporter(RunFinished(dataset=name, status="skipped", reason=reason))
    results_map[name] = TrainResult(dataset=name, status="skipped", message=reason)


def _prepare_resume_all_jobs(
    args: argparse.Namespace,
    all_datasets: list[Path],
    reporter: PlainReporter,
) -> tuple[dict[str, TrainResult], list[WorkerJob]]:
    results_map: dict[str, TrainResult] = {}
    jobs: list[WorkerJob] = []
    for dataset_dir in all_datasets:
        name = dataset_dir.name
        found = newest_run_record(dataset_dir / "output", name)
        if found is None:
            _skip_resume_all_dataset(reporter, results_map, name, "no run record")
            continue
        record, _record_path = found
        pair = checkpoint.latest_checkpoint(dataset_dir / "output", record.suffix)
        if pair is None:
            _skip_resume_all_dataset(reporter, results_map, name, "no checkpoint")
            continue
        try:
            current_epoch = int(json.loads(pair[0].read_text())["epoch"])
        except Exception:
            current_epoch = record.epochs_completed
        epochs = (
            int(args.epochs)
            if args.epochs is not None
            else max(record.settings.epochs, current_epoch + 1)
        )
        interval = (
            int(args.checkpoint_interval)
            if args.checkpoint_interval is not None
            else record.settings.checkpoint_interval
        )
        gpu_value = parse_gpu(args.gpu) if args.gpu is not None else record.settings.gpu
        candidate = replace(
            record.settings,
            epochs=epochs,
            checkpoint_interval=interval,
            gpu=gpu_value,
        )
        try:
            validate_resume_change(record.settings, candidate, current_epoch)
        except ConfigError as exc:
            reporter(ErrorEvent(dataset=name, message=exc.message, hint=exc.hint))
            reporter(RunFinished(dataset=name, status="failed", reason=exc.message))
            results_map[name] = TrainResult(
                dataset=name, status="failed", error=exc, message=exc.message
            )
            continue
        effective = replace(candidate, device=record.device or candidate.device)
        jobs.append(
            WorkerJob(
                dataset=name,
                dataset_dir=dataset_dir,
                mode="resume",
                gpu_preference=job_gpu_preference(effective),
                rebuild_cache=bool(args.rebuild_cache),
                resume_epochs=epochs,
                resume_interval=interval,
                resume_gpu=gpu_value,
            )
        )
    return results_map, jobs


def _resume_all(args: argparse.Namespace, reporter: PlainReporter) -> int:
    work_dir = _work_dir()
    all_datasets = shots.list_datasets(work_dir)
    if not all_datasets:
        reporter(WarningEvent(dataset="", message="no datasets in _work"))
        return 0
    stop_event = threading.Event()
    active_processes: list[Any] = []
    previous_handler = None
    try:
        previous_handler = signal.signal(
            signal.SIGINT,
            _sigint_handler(stop_event, active_processes),
        )
    except ValueError:  # pragma: no cover - not main thread
        previous_handler = None
    results_map, jobs = _prepare_resume_all_jobs(args, all_datasets, reporter)
    available_ids = [info.index for info in gpu.detect_cuda_gpus()]
    enabled_gpus = gpu.load_enabled_gpus(work_dir, available_ids) if available_ids else []
    use_scheduler = not dist.is_torchrun_env() and len(available_ids) >= 2
    try:
        if use_scheduler and jobs:
            scheduled = run_scheduled_jobs(
                jobs,
                enabled_gpus,
                emit=reporter,
                stop_event=stop_event,
                process_registry=active_processes,
            )
            results_map.update({result.dataset: result for result in scheduled})
        elif jobs:
            results_map.update(_run_sequential_jobs(jobs, reporter, stop_event))
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
    results = [results_map[path.name] for path in all_datasets if path.name in results_map]
    return _summary(results, reporter, forced_stopped=stop_event.is_set())


def _default_command(args: argparse.Namespace, reporter: PlainReporter) -> int:
    if bool(getattr(args, "no_tui", False)) or bool(getattr(args, "json", False)):
        reporter.write_raw(
            "exocat: interactive TUI disabled; use one of: doctor, inspect, train, resume, predict, verify"
        )
        return 0
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        reporter.write_raw(
            "exocat: not a terminal; use one of: doctor, inspect, train, resume, predict, verify"
        )
        return 0
    from exocat.ui.tui.app import run_tui

    return run_tui(
        work_dir=_work_dir(),
        no_color=bool(getattr(args, "no_color", False)),
        ascii_mode=bool(getattr(args, "ascii", False)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reporter = _make_reporter(args)
    try:
        if args.command == "doctor":
            return _doctor(args, reporter)
        if args.command == "inspect":
            return _inspect(args, reporter)
        if args.command == "train":
            return _train(args, reporter)
        if args.command == "resume":
            return _resume(args, reporter)
        if args.command == "predict":
            from exocat.predict import run_predict_cli

            return run_predict_cli(args.dataset, reporter=reporter, work_dir=_work_dir())
        if args.command == "verify":
            from exocat.export.verify import run_verify_cli

            return run_verify_cli(args.dataset, reporter=reporter, work_dir=_work_dir())
        return _default_command(args, reporter)
    except ExoCatError as exc:
        reporter(ErrorEvent(dataset="", message=exc.message, hint=exc.hint))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
