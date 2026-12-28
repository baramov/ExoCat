"""Public training and resume entry points."""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from exocat import gpu as gpu_config
from exocat import vgg
from exocat.config import (
    RunRecord,
    Settings,
    apply_cli_overrides,
    load_dataset_settings,
    newest_run_record,
    parse_gpu,
    record_filename,
    save_dataset_settings,
    validate_resume_change,
)
from exocat.contract import format_timestamp
from exocat.data.cache import FrameCache, estimate_cache_bytes
from exocat.data.dataset import CropLoader, DatasetScan
from exocat.errors import ConfigError, DataError, DatasetError, ExoCatError
from exocat.events import ErrorEvent, RunFinished
from exocat.gpu import device_label
from exocat.models.wrapper import ModelSpec
from exocat.training import checkpoint, dist
from exocat.training.auto import resolve_auto, resolve_device
from exocat.training.losses import LossComputer, PerceptualLoss
from exocat.training.metrics import MetricEvaluator, choose_metric_crops
from exocat.training.preview import ViewTransform, detect_view_transform
from exocat.training.scheduler import check_gpu_preference
from exocat.training.session import (  # re-exported public helpers
    BASE_LR,
    EMA_DECAY,
    Emitter,
    _amp_config,
    _amp_from_metadata,
    _device_kind,
    _early_failure,
    _emit_initial_events,
    _fail_session,
    _init_ema,
    _log,
    _noop_emit,
    _run_loop,
    _seed_everything,
    _Session,
)
from exocat.training.session import TrainResult as TrainResult
from exocat.training.session import learning_rate_at as learning_rate_at
from exocat.training.session import memory_snapshot as memory_snapshot
from exocat.training.session import stage_for_step as stage_for_step


def _setup_cache(
    *,
    dataset: str,
    dataset_dir: Path,
    settings: Settings,
    scan: DatasetScan,
    rebuild_cache: bool,
    ctx: dist.DistContext,
) -> tuple[CropLoader, list[str]]:
    if not settings.cache:
        return CropLoader(scan), []
    if ctx.world_size > 1 and not dist.is_main(ctx):
        dist.barrier(ctx)
        return CropLoader(scan, FrameCache(dataset_dir)), []
    files = (
        [pair.input_path for pair in scan.pairs]
        + [pair.gt_path for pair in scan.pairs]
        + list(scan.test_files)
    )
    try:
        required = estimate_cache_bytes(files)
    except DataError as exc:
        raise DatasetError(dataset, exc.message) from exc
    logs = [f"{len(files)} frames, {required / 1e9:.2f} GB required"]
    cache = FrameCache(dataset_dir)
    if not cache.is_valid(files) or rebuild_cache:
        logs.append("building decoded frame cache")
        cache.prepare(files, rebuild=rebuild_cache)
        logs.append(f"cache built: {len(files)} frames")
    if ctx.world_size > 1:
        dist.barrier(ctx)
    return CropLoader(scan, cache), logs


def _build_model_spec(settings: Settings, scan: DatasetScan) -> ModelSpec:
    return ModelSpec(
        size=settings.model_size,
        cin=len(scan.channels_in),
        cout=len(scan.channels_out),
        norm_in=[float(scan.norm_in[name]) for name in scan.channels_in],
        norm_out=[float(scan.norm_out[name]) for name in scan.channels_out],
        residual=scan.residual,
        residual_map=list(scan.residual_map) if scan.residual else [],
    )


def _build_criterion(settings: Settings, scan: DatasetScan, device: str) -> LossComputer:
    perceptual = None
    if settings.perceptual_loss:
        weights_path = vgg.resolve_weights_path(settings)
        perceptual = PerceptualLoss(str(weights_path), device)
    return LossComputer(
        domain=settings.loss_domain,
        symlog_b=settings.symlog_b,
        matte_mask_out=scan.matte_mask_out,
        colour_mask_out=scan.colour_mask_out,
        perceptual=perceptual,
    )


def _build_session(
    *,
    dataset: str,
    dataset_dir: Path,
    settings: Settings,
    scan: DatasetScan,
    record: RunRecord,
    record_path: Path,
    log_path: Path,
    metrics_path: Path,
    ctx: dist.DistContext,
    emit: Emitter,
    stop_event: threading.Event,
    rebuild_cache: bool,
    start_epoch: int,
    steps_done: int,
    model: nn.Module | None,
    ema_model: nn.Module | None,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    amp: dict[str, Any],
    ema_state: dict[str, Any],
    spec: ModelSpec,
    view: ViewTransform,
    started: float,
) -> _Session:
    device = torch.device(ctx.device)
    if model is None:
        model = spec.build().to(device)
        model.train()
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR)
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=bool(amp["enabled"]))
    train_model = dist.wrap_model(model, ctx)
    criterion = _build_criterion(settings, scan, ctx.device)
    metric_crops = choose_metric_crops(
        len(scan.pairs),
        scan.width,
        scan.height,
        settings.crop_size,
        settings.seed,
    )
    loader, startup_logs = _setup_cache(
        dataset=dataset,
        dataset_dir=dataset_dir,
        settings=settings,
        scan=scan,
        rebuild_cache=rebuild_cache,
        ctx=ctx,
    )
    metric_evaluator = MetricEvaluator(
        dataset=scan,
        loader=loader,
        crops=metric_crops,
        device=device,
    )
    return _Session(
        dataset=dataset,
        output_dir=dataset_dir / "output",
        suffix=record.suffix,
        record=record,
        record_path=record_path,
        log_path=log_path,
        metrics_path=metrics_path,
        settings=settings,
        scan=scan,
        loader=loader,
        spec=spec,
        model=model,
        train_model=train_model,
        ema_model=ema_model,
        optimizer=optimizer,
        scaler=scaler,
        amp=amp,
        device_type=device.type,
        device=device,
        ctx=ctx,
        criterion=criterion,
        metric_crops=metric_crops,
        metric_evaluator=metric_evaluator,
        start_epoch=start_epoch,
        target_epochs=settings.epochs,
        steps_done=steps_done,
        ema_state=ema_state,
        view=view,
        emit=emit,
        stop_event=stop_event,
        started=started,
        startup_logs=startup_logs,
    )


def _scan_dataset_coordinated(
    dataset: str,
    dataset_dir: Path,
    settings: Settings,
    ctx: dist.DistContext,
) -> DatasetScan:
    if ctx.world_size <= 1:
        return DatasetScan.scan(dataset, dataset_dir, settings=settings, prepare=True)
    if dist.is_main(ctx):
        scan = DatasetScan.scan(dataset, dataset_dir, settings=settings, prepare=True)
        dist.barrier(ctx)
        return scan
    dist.barrier(ctx)
    return DatasetScan.scan(dataset, dataset_dir, settings=settings, prepare=False)


def _check_gpu_selection(
    dataset_dir: Path,
    device_kind: str,
    gpu_preference: int | str,
    physical_gpu: int | None,
) -> None:
    if device_kind != "cuda" or physical_gpu is not None or dist.is_torchrun_env():
        return
    infos = gpu_config.detect_cuda_gpus()
    available = [info.index for info in infos]
    if not available:
        try:
            import torch

            if torch.cuda.is_available():
                available = list(range(int(torch.cuda.device_count())))
        except Exception:
            available = []
    enabled = gpu_config.load_enabled_gpus(dataset_dir.parent, available)
    reason = check_gpu_preference(device_kind, gpu_preference, enabled)
    if reason is not None:
        raise ConfigError(
            reason,
            hint="enable the GPU in the Select GPU menu or choose an enabled GPU in SETUP",
        )


def _create_output_paths(dataset_dir: Path) -> Path:
    output_dir = dataset_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_created_session(
    session: _Session,
    *,
    warnings: list[str],
    moved: int,
) -> TrainResult:
    try:
        _emit_initial_events(session, warnings=warnings, moved_count=moved)
        for message in session.startup_logs:
            _log(session, "cache", message)
        return _run_loop(session)
    except ExoCatError as exc:
        return _fail_session(session, exc)
    except Exception as exc:  # pragma: no cover - unexpected boundary
        wrapped = DatasetError(session.dataset, f"{type(exc).__name__}: {exc}")
        return _fail_session(session, wrapped)
    finally:
        dist.cleanup(session.ctx)


def _fail_after_record(
    dataset: str,
    record: RunRecord,
    record_path: Path,
    exc: ExoCatError,
    emit: Emitter,
    ctx: dist.DistContext,
) -> TrainResult:
    record.status = "failed"
    record.extra["error"] = {"message": exc.message, "hint": exc.hint}
    if dist.is_main(ctx):
        record.save(record_path)
        emit(ErrorEvent(dataset=dataset, message=exc.message, hint=exc.hint))
        emit(RunFinished(dataset=dataset, status="failed", reason=exc.message))
    dist.cleanup(ctx)
    return TrainResult(dataset=dataset, status="failed", error=exc, message=exc.message)


def train_dataset(
    dataset: str,
    dataset_dir: Path,
    settings: Settings,
    *,
    emit: Emitter | None = None,
    stop_event: threading.Event | None = None,
    rebuild_cache: bool = False,
    physical_gpu: int | None = None,
) -> TrainResult:
    emitter = emit or _noop_emit
    stopper = stop_event or threading.Event()
    try:
        settings.validate()
        settings, perceptual_warning = vgg.apply_perceptual_fallback(settings)
        requested_kind = resolve_device(settings.device)
        _check_gpu_selection(dataset_dir, requested_kind, settings.gpu, physical_gpu)
        ctx = dist.init_distributed(
            settings.device,
            gpu=settings.gpu,
            physical_gpu=physical_gpu,
        )
        scan = _scan_dataset_coordinated(dataset, dataset_dir, settings, ctx)
        effective = settings
        auto_probe: dict[str, Any] = {}
        if settings.model_size == "auto" or settings.batch_size == "auto":
            auto_result = resolve_auto(
                settings,
                cin=len(scan.channels_in),
                cout=len(scan.channels_out),
                crop=settings.crop_size,
                device=ctx.device,
                max_batch=len(scan.pairs),
            )
            auto_probe = dict(auto_result.probe)
            effective = replace(
                settings,
                model_size=auto_result.model_size,
                batch_size=auto_result.batch_size,
            )
        effective = replace(effective, device=_device_kind(ctx.device))
        effective.validate()
        if dist.is_main(ctx):
            with contextlib.suppress(OSError, ConfigError):
                save_dataset_settings(dataset_dir, settings)
        output_dir = _create_output_paths(dataset_dir)
        suffix = RunRecord.next_suffix(output_dir, format_timestamp())
        record_path = output_dir / record_filename(dataset, suffix)
        view = detect_view_transform()
        amp = _amp_config(ctx.device)
        record = RunRecord.create(
            dataset=dataset,
            suffix=suffix,
            settings=effective,
            channels_in=scan.channels_in,
            channels_out=scan.channels_out,
            norm_in=scan.norm_in,
            norm_out=scan.norm_out,
            versions=checkpoint.collect_versions(),
            device=_device_kind(ctx.device),
            view_transform=view.label,
            gpu=ctx.gpu,
        )
        if auto_probe:
            record.extra["probe"] = auto_probe
        if dist.is_main(ctx):
            record.save(record_path)
        log_path = output_dir / f"train_{suffix}.log"
        metrics_path = output_dir / f"metrics_{suffix}.csv"
        try:
            _seed_everything(effective.seed)
            spec = _build_model_spec(effective, scan)
            device = torch.device(ctx.device)
            model = spec.build().to(device)
            model.train()
            ema_model, ema_state = _init_ema(effective, model)
            session = _build_session(
                dataset=dataset,
                dataset_dir=dataset_dir,
                settings=effective,
                scan=scan,
                record=record,
                record_path=record_path,
                log_path=log_path,
                metrics_path=metrics_path,
                ctx=ctx,
                emit=emitter,
                stop_event=stopper,
                rebuild_cache=rebuild_cache,
                start_epoch=1,
                steps_done=0,
                model=model,
                ema_model=ema_model,
                optimizer=None,
                scaler=None,
                amp=amp,
                ema_state=ema_state,
                spec=spec,
                view=view,
                started=time.monotonic(),
            )
        except ExoCatError as exc:
            return _fail_after_record(dataset, record, record_path, exc, emitter, ctx)
        except Exception as exc:  # pragma: no cover - unexpected boundary
            wrapped = DatasetError(dataset, f"{type(exc).__name__}: {exc}")
            return _fail_after_record(dataset, record, record_path, wrapped, emitter, ctx)
        warnings = list(scan.warnings)
        if perceptual_warning:
            warnings.insert(0, perceptual_warning)
        return _run_created_session(session, warnings=warnings, moved=scan.moved_count)
    except ExoCatError as exc:
        return _early_failure(dataset, exc, emitter)
    except Exception as exc:  # pragma: no cover - unexpected boundary
        return _early_failure(
            dataset, DatasetError(dataset, f"{type(exc).__name__}: {exc}"), emitter
        )


def _resume_validate(
    record: RunRecord,
    epochs: int | None,
    checkpoint_interval: int | None,
    current_epoch: int,
    gpu: int | str | None = None,
) -> Settings:
    overrides: dict[str, Any] = {
        "epochs": int(epochs) if epochs is not None else record.settings.epochs,
        "checkpoint_interval": (
            int(checkpoint_interval)
            if checkpoint_interval is not None
            else record.settings.checkpoint_interval
        ),
    }
    if gpu is not None:
        overrides["gpu"] = gpu
    candidate = apply_cli_overrides(record.settings, overrides)
    return validate_resume_change(record.settings, candidate, current_epoch)


def _prepare_resume_scan(
    dataset: str,
    dataset_dir: Path,
    record: RunRecord,
    restored_epoch: int,
    epochs: int | None,
    checkpoint_interval: int | None,
    ctx: dist.DistContext,
    gpu: int | str | None = None,
) -> tuple[Settings, DatasetScan]:
    settings = _resume_validate(record, epochs, checkpoint_interval, restored_epoch, gpu)
    scan = _scan_dataset_coordinated(dataset, dataset_dir, settings, ctx)
    if scan.channels_in != record.channels_in or scan.channels_out != record.channels_out:
        raise DatasetError(
            dataset,
            "dataset channels changed since the run started",
            hint="start a new training run instead of resuming",
        )
    for name in scan.channels_in:
        scan.norm_in[name] = float(record.norm_in.get(name, scan.norm_in[name]))
    for name in scan.channels_out:
        scan.norm_out[name] = float(record.norm_out.get(name, scan.norm_out[name]))
    return settings, scan


def resume_dataset(
    dataset: str,
    dataset_dir: Path,
    *,
    epochs: int | None = None,
    checkpoint_interval: int | None = None,
    gpu: int | str | None = None,
    emit: Emitter | None = None,
    stop_event: threading.Event | None = None,
    rebuild_cache: bool = False,
    physical_gpu: int | None = None,
) -> TrainResult:
    emitter = emit or _noop_emit
    stopper = stop_event or threading.Event()
    output_dir = dataset_dir / "output"
    found = newest_run_record(output_dir, dataset)
    if found is None:
        return _early_failure(
            dataset,
            ConfigError(
                f"no run record found for {dataset}",
                hint="train the dataset before resuming it",
            ),
            emitter,
        )
    record, record_path = found
    suffix = record.suffix
    pair = checkpoint.latest_checkpoint(output_dir, suffix)
    if pair is None:
        return _early_failure(
            dataset,
            ConfigError(
                f"no checkpoint found for {dataset} run {suffix}",
                hint="check the output folder of the dataset",
            ),
            emitter,
        )
    try:
        requested_gpu = record.settings.gpu if gpu is None else parse_gpu(gpu)
        requested_kind = resolve_device(record.settings.device)
        _check_gpu_selection(dataset_dir, requested_kind, requested_gpu, physical_gpu)
        ctx = dist.init_distributed(
            record.settings.device,
            gpu=requested_gpu,
            physical_gpu=physical_gpu,
        )
    except ExoCatError as exc:
        return _early_failure(dataset, exc, emitter)
    try:
        restored = checkpoint.restore_checkpoint(pair[0], device=ctx.device)
        settings, scan = _prepare_resume_scan(
            dataset,
            dataset_dir,
            record,
            restored.epoch,
            epochs,
            checkpoint_interval,
            ctx,
            requested_gpu,
        )
        record.record_resume(settings.epochs, settings.checkpoint_interval, new_gpu=settings.gpu)
        record.status = "running"
        record.settings = settings
        record.device = _device_kind(ctx.device)
        record.gpu = ctx.gpu
        if dist.is_main(ctx):
            record.save(record_path)
            saved = load_dataset_settings(dataset_dir)
            persisted = (
                replace(
                    saved,
                    epochs=settings.epochs,
                    checkpoint_interval=settings.checkpoint_interval,
                    gpu=settings.gpu,
                )
                if saved is not None
                else settings
            )
            with contextlib.suppress(OSError, ConfigError):
                save_dataset_settings(dataset_dir, persisted)
        _seed_everything(settings.seed)
        log_path = output_dir / f"train_{suffix}.log"
        metrics_path = output_dir / f"metrics_{suffix}.csv"
        amp = _amp_from_metadata(restored.metadata)
        ema_state = (
            dict(restored.ema_state)
            if restored.ema_state
            else {
                "enabled": settings.ema,
                "decay": EMA_DECAY,
                "started": False,
                "updates": 0,
            }
        )
        view = detect_view_transform()
        session = _build_session(
            dataset=dataset,
            dataset_dir=dataset_dir,
            settings=settings,
            scan=scan,
            record=record,
            record_path=record_path,
            log_path=log_path,
            metrics_path=metrics_path,
            ctx=ctx,
            emit=emitter,
            stop_event=stopper,
            rebuild_cache=rebuild_cache,
            start_epoch=restored.epoch + 1,
            steps_done=restored.step,
            model=restored.model.train(),
            ema_model=restored.ema_model,
            optimizer=restored.optimizer,
            scaler=restored.scaler,
            amp=amp,
            ema_state=ema_state,
            spec=restored.spec,
            view=view,
            started=time.monotonic(),
        )
        try:
            _log(session, "device", device_label(record.device, record.gpu))
            _log(
                session,
                "resume",
                f"continuing epoch {restored.epoch} -> {settings.epochs} ({suffix})",
            )
            for message in session.startup_logs:
                _log(session, "cache", message)
            return _run_loop(session)
        except ExoCatError as exc:
            return _fail_session(session, exc)
        finally:
            dist.cleanup(session.ctx)
    except ExoCatError as exc:
        dist.cleanup(ctx)
        return _early_failure(dataset, exc, emitter)
    except Exception as exc:  # pragma: no cover - unexpected boundary
        dist.cleanup(ctx)
        return _early_failure(
            dataset, DatasetError(dataset, f"{type(exc).__name__}: {exc}"), emitter
        )
