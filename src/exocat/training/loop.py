"""Training loop, epoch scheduling, checkpoints, resume and event emission."""

from __future__ import annotations

import contextlib
import copy
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

from exocat.config import (
    RunRecord,
    Settings,
    newest_run_record,
    record_filename,
    validate_resume_change,
)
from exocat.contract import format_timestamp
from exocat.data.augment import SpatialChoice, apply_exposure, apply_spatial, sample_exposure_factor
from exocat.data.cache import FrameCache, estimate_cache_bytes
from exocat.data.dataset import CropLoader, DatasetScan
from exocat.errors import ConfigError, DataError, DatasetError, ExoCatError
from exocat.events import (
    ChannelsReported,
    CheckpointSaved,
    DatasetScanned,
    EpochFinished,
    ErrorEvent,
    Event,
    InputMoved,
    LogEvent,
    ModelSelected,
    PreviewSaved,
    ProgressEvent,
    RunFinished,
    TrainingConfig,
    WarningEvent,
    format_log_lines,
)
from exocat.models.wrapper import ModelSpec
from exocat.training import checkpoint, dist
from exocat.training.auto import is_oom_error, reduce_batch, resolve_auto
from exocat.training.losses import LossComputer, PerceptualLoss
from exocat.training.metrics import (
    MetricCrop,
    append_metrics_row,
    choose_metric_crops,
    evaluate_metrics,
    quality_warning,
)
from exocat.training.preview import (
    ViewTransform,
    detect_view_transform,
    generate_contact_sheet,
    generate_test_previews,
)

BASE_LR = 1e-3
WARMUP_FRACTION = 0.05
GRAD_CLIP = 1.0
EMA_DECAY = 0.999
EMA_START_FRACTION = 0.1
STAGE_FRACTIONS = (0.3, 0.6)

Emitter = Callable[[Event], None]


def _noop_emit(event: Event) -> None:
    return None


@dataclass
class TrainResult:
    dataset: str
    status: str
    run_suffix: str | None = None
    run_record: Path | None = None
    final_model: Path | None = None
    epochs_completed: int = 0
    elapsed: float = 0.0
    metrics: dict[str, float] | None = None
    error: ExoCatError | None = None
    message: str = ""


def learning_rate_at(
    step: int,
    total_steps: int,
    *,
    base_lr: float = BASE_LR,
    warmup_fraction: float = WARMUP_FRACTION,
) -> float:
    if total_steps <= 0:
        return base_lr
    warmup_steps = max(1, int(math.ceil(total_steps * warmup_fraction)))
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return 0.0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def stage_for_step(step: int, total_steps: int, resolution_stages: bool) -> tuple[int, int, str]:
    if not resolution_stages or total_steps <= 0:
        return 3, 1, "full res"
    fraction = step / float(total_steps)
    if fraction < STAGE_FRACTIONS[0]:
        return 1, 4, "1/4 res"
    if fraction < STAGE_FRACTIONS[1]:
        return 2, 2, "1/2 res"
    return 3, 1, "full res"


def _device_kind(device: str) -> str:
    kind = torch.device(device).type
    if kind == "cuda":
        return "cuda"
    if kind == "mps":
        return "mps"
    return "cpu"


def _amp_config(device: str) -> dict[str, Any]:
    kind = _device_kind(device)
    if kind == "mps" and torch.backends.mps.is_available():
        return {
            "enabled": True,
            "dtype": "fp16",
            "dtype_torch": torch.float16,
            "device_type": "mps",
        }
    if kind == "cuda" and torch.cuda.is_available():
        use_bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        dtype_name = "bf16" if use_bf16 else "fp16"
        dtype_torch = torch.bfloat16 if use_bf16 else torch.float16
        return {
            "enabled": True,
            "dtype": dtype_name,
            "dtype_torch": dtype_torch,
            "device_type": "cuda",
        }
    return {"enabled": False, "dtype": "fp32", "dtype_torch": None, "device_type": "cpu"}


def _amp_from_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    amp = meta.get("amp", {})
    dtype_name = str(amp.get("dtype", "fp32"))
    mapping = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}
    return {
        "enabled": bool(amp.get("enabled", False)),
        "dtype": dtype_name,
        "dtype_torch": mapping.get(dtype_name),
        "device_type": str(amp.get("device_type", "cpu")),
    }


def memory_snapshot(device: torch.device) -> tuple[float, float]:
    process = psutil.Process()
    used = float(process.memory_info().rss)
    total = float(psutil.virtual_memory().total)
    if device.type == "cuda" and torch.cuda.is_available():
        used = float(torch.cuda.memory_allocated(device))
        total = float(torch.cuda.get_device_properties(device).total_memory)
    elif device.type == "mps":
        with contextlib.suppress(AttributeError, RuntimeError):
            used = float(torch.mps.driver_allocated_memory())
    return used / 1e9, total / 1e9


def _append_log_event(path: Path, event: Event) -> None:
    if isinstance(event, ProgressEvent):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = format_log_lines(event, width=88)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _emit(
    emit: Emitter,
    log_path: Path,
    ctx: dist.DistContext,
    event: Event,
) -> None:
    if not dist.is_main(ctx):
        return
    _append_log_event(log_path, event)
    emit(event)


@dataclass
class _Session:
    dataset: str
    output_dir: Path
    suffix: str
    record: RunRecord
    record_path: Path
    log_path: Path
    metrics_path: Path
    settings: Settings
    scan: DatasetScan
    loader: CropLoader
    spec: ModelSpec
    model: nn.Module
    train_model: nn.Module
    ema_model: nn.Module | None
    optimizer: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    amp: dict[str, Any]
    device_type: str
    device: torch.device
    ctx: dist.DistContext
    criterion: LossComputer
    metric_crops: list[MetricCrop]
    start_epoch: int
    target_epochs: int
    steps_done: int
    ema_state: dict[str, Any]
    view: ViewTransform
    emit: Emitter
    stop_event: threading.Event
    started: float
    startup_logs: list[str] = field(default_factory=list)
    last_metrics: dict[str, float] = field(default_factory=dict)
    step_times: list[float] = field(default_factory=list)
    epoch_stage: tuple[int, int, str] = (3, 1, "full res")
    epoch_lr: float = BASE_LR


def _emit_event(session: _Session, event: Event) -> None:
    _emit(session.emit, session.log_path, session.ctx, event)


def _log(session: _Session, tag: str, message: str, level: str = "info") -> None:
    _emit_event(session, LogEvent(tag=tag, message=message, level=level))


def _warn(session: _Session, message: str) -> None:
    _emit_event(session, WarningEvent(dataset=session.dataset, message=message))


def _error_event(session: _Session, exc: ExoCatError) -> None:
    _emit_event(
        session,
        ErrorEvent(
            dataset=session.dataset,
            message=exc.message,
            hint=exc.hint,
        ),
    )


def _save_record(record: RunRecord, path: Path) -> None:
    record.save(path)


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
        perceptual = PerceptualLoss(settings.perceptual_weights, device)
    return LossComputer(
        domain=settings.loss_domain,
        symlog_b=settings.symlog_b,
        matte_mask_out=scan.matte_mask_out,
        colour_mask_out=scan.colour_mask_out,
        perceptual=perceptual,
    )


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


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _epoch_plan(
    session: _Session,
    epoch: int,
) -> dict[int, tuple[int, int, bool, bool, bool, float]]:
    num_pairs = len(session.scan.pairs)
    rng = np.random.default_rng(session.settings.seed + epoch * 1000003)
    max_x = session.scan.width - session.settings.crop_size
    max_y = session.scan.height - session.settings.crop_size
    plan: dict[int, tuple[int, int, bool, bool, bool, float]] = {}
    for index in range(num_pairs):
        x = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        y = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        if session.settings.augmentations:
            spatial = SpatialChoice.sample(rng)
            factor = sample_exposure_factor(rng)
            plan[index] = (
                x,
                y,
                spatial.flip_h,
                spatial.flip_v,
                spatial.rot90,
                factor,
            )
        else:
            plan[index] = (x, y, False, False, False, 1.0)
    return plan


def _build_batch_arrays(
    session: _Session,
    indices: list[int],
    plan: dict[int, tuple[int, int, bool, bool, bool, float]],
    divisor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    colour_in = session.scan.colour_mask_in
    colour_out = session.scan.colour_mask_out
    for index in indices:
        x, y, flip_h, flip_v, rot90, factor = plan[index]
        input_crop, gt_crop = session.loader.load_pair(index, x, y, session.settings.crop_size)
        if flip_h or flip_v or rot90:
            input_crop, gt_crop = apply_spatial(input_crop, gt_crop, flip_h, flip_v, rot90)
        if factor != 1.0:
            input_crop, gt_crop = apply_exposure(
                input_crop,
                gt_crop,
                colour_in=colour_in,
                colour_out=colour_out,
                factor=factor,
            )
        inputs.append(np.ascontiguousarray(input_crop))
        targets.append(np.ascontiguousarray(gt_crop))
    input_tensor = torch.from_numpy(np.stack(inputs).transpose(0, 3, 1, 2)).float()
    target_tensor = torch.from_numpy(np.stack(targets).transpose(0, 3, 1, 2)).float()
    if divisor > 1:
        target_size = max(1, session.settings.crop_size // divisor)
        input_tensor = F.interpolate(input_tensor, size=(target_size, target_size), mode="area")
        target_tensor = F.interpolate(target_tensor, size=(target_size, target_size), mode="area")
    return input_tensor, target_tensor


def _norm_out_tensor(spec: ModelSpec, device: torch.device) -> torch.Tensor:
    return torch.tensor(spec.norm_out, dtype=torch.float32, device=device).view(1, spec.cout, 1, 1)


def _forward_normalised(
    session: _Session,
    x: torch.Tensor,
    norm_out: torch.Tensor,
) -> torch.Tensor:
    if session.ctx.world_size > 1:
        raw = session.train_model(x)
        return raw * norm_out
    return session.model.forward_norm(x)  # type: ignore[operator]


def _disable_amp(session: _Session) -> None:
    session.amp["enabled"] = False
    session.amp["dtype"] = "fp32"
    session.amp["dtype_torch"] = None
    session.scaler = torch.amp.GradScaler(session.device_type, enabled=False)
    _warn(session, "unstable loss: disabled mixed precision, falling back to fp32")


def _ema_update(session: _Session, total_steps: int) -> None:
    if session.ema_model is None or not session.settings.ema:
        return
    threshold = int(total_steps * EMA_START_FRACTION)
    if not session.ema_state.get("started", False):
        if session.steps_done <= threshold:
            return
        session.ema_model.load_state_dict(session.model.state_dict())
        session.ema_state["started"] = True
    decay = float(session.ema_state.get("decay", EMA_DECAY))
    with torch.no_grad():
        for ema_param, model_param in zip(
            session.ema_model.parameters(), session.model.parameters(), strict=True
        ):
            ema_param.mul_(decay).add_(model_param, alpha=1.0 - decay)
        for ema_buffer, model_buffer in zip(
            session.ema_model.buffers(), session.model.buffers(), strict=True
        ):
            ema_buffer.copy_(model_buffer)
    session.ema_state["updates"] = int(session.ema_state.get("updates", 0)) + 1


def _training_step(
    session: _Session,
    indices: list[int],
    plan: dict[int, tuple[int, int, bool, bool, bool, float]],
    total_steps: int,
    epoch: int,
) -> dict[str, float]:
    lr = learning_rate_at(session.steps_done, total_steps)
    stage, divisor, label = stage_for_step(
        session.steps_done, total_steps, session.settings.resolution_stages
    )
    session.epoch_stage = (stage, divisor, label)
    session.epoch_lr = lr
    for group in session.optimizer.param_groups:
        group["lr"] = lr
    input_cpu, target_cpu = _build_batch_arrays(session, indices, plan, divisor)
    x = input_cpu.to(session.device)
    target = target_cpu.to(session.device)
    norm_out = _norm_out_tensor(session.spec, session.device)
    target_norm = target * norm_out
    start = time.monotonic()
    while True:
        session.optimizer.zero_grad(set_to_none=True)
        amp = session.amp
        try:
            with torch.autocast(
                session.device_type,
                dtype=amp["dtype_torch"],
                enabled=bool(amp["enabled"]),
            ):
                pred_norm = _forward_normalised(session, x, norm_out)
            with torch.autocast(session.device_type, enabled=False):
                loss, parts = session.criterion.compute(pred_norm.float(), target_norm.float())
        except RuntimeError as exc:
            if is_oom_error(exc):
                raise
            raise
        if not torch.isfinite(loss):
            if amp["enabled"]:
                _disable_amp(session)
                continue
            raise DatasetError(session.dataset, "training loss became non-finite")
        session.scaler.scale(loss).backward()
        session.scaler.unscale_(session.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(session.model.parameters(), GRAD_CLIP)
        if not torch.isfinite(grad_norm):
            if amp["enabled"]:
                _disable_amp(session)
                continue
            raise DatasetError(session.dataset, "gradient became non-finite")
        session.scaler.step(session.optimizer)
        session.scaler.update()
        break
    session.steps_done += 1
    _ema_update(session, total_steps)
    elapsed_step = time.monotonic() - start
    session.step_times.append(elapsed_step)
    if len(session.step_times) > 50:
        session.step_times.pop(0)
    avg_step = sum(session.step_times) / len(session.step_times)
    speed = 1.0 / avg_step if avg_step > 0 else 0.0
    remaining = max(0, total_steps - session.steps_done)
    used_gb, total_gb = memory_snapshot(session.device)
    event = ProgressEvent(
        dataset=session.dataset,
        epoch=epoch,
        total_epochs=session.target_epochs,
        step=session.steps_done,
        total_steps=total_steps,
        loss=float(loss.detach().item()),
        psnr=session.last_metrics.get("psnr", 0.0),
        baseline_psnr=session.last_metrics.get("baseline_psnr", 0.0),
        delta=session.last_metrics.get("delta", 0.0),
        lr=lr,
        speed=speed,
        eta=remaining * avg_step,
        stage=stage,
        stage_count=3,
        stage_label=label,
        batch=len(indices),
        crop=session.settings.crop_size,
        memory_used_gb=used_gb,
        memory_total_gb=total_gb,
    )
    _emit_event(session, event)
    parts["loss"] = float(loss.detach().item())
    parts["lr"] = lr
    return parts


def _steps_per_epoch(session: _Session) -> int:
    batch = session.settings.batch_size
    effective_batch = int(batch) * session.ctx.world_size
    return max(1, math.ceil(len(session.scan.pairs) / effective_batch))


def _total_steps_from(session: _Session, epoch: int, steps_per_epoch: int) -> int:
    remaining_epochs = session.target_epochs - epoch + 1
    return session.steps_done + max(1, remaining_epochs) * max(1, steps_per_epoch)


def _train_epoch(
    session: _Session,
    epoch: int,
    total_steps: int,
    plan: dict[int, tuple[int, int, bool, bool, bool, float]],
) -> str:
    batch_size = int(session.settings.batch_size)
    batches = dist.epoch_batch_indices(
        len(session.scan.pairs),
        batch_size,
        session.ctx.world_size,
        seed=session.settings.seed,
        epoch=epoch,
    )
    for global_batch in batches:
        if session.stop_event.is_set():
            return "stopped"
        indices = dist.rank_slice(
            global_batch,
            rank=session.ctx.rank,
            world_size=session.ctx.world_size,
            batch_size=batch_size,
        )
        if not indices:
            continue
        _training_step(session, indices, plan, total_steps, epoch)
    return "ok"


def _checkpoint_and_previews(session: _Session, epoch: int) -> Path:
    prefix = (
        "ema."
        if session.ema_model is not None and session.ema_state.get("started", False)
        else "model."
    )
    json_path, weights_path = checkpoint.save_checkpoint(
        output_dir=session.output_dir,
        suffix=session.suffix,
        epoch=epoch,
        step=session.steps_done,
        settings=session.settings,
        spec=session.spec,
        model=session.model,
        ema_model=session.ema_model,
        optimizer=session.optimizer,
        scaler=session.scaler,
        ema_state=session.ema_state,
        channels_in=session.scan.channels_in,
        channels_out=session.scan.channels_out,
        norm_in=session.scan.norm_in,
        norm_out=session.scan.norm_out,
        amp={
            "enabled": bool(session.amp["enabled"]),
            "dtype": session.amp["dtype"],
            "device_type": session.device_type,
        },
        versions=session.record.versions,
        export_prefix=prefix,
    )
    model_name = f"model_epoch_{epoch:05d}_{session.suffix}.pt"
    model_path = session.output_dir / model_name
    from exocat.export.torchscript import export_checkpoint

    export_checkpoint(json_path, weights_path, model_path)
    _emit_event(
        session,
        CheckpointSaved(
            dataset=session.dataset,
            epoch=epoch,
            model_name=model_name,
            path=str(model_path),
        ),
    )
    preview_model = (
        session.ema_model
        if session.ema_model is not None and session.ema_state.get("started", False)
        else session.model
    )
    sheet = generate_contact_sheet(
        dataset=session.scan,
        loader=session.loader,
        model=preview_model,
        epoch=epoch,
        output_dir=session.output_dir,
        suffix=session.suffix,
        view=session.view,
        device=session.device,
        crops=session.metric_crops,
    )
    paths = [str(sheet)]
    for png_path, exr_path in generate_test_previews(
        dataset=session.scan,
        loader=session.loader,
        model=preview_model,
        output_dir=session.output_dir,
        suffix=session.suffix,
        view=session.view,
        device=session.device,
    ):
        paths.extend([str(png_path), str(exr_path)])
    _emit_event(
        session,
        PreviewSaved(dataset=session.dataset, paths=paths, epoch=epoch),
    )
    return model_path


def _finish_epoch(session: _Session, epoch: int, total_steps: int) -> None:
    if session.ctx.world_size > 1:
        dist.barrier(session.ctx)
    metrics: dict[str, float] = {}
    if dist.is_main(session.ctx):
        metrics = evaluate_metrics(
            model=session.model,
            dataset=session.scan,
            loader=session.loader,
            crops=session.metric_crops,
            criterion=session.criterion,
            device=session.device,
        )
        session.last_metrics = dict(metrics)
        warning = quality_warning(metrics["psnr"], session.settings.quality_threshold)
        if warning:
            _warn(session, warning)
        elapsed = time.monotonic() - session.started
        avg_step = sum(session.step_times) / len(session.step_times) if session.step_times else 0.0
        speed = 1.0 / avg_step if avg_step > 0 else 0.0
        remaining = max(0, total_steps - session.steps_done)
        used_gb, total_gb = memory_snapshot(session.device)
        stage, _divisor, label = session.epoch_stage
        row = {
            "epoch": epoch,
            "step": session.steps_done,
            "loss": metrics["loss"],
            "psnr": metrics["psnr"],
            "baseline_psnr": metrics["baseline_psnr"],
            "delta": metrics["delta"],
            "l1": metrics["l1"],
            "l2": metrics["l2"],
            "dice": metrics["dice"],
            "perceptual": metrics["perceptual"],
            "lr": session.epoch_lr,
            "elapsed_s": elapsed,
        }
        append_metrics_row(session.metrics_path, row)
        session.record.epochs_completed = epoch
        session.record.settings = session.settings
        session.record.extra["last_metrics"] = dict(metrics)
        session.record.extra["elapsed_seconds"] = elapsed
        _save_record(session.record, session.record_path)
        _emit_event(
            session,
            EpochFinished(
                dataset=session.dataset,
                epoch=epoch,
                total_epochs=session.target_epochs,
                step=session.steps_done,
                total_steps=total_steps,
                loss=metrics["loss"],
                psnr=metrics["psnr"],
                baseline_psnr=metrics["baseline_psnr"],
                delta=metrics["delta"],
                l1=metrics["l1"],
                l2=metrics["l2"],
                dice=metrics["dice"],
                perceptual=metrics["perceptual"],
                lr=session.epoch_lr,
                elapsed=elapsed,
                speed=speed,
                eta=remaining * avg_step,
                stage=stage,
                stage_count=3,
                stage_label=label,
                batch=int(session.settings.batch_size),
                crop=session.settings.crop_size,
                memory_used_gb=used_gb,
                memory_total_gb=total_gb,
            ),
        )
        if epoch % session.settings.checkpoint_interval == 0 or epoch == session.target_epochs:
            _checkpoint_and_previews(session, epoch)
    if session.ctx.world_size > 1:
        dist.barrier(session.ctx)


def _oom_reduce(session: _Session) -> bool:
    if session.device.type == "cuda":
        torch.cuda.empty_cache()
    elif session.device.type == "mps":
        torch.mps.empty_cache()
    current = int(session.settings.batch_size)
    reduced = reduce_batch(current)
    if reduced >= current:
        return False
    session.settings = replace(session.settings, batch_size=reduced)
    session.record.settings = session.settings
    _warn(session, f"out of memory: batch reduced {current} -> {reduced}")
    return True


def _run_loop(session: _Session) -> TrainResult:
    completed_epoch = session.start_epoch - 1
    status = "completed"
    stopped_mid = False
    for epoch in range(session.start_epoch, session.target_epochs + 1):
        if session.stop_event.is_set():
            status = "stopped"
            break
        steps_per_epoch = _steps_per_epoch(session)
        total_steps = _total_steps_from(session, epoch, steps_per_epoch)
        plan = _epoch_plan(session, epoch)
        while True:
            try:
                outcome = _train_epoch(session, epoch, total_steps, plan)
                break
            except RuntimeError as exc:
                if not is_oom_error(exc) or not _oom_reduce(session):
                    if is_oom_error(exc):
                        raise DatasetError(
                            session.dataset,
                            "out of memory even with batch size 1",
                            hint="reduce crop size or choose a smaller model size",
                        ) from exc
                    raise
                steps_per_epoch = _steps_per_epoch(session)
                total_steps = _total_steps_from(session, epoch, steps_per_epoch)
        if outcome == "stopped":
            status = "stopped"
            stopped_mid = True
            break
        _finish_epoch(session, epoch, total_steps)
        completed_epoch = epoch
        if session.stop_event.is_set() and epoch < session.target_epochs:
            status = "stopped"
            break
    if stopped_mid or status == "stopped":
        _soft_stop_checkpoint(session, completed_epoch)
        return _finish_session(session, "stopped", completed_epoch, "stopped by user")
    return _finish_session(session, "completed", completed_epoch, "")


def _soft_stop_checkpoint(session: _Session, completed_epoch: int) -> None:
    if not dist.is_main(session.ctx):
        return
    try:
        _checkpoint_and_previews(session, completed_epoch)
    except ExoCatError as exc:
        _error_event(session, exc)
    session.record.epochs_completed = completed_epoch
    session.record.settings = session.settings
    _save_record(session.record, session.record_path)


def _finish_session(
    session: _Session,
    status: str,
    completed_epoch: int,
    reason: str,
) -> TrainResult:
    elapsed = time.monotonic() - session.started
    session.record.status = "completed" if status == "completed" else "stopped"
    session.record.epochs_completed = completed_epoch
    session.record.settings = session.settings
    session.record.extra["elapsed_seconds"] = elapsed
    if dist.is_main(session.ctx):
        _save_record(session.record, session.record_path)
        final_path = checkpoint.final_model_path(session.output_dir, session.suffix)
        metrics = session.last_metrics or None
        _emit_event(
            session,
            RunFinished(
                dataset=session.dataset,
                status="done" if status == "completed" else "stopped",
                reason=reason,
                final_model=str(final_path) if final_path else "",
                epochs_completed=completed_epoch,
                elapsed=elapsed,
                psnr=float(metrics["psnr"]) if metrics else 0.0,
                baseline_psnr=float(metrics["baseline_psnr"]) if metrics else 0.0,
                delta=float(metrics["delta"]) if metrics else 0.0,
            ),
        )
    final_path = checkpoint.final_model_path(session.output_dir, session.suffix)
    return TrainResult(
        dataset=session.dataset,
        status="done" if status == "completed" else "stopped",
        run_suffix=session.suffix,
        run_record=session.record_path,
        final_model=final_path,
        epochs_completed=completed_epoch,
        elapsed=elapsed,
        metrics=session.last_metrics or None,
        message=reason,
    )


def _fail_session(session: _Session, exc: ExoCatError) -> TrainResult:
    session.record.status = "failed"
    session.record.extra["error"] = {"message": exc.message, "hint": exc.hint}
    if dist.is_main(session.ctx):
        _save_record(session.record, session.record_path)
        _error_event(session, exc)
        _emit_event(
            session,
            RunFinished(dataset=session.dataset, status="failed", reason=exc.message),
        )
    return TrainResult(
        dataset=session.dataset,
        status="failed",
        run_suffix=session.suffix,
        run_record=session.record_path,
        epochs_completed=session.record.epochs_completed,
        elapsed=time.monotonic() - session.started,
        error=exc,
        message=exc.message,
    )


def _early_failure(dataset: str, exc: ExoCatError, emit: Emitter) -> TrainResult:
    emit(ErrorEvent(dataset=dataset, message=exc.message, hint=exc.hint))
    emit(RunFinished(dataset=dataset, status="failed", reason=exc.message))
    return TrainResult(
        dataset=dataset,
        status="failed",
        error=exc,
        message=exc.message,
    )


def _init_ema(settings: Settings, model: nn.Module) -> tuple[nn.Module | None, dict[str, Any]]:
    if not settings.ema:
        return None, {"enabled": False, "decay": EMA_DECAY, "started": False, "updates": 0}
    ema_model = copy.deepcopy(model)
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    return ema_model, {
        "enabled": True,
        "decay": EMA_DECAY,
        "started": False,
        "updates": 0,
    }


def _emit_initial_events(
    session: _Session,
    *,
    warnings: list[str],
    moved_count: int,
) -> None:
    _emit_event(
        session,
        DatasetScanned(
            dataset=session.dataset,
            pairs=len(session.scan.pairs),
            tests=len(session.scan.test_files),
            width=session.scan.width,
            height=session.scan.height,
            dtype=session.scan.dtype,
        ),
    )
    if moved_count > 0:
        _emit_event(
            session,
            InputMoved(dataset=session.dataset, count=moved_count),
        )
    for message in warnings:
        _warn(session, message)
    _emit_event(
        session,
        ChannelsReported(
            dataset=session.dataset,
            channels_in=session.scan.channels_in,
            channels_out=session.scan.channels_out,
            norm_in=session.scan.norm_in,
            norm_out=session.scan.norm_out,
        ),
    )
    _emit_event(
        session,
        ModelSelected(
            dataset=session.dataset,
            size=session.settings.model_size,
            residual=session.scan.residual,
            batch=int(session.settings.batch_size),
            crop=session.settings.crop_size,
        ),
    )
    _emit_event(
        session,
        TrainingConfig(
            dataset=session.dataset,
            loss_domain=session.settings.loss_domain,
            amp=str(session.amp["dtype"]),
        ),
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
) -> TrainResult:
    emitter = emit or _noop_emit
    stopper = stop_event or threading.Event()
    try:
        settings.validate()
        ctx = dist.init_distributed(settings.device)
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
            )
            auto_probe = dict(auto_result.probe)
            effective = replace(
                settings,
                model_size=auto_result.model_size,
                batch_size=auto_result.batch_size,
            )
        effective = replace(effective, device=_device_kind(ctx.device))
        effective.validate()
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
            device=ctx.device,
            view_transform=view.label,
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
        return _run_created_session(session, warnings=scan.warnings, moved=scan.moved_count)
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
) -> Settings:
    new_epochs = int(epochs) if epochs is not None else record.settings.epochs
    new_interval = (
        int(checkpoint_interval)
        if checkpoint_interval is not None
        else record.settings.checkpoint_interval
    )
    candidate = replace(record.settings, epochs=new_epochs, checkpoint_interval=new_interval)
    return validate_resume_change(record.settings, candidate, current_epoch)


def _prepare_resume_scan(
    dataset: str,
    dataset_dir: Path,
    record: RunRecord,
    restored_epoch: int,
    epochs: int | None,
    checkpoint_interval: int | None,
    ctx: dist.DistContext,
) -> tuple[Settings, DatasetScan]:
    settings = _resume_validate(record, epochs, checkpoint_interval, restored_epoch)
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
    emit: Emitter | None = None,
    stop_event: threading.Event | None = None,
    rebuild_cache: bool = False,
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
    ctx = dist.init_distributed(record.settings.device)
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
        )
        record.record_resume(settings.epochs, settings.checkpoint_interval)
        record.status = "running"
        record.settings = settings
        if dist.is_main(ctx):
            record.save(record_path)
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
