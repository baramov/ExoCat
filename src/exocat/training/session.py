"""Session state, epoch loop, checkpoints and previews for training."""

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

from exocat.config import RunRecord, Settings
from exocat.contract import format_timestamp
from exocat.data.augment import (
    SpatialChoice,
    apply_exposure,
    apply_spatial,
    sample_exposure_factor,
)
from exocat.data.dataset import CropLoader, DatasetScan
from exocat.errors import DatasetError, ExoCatError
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
from exocat.gpu import device_label
from exocat.models.wrapper import ModelSpec
from exocat.training import checkpoint, dist
from exocat.training.auto import is_oom_error, reduce_batch
from exocat.training.losses import LossComputer
from exocat.training.metrics import (
    MetricCrop,
    MetricEvaluator,
    append_metrics_row,
    quality_warning,
)
from exocat.training.preview import (
    ViewTransform,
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
        return 0, 1, "full resolution"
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
    metric_evaluator: MetricEvaluator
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
    epoch_stage: tuple[int, int, str] = (0, 1, "full resolution")
    epoch_lr: float = BASE_LR
    preview_suffix: str | None = None
    last_checkpoint_epoch: int = -1


def _event_with_gpu(session: _Session, event: Event) -> Event:
    if not hasattr(event, "gpu") or event.gpu is not None:
        return event
    return replace(event, gpu=session.record.gpu)


def _emit_event(session: _Session, event: Event) -> None:
    _emit(session.emit, session.log_path, session.ctx, _event_with_gpu(session, event))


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
    norm_out = session.model.norm_out  # type: ignore[operator]
    target_norm = target * norm_out
    start = time.monotonic()
    while True:
        session.optimizer.zero_grad(set_to_none=True)
        amp = session.amp
        with torch.autocast(
            session.device_type,
            dtype=amp["dtype_torch"],
            enabled=bool(amp["enabled"]),
        ):
            pred_norm = _forward_normalised(session, x, norm_out)
        with torch.autocast(session.device_type, enabled=False):
            loss = session.criterion.compute_loss(pred_norm.float(), target_norm.float())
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
    loss_value = float(loss.detach().item())
    event = ProgressEvent(
        dataset=session.dataset,
        epoch=epoch,
        total_epochs=session.target_epochs,
        step=session.steps_done,
        total_steps=total_steps,
        loss=loss_value,
        psnr=session.last_metrics.get("psnr", 0.0),
        baseline_psnr=session.last_metrics.get("baseline_psnr", 0.0),
        delta=session.last_metrics.get("delta", 0.0),
        lr=lr,
        speed=speed,
        eta=remaining * avg_step,
        stage=stage,
        stage_count=3 if session.settings.resolution_stages else 0,
        stage_label=label,
        batch=len(indices),
        crop=session.settings.crop_size,
        memory_used_gb=used_gb,
        memory_total_gb=total_gb,
    )
    _emit_event(session, event)
    return {"loss": loss_value, "lr": lr}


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
    stamp = format_timestamp()
    json_path, weights_path = checkpoint.save_checkpoint(
        output_dir=session.output_dir,
        suffix=stamp,
        run_suffix=session.suffix,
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
    model_name = f"model_epoch_{epoch:05d}_{stamp}.pt"
    model_path = session.output_dir / model_name
    from exocat.export.torchscript import export_checkpoint

    export_checkpoint(json_path, weights_path, model_path)
    checkpoint.prune_checkpoints(session.output_dir, session.suffix, epoch)
    session.record.extra["latest_model"] = model_name
    session.last_checkpoint_epoch = epoch
    _save_record(session.record, session.record_path)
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
    if session.preview_suffix is None:
        session.preview_suffix = format_timestamp()
    sheet = generate_contact_sheet(
        dataset=session.scan,
        loader=session.loader,
        model=preview_model,
        epoch=epoch,
        output_dir=session.output_dir,
        suffix=session.preview_suffix,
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
        suffix=session.preview_suffix,
        view=session.view,
        device=session.device,
    ):
        paths.extend([str(png_path), str(exr_path)])
    session.record.extra["previews_folder"] = f"previews_{session.preview_suffix}"
    session.record.extra["contact_sheets_folder"] = f"contact_sheets_{session.preview_suffix}"
    _save_record(session.record, session.record_path)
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
        evaluated = (
            not session.last_metrics
            or epoch == 1
            or epoch == session.target_epochs
            or epoch % session.settings.metrics_interval == 0
        )
        if evaluated:
            metrics = session.metric_evaluator.evaluate(
                model=session.model,
                criterion=session.criterion,
            )
            session.last_metrics = dict(metrics)
            warning = quality_warning(metrics["psnr"], session.settings.quality_threshold)
            if warning:
                _warn(session, warning)
        else:
            metrics = dict(session.last_metrics)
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
        if evaluated:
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
                stage_count=3 if session.settings.resolution_stages else 0,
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
    if session.last_checkpoint_epoch != completed_epoch:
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
    final_path: Path | None = None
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
        LogEvent(
            tag="device",
            message=device_label(session.record.device, session.record.gpu),
        ),
    )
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
