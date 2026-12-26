"""Resumable checkpoints: safetensors weights plus JSON metadata."""

from __future__ import annotations

import json
import os
import platform
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from exocat.config import Settings
from exocat.errors import ExportError
from exocat.models.wrapper import ModelSpec

CHECKPOINT_RE = re.compile(r"^checkpoint_epoch_(\d+)_(.+)\.json$")
MODEL_RE = re.compile(r"^model_epoch_(\d+)_(.+)\.pt$")
EMA_DECAY = 0.999


def collect_versions() -> dict[str, str]:
    from exocat import __version__

    versions = {
        "exocat": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
    }
    try:
        import numpy

        versions["numpy"] = numpy.__version__
    except ImportError:  # pragma: no cover
        pass
    try:
        import OpenImageIO

        versions["openimageio"] = str(OpenImageIO.VERSION_STRING)
    except ImportError:  # pragma: no cover
        pass
    return versions


def _cpu_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu").contiguous()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.json")
    try:
        temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _atomic_save_tensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    temp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.safetensors")
    try:
        save_file(tensors, str(temp))
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def make_grad_scaler(device: str, enabled: bool) -> torch.amp.GradScaler:
    device_type = _device_type(device)
    return torch.amp.GradScaler(device_type, enabled=enabled)


def _device_type(device: str | torch.device) -> str:
    kind = torch.device(device).type
    if kind == "cuda":
        return "cuda"
    if kind == "mps":
        return "mps"
    return "cpu"


def save_checkpoint(
    *,
    output_dir: Path,
    suffix: str,
    epoch: int,
    step: int,
    settings: Settings,
    spec: ModelSpec,
    model: nn.Module,
    ema_model: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    ema_state: dict[str, Any],
    channels_in: list[str],
    channels_out: list[str],
    norm_in: dict[str, float],
    norm_out: dict[str, float],
    amp: dict[str, Any],
    versions: dict[str, str],
    export_prefix: str | None = None,
    run_suffix: str | None = None,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"checkpoint_epoch_{epoch:05d}_{suffix}"
    json_path = output_dir / f"{stem}.json"
    weights_path = output_dir / f"{stem}.safetensors"
    tensors: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        tensors[f"model.{key}"] = _cpu_contiguous(value)
    if ema_model is not None:
        for key, value in ema_model.state_dict().items():
            tensors[f"ema.{key}"] = _cpu_contiguous(value)
    param_list = list(model.parameters())
    index_of = {id(param): index for index, param in enumerate(param_list)}
    for param, state in optimizer.state.items():
        index = index_of.get(id(param))
        if index is None:
            continue
        for field_name, value in state.items():
            if isinstance(value, torch.Tensor):
                tensors[f"optimizer.{index}.{field_name}"] = _cpu_contiguous(value)
    param_groups = []
    for group in optimizer.param_groups:
        clean = {key: value for key, value in group.items() if key != "params"}
        param_groups.append(clean)
    param_names = [name for name, _ in model.named_parameters()]
    metadata: dict[str, Any] = {
        "schema": 1,
        "run_suffix": run_suffix if run_suffix is not None else suffix,
        "epoch": int(epoch),
        "step": int(step),
        "seed": int(settings.seed),
        "settings": settings.to_dict(),
        "model": spec.to_dict(),
        "channels": {"in": list(channels_in), "out": list(channels_out)},
        "norm": {"in": dict(norm_in), "out": dict(norm_out)},
        "ema": dict(ema_state),
        "export_prefix": (
            export_prefix
            if export_prefix is not None
            else ("ema." if ema_model is not None else "model.")
        ),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "amp": dict(amp),
        "optimizer": {
            "type": "AdamW",
            "param_groups": param_groups,
            "param_names": param_names,
        },
        "versions": dict(versions),
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    _atomic_save_tensors(weights_path, tensors)
    _atomic_write_json(json_path, metadata)
    return json_path, weights_path


@dataclass
class RestoredCheckpoint:
    model: nn.Module
    ema_model: nn.Module | None
    optimizer: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    metadata: dict[str, Any]
    settings: Settings
    spec: ModelSpec
    epoch: int
    step: int
    ema_state: dict[str, Any]


def _load_module_state(
    spec: ModelSpec,
    tensors: dict[str, torch.Tensor],
    prefix: str,
    device: str | torch.device,
) -> nn.Module | None:
    state = {key[len(prefix) :]: value for key, value in tensors.items() if key.startswith(prefix)}
    if not state:
        return None
    module = spec.build()
    module.load_state_dict(state, strict=True)
    module.to(device)
    return module


def _extract_optimizer_state(tensors: dict[str, torch.Tensor]) -> dict[int, dict[str, Any]]:
    prefix = "optimizer."
    state: dict[int, dict[str, Any]] = {}
    for key, value in tensors.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix) :].split(".")
        if len(parts) == 2 and parts[0].isdigit():
            state.setdefault(int(parts[0]), {})[parts[1]] = value
    return state


def _restore_optimizer(
    model: nn.Module,
    metadata: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    device: str | torch.device,
) -> torch.optim.Optimizer:
    optimizer_meta = metadata.get("optimizer", {})
    saved_groups = optimizer_meta.get("param_groups", [{}]) or [{}]
    group = saved_groups[0]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(group.get("lr", 1e-3)),
        betas=tuple(group.get("betas", (0.9, 0.999))),
        eps=float(group.get("eps", 1e-8)),
        weight_decay=float(group.get("weight_decay", 1e-2)),
    )
    state = _extract_optimizer_state(tensors)
    if not state:
        return optimizer
    groups = []
    param_count = len(list(model.parameters()))
    for saved in saved_groups:
        clean = {k: v for k, v in saved.items() if k != "params"}
        clean["params"] = list(range(param_count))
        if "betas" in clean:
            clean["betas"] = tuple(clean["betas"])
        groups.append(clean)
    optimizer.load_state_dict({"state": state, "param_groups": groups})
    for param_state in optimizer.state.values():
        if not isinstance(param_state, dict):
            continue
        for field_name, value in list(param_state.items()):
            if isinstance(value, torch.Tensor) and field_name != "step":
                param_state[field_name] = value.to(device)
    return optimizer


def _restore_scaler(metadata: dict[str, Any], device: str | torch.device) -> torch.amp.GradScaler:
    amp_meta = metadata.get("amp", {})
    scaler = make_grad_scaler(device, bool(amp_meta.get("enabled", False)))
    scaler_state = metadata.get("scaler")
    if scaler_state and scaler.is_enabled():
        scaler.load_state_dict(scaler_state)
    return scaler


def restore_checkpoint(json_path: Path, *, device: str | torch.device) -> RestoredCheckpoint:
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    weights_path = json_path.with_suffix(".safetensors")
    spec = ModelSpec.from_dict(metadata["model"])
    tensors = load_file(str(weights_path), device="cpu")
    model = _load_module_state(spec, tensors, "model.", device)
    if model is None:
        raise ExportError(f"checkpoint {json_path.name} has no model weights")
    ema_model: nn.Module | None = None
    if metadata.get("ema", {}).get("enabled"):
        ema_model = _load_module_state(spec, tensors, "ema.", device)
    optimizer = _restore_optimizer(model, metadata, tensors, device)
    scaler = _restore_scaler(metadata, device)
    settings = Settings.from_dict(metadata.get("settings", {})).validate()
    return RestoredCheckpoint(
        model=model,
        ema_model=ema_model,
        optimizer=optimizer,
        scaler=scaler,
        metadata=metadata,
        settings=settings,
        spec=spec,
        epoch=int(metadata.get("epoch", 0)),
        step=int(metadata.get("step", 0)),
        ema_state=dict(metadata.get("ema", {})),
    )


def _checkpoint_parts(path: Path) -> tuple[int, str] | None:
    match = CHECKPOINT_RE.match(path.name)
    if match is None:
        return None
    return int(match.group(1)), match.group(2)


def _checkpoint_run_suffix(path: Path, filename_suffix: str) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return filename_suffix
    if isinstance(data, dict) and isinstance(data.get("run_suffix"), str):
        return data["run_suffix"]
    return filename_suffix


def prune_checkpoints(output_dir: Path, suffix: str, keep_epoch: int) -> None:
    if not output_dir.is_dir():
        return
    for path in output_dir.glob("checkpoint_epoch_*.json"):
        parts = _checkpoint_parts(path)
        if parts is None:
            continue
        epoch, filename_suffix = parts
        if epoch == keep_epoch:
            continue
        if _checkpoint_run_suffix(path, filename_suffix) != suffix:
            continue
        path.unlink(missing_ok=True)
        path.with_suffix(".safetensors").unlink(missing_ok=True)


def latest_checkpoint(output_dir: Path, suffix: str) -> tuple[Path, Path] | None:
    if not output_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint_epoch_*.json"):
        parts = _checkpoint_parts(path)
        if parts is None:
            continue
        epoch, filename_suffix = parts
        if not path.with_suffix(".safetensors").is_file():
            continue
        if _checkpoint_run_suffix(path, filename_suffix) != suffix:
            continue
        candidates.append((epoch, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1].name))
    json_path = candidates[-1][1]
    return json_path, json_path.with_suffix(".safetensors")


def _record_latest_model(output_dir: Path, suffix: str) -> Path | None:
    for path in output_dir.glob("*.json"):
        if path.name.startswith("checkpoint_epoch_"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("suffix") != suffix:
            continue
        name = data.get("latest_model")
        if isinstance(name, str):
            candidate = output_dir / name
            if candidate.is_file():
                return candidate
    return None


def final_model_path(output_dir: Path, suffix: str) -> Path | None:
    if not output_dir.is_dir():
        return None
    recorded = _record_latest_model(output_dir, suffix)
    if recorded is not None:
        return recorded
    pattern = re.compile(rf"^model_epoch_(\d+)_{re.escape(suffix)}\.pt$")
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1].name))
    return candidates[-1][1]


def load_weights_from_checkpoint(
    metadata_path: Path, weights_path: Path, *, prefix: str | None = None
) -> tuple[nn.Module, ModelSpec, dict[str, Any]]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    spec = ModelSpec.from_dict(metadata["model"])
    chosen = prefix if prefix is not None else str(metadata.get("export_prefix", "model."))
    tensors = load_file(str(weights_path), device="cpu")
    state = {key[len(chosen) :]: value for key, value in tensors.items() if key.startswith(chosen)}
    if not state:
        raise ExportError(f"checkpoint has no weights with prefix {chosen!r}")
    model = spec.build()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, spec, metadata
