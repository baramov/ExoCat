"""CUDA GPU detection and the global enabled-GPU configuration."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from exocat.errors import ConfigError

GLOBAL_CONFIG_FILENAME = ".exocat.json"


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    memory_gb: float


@dataclass
class GlobalConfig:
    enabled_gpus: list[int]


def global_config_path(work_dir: Path) -> Path:
    return work_dir / GLOBAL_CONFIG_FILENAME


def detect_cuda_gpus() -> list[GpuInfo]:
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        count = int(torch.cuda.device_count())
    except Exception:
        return []
    infos: list[GpuInfo] = []
    for index in range(count):
        try:
            name = str(torch.cuda.get_device_name(index))
            props = torch.cuda.get_device_properties(index)
            memory_gb = float(getattr(props, "total_memory", 0)) / 1e9
        except Exception:
            name = "CUDA GPU"
            memory_gb = 0.0
        infos.append(GpuInfo(index=index, name=name, memory_gb=memory_gb))
    return infos


def _unique_sorted(values: list[int] | tuple[int, ...]) -> list[int]:
    return sorted(
        {value for value in values if isinstance(value, int) and not isinstance(value, bool)}
    )


def intersect_enabled(saved: list[int] | None, available: list[int]) -> list[int]:
    available_ids = _unique_sorted(available)
    if not available_ids:
        return []
    if saved is None:
        return available_ids
    chosen = [index for index in _unique_sorted(saved) if index in available_ids]
    return chosen or available_ids


def _read_raw_enabled(work_dir: Path) -> list[int] | None:
    path = global_config_path(work_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    enabled = data.get("enabled_gpus")
    if not isinstance(enabled, list):
        return None
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in enabled):
        return None
    return list(enabled)


def load_global_config(work_dir: Path) -> GlobalConfig:
    return GlobalConfig(enabled_gpus=_read_raw_enabled(work_dir) or [])


def load_enabled_gpus(work_dir: Path, available: list[int]) -> list[int]:
    saved = _read_raw_enabled(work_dir)
    return intersect_enabled(saved, available)


def save_enabled_gpus(work_dir: Path, enabled: list[int], available: list[int]) -> list[int]:
    available_ids = _unique_sorted(available)
    if not available_ids:
        raise ConfigError("no CUDA GPUs are available")
    chosen = intersect_enabled(_unique_sorted(enabled), available_ids)
    requested = _unique_sorted(enabled)
    if not any(index in available_ids for index in requested):
        raise ConfigError("at least one GPU must stay enabled")
    path = global_config_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"enabled_gpus": chosen}, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return chosen


def toggle_gpu_enabled(enabled: list[int], gpu_id: int) -> list[int]:
    current = set(_unique_sorted(enabled))
    if gpu_id in current:
        if len(current) <= 1:
            return sorted(current)
        current.remove(gpu_id)
    else:
        current.add(gpu_id)
    return sorted(current)


def device_label(device: str, gpu: int | str | None = None) -> str:
    if ":" in device:
        return device
    if device == "cuda" and isinstance(gpu, int) and not isinstance(gpu, bool):
        return f"cuda:{gpu}"
    return device
