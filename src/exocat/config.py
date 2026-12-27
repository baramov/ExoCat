"""Run settings and run-record persistence."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from exocat.contract import CHANNEL_CLASSES, DEVICES, LOSS_DOMAINS, MODEL_SIZES
from exocat.errors import ConfigError

MAX_BATCH_SIZE = 32
SETTINGS_FILENAME = "settings.json"


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass
class Settings:
    epochs: int = 500
    checkpoint_interval: int = 50
    metrics_interval: int = 10
    model_size: str = "auto"
    batch_size: int | str = "auto"
    crop_size: int = 256
    loss_domain: str = "symlog"
    symlog_b: float = 0.18
    perceptual_loss: bool = False
    perceptual_weights: str = ""
    ema: bool = False
    resolution_stages: bool = True
    cache: bool = False
    augmentations: bool = True
    seed: int = 1337
    device: str = "auto"
    gpu: int | str = "auto"
    quality_threshold: float | None = None
    residual: bool = True
    channel_classes: dict[str, str] = field(default_factory=dict)

    def validate(self) -> Settings:
        _check(_is_int(self.epochs) and self.epochs >= 1, "epochs must be a positive integer")
        _check(
            _is_int(self.checkpoint_interval) and self.checkpoint_interval >= 1,
            "checkpoint interval must be a positive integer",
        )
        _check(
            _is_int(self.metrics_interval) and self.metrics_interval >= 1,
            "metrics interval must be a positive integer",
        )
        _check(self.model_size in MODEL_SIZES, f"model size must be one of {MODEL_SIZES}")
        _check(
            self.batch_size == "auto"
            or (_is_int(self.batch_size) and 1 <= int(self.batch_size) <= MAX_BATCH_SIZE),
            f"batch size must be 'auto' or an integer from 1 to {MAX_BATCH_SIZE}",
        )
        _check(
            _is_int(self.crop_size) and self.crop_size >= 1, "crop size must be a positive integer"
        )
        _check(self.loss_domain in LOSS_DOMAINS, f"loss domain must be one of {LOSS_DOMAINS}")
        _check(
            isinstance(self.symlog_b, (int, float))
            and not isinstance(self.symlog_b, bool)
            and math.isfinite(self.symlog_b)
            and self.symlog_b > 0,
            "symlog b must be a positive number",
        )
        _check(self.device in DEVICES, f"device must be one of {DEVICES}")
        _check(
            self.gpu == "auto" or (_is_int(self.gpu) and int(self.gpu) >= 0),
            "gpu must be 'auto' or a non-negative integer",
        )
        _check(_is_int(self.seed) and self.seed >= 0, "seed must be a non-negative integer")
        _check(
            isinstance(self.channel_classes, dict)
            and all(
                isinstance(k, str) and isinstance(v, str) and v in CHANNEL_CLASSES
                for k, v in self.channel_classes.items()
            ),
            "channel classes must map channel names to colour, matte or data",
        )
        if self.perceptual_loss:
            _check(
                isinstance(self.perceptual_weights, str) and self.perceptual_weights != "",
                "perceptual loss needs a weights file path",
            )
        if self.quality_threshold is not None:
            _check(
                isinstance(self.quality_threshold, (int, float))
                and not isinstance(self.quality_threshold, bool)
                and math.isfinite(self.quality_threshold)
                and self.quality_threshold > 0,
                "quality threshold must be a positive number",
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ConfigError(f"unknown settings: {', '.join(sorted(unknown))}")
        return cls(**data)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_bool(value: object, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "on", "yes"}:
            return True
        if lowered in {"false", "0", "off", "no"}:
            return False
    raise ConfigError(f"{key} must be a boolean")


def _parse_int(value: object, key: str) -> int:
    if _is_int(value):
        return int(value)  # type: ignore[arg-type]
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise ConfigError(f"{key} must be an integer")


def _parse_float(value: object, key: str, *, allow_none: bool = False) -> float | None:
    if value is None or (isinstance(value, str) and value.strip().lower() in {"none", "off", ""}):
        if allow_none:
            return None
        raise ConfigError(f"{key} must be a number")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            pass
    raise ConfigError(f"{key} must be a number")


def parse_gpu(value: object) -> int | str:
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    return _parse_int(value, "gpu")


def _parse_value(key: str, value: object, current: Any) -> Any:
    if key == "batch_size":
        if isinstance(value, str) and value.strip().lower() == "auto":
            return "auto"
        return _parse_int(value, key)
    if key == "gpu":
        return parse_gpu(value)
    if isinstance(current, bool):
        return _parse_bool(value, key)
    if isinstance(current, int):
        return _parse_int(value, key)
    if isinstance(current, float) or key == "quality_threshold":
        return _parse_float(value, key, allow_none=True)
    if key == "channel_classes":
        if not isinstance(value, dict):
            raise ConfigError("channel_classes must be a dict")
        return dict(value)
    if isinstance(value, str):
        return value
    raise ConfigError(f"invalid value for {key}")


def apply_cli_overrides(settings: Settings, overrides: dict[str, Any]) -> Settings:
    known = {f.name for f in fields(Settings)}
    data = settings.to_dict()
    for key, value in overrides.items():
        if key not in known:
            raise ConfigError(f"unknown setting: {key}")
        if value is None:
            continue
        data[key] = _parse_value(key, value, data[key])
    return Settings.from_dict(data).validate()


def validate_resume_change(current: Settings, new: Settings, current_epoch: int) -> Settings:
    new.validate()
    _check(
        new.epochs > current_epoch,
        f"new epoch count must be larger than the current epoch ({current_epoch})",
    )
    locked = {f.name for f in fields(Settings)} - {"epochs", "checkpoint_interval", "gpu"}
    for key in sorted(locked):
        _check(
            getattr(new, key) == getattr(current, key),
            f"{key} is locked by the run record and cannot change on resume",
        )
    return new


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class RunRecord:
    dataset: str
    suffix: str
    settings: Settings
    channels_in: list[str]
    channels_out: list[str]
    norm_in: dict[str, float]
    norm_out: dict[str, float]
    versions: dict[str, str]
    device: str
    view_transform: str
    gpu: int | None = None
    created: str = field(default_factory=_now_iso)
    updated: str = field(default_factory=_now_iso)
    status: str = "running"
    epochs_completed: int = 0
    resume_history: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        dataset: str,
        suffix: str,
        settings: Settings,
        channels_in: list[str],
        channels_out: list[str],
        norm_in: dict[str, float],
        norm_out: dict[str, float],
        versions: dict[str, str],
        device: str,
        view_transform: str,
        gpu: int | None = None,
    ) -> RunRecord:
        settings.validate()
        return cls(
            dataset=dataset,
            suffix=suffix,
            settings=settings,
            channels_in=list(channels_in),
            channels_out=list(channels_out),
            norm_in=dict(norm_in),
            norm_out=dict(norm_out),
            versions=dict(versions),
            device=device,
            view_transform=view_transform,
            gpu=gpu,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "dataset": self.dataset,
            "suffix": self.suffix,
            "settings": self.settings.to_dict(),
            "channels": {
                "in": list(self.channels_in),
                "out": list(self.channels_out),
            },
            "norm": {"in": dict(self.norm_in), "out": dict(self.norm_out)},
            "versions": dict(self.versions),
            "device": self.device,
            "gpu": self.gpu,
            "view_transform": self.view_transform,
            "created": self.created,
            "updated": self.updated,
            "status": self.status,
            "epochs_completed": self.epochs_completed,
            "resume_history": list(self.resume_history),
            **self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        channels = data.get("channels", {})
        norm = data.get("norm", {})
        record = cls(
            dataset=data["dataset"],
            suffix=data["suffix"],
            settings=Settings.from_dict(data.get("settings", {})).validate(),
            channels_in=list(channels.get("in", [])),
            channels_out=list(channels.get("out", [])),
            norm_in={k: float(v) for k, v in norm.get("in", {}).items()},
            norm_out={k: float(v) for k, v in norm.get("out", {}).items()},
            versions=dict(data.get("versions", {})),
            device=data.get("device", "cpu"),
            view_transform=data.get("view_transform", "symlog_srgb"),
            gpu=(
                int(data["gpu"])
                if isinstance(data.get("gpu"), int) and not isinstance(data.get("gpu"), bool)
                else None
            ),
            created=data.get("created", ""),
            updated=data.get("updated", ""),
            status=data.get("status", "running"),
            epochs_completed=int(data.get("epochs_completed", 0)),
            resume_history=list(data.get("resume_history", [])),
        )
        reserved = {
            "schema",
            "dataset",
            "suffix",
            "settings",
            "channels",
            "norm",
            "versions",
            "device",
            "gpu",
            "view_transform",
            "created",
            "updated",
            "status",
            "epochs_completed",
            "resume_history",
        }
        record.extra = {k: v for k, v in data.items() if k not in reserved}
        return record

    def save(self, path: Path) -> None:
        self.updated = _now_iso()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RunRecord:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def record_resume(
        self,
        new_epochs: int,
        new_interval: int,
        new_gpu: int | str | None = None,
    ) -> None:
        gpu_value = self.settings.gpu if new_gpu is None else new_gpu
        self.resume_history.append(
            {
                "time": _now_iso(),
                "epochs": {"from": self.settings.epochs, "to": new_epochs},
                "checkpoint_interval": {
                    "from": self.settings.checkpoint_interval,
                    "to": new_interval,
                },
                "gpu": {"from": self.settings.gpu, "to": gpu_value},
            }
        )
        self.settings = replace(
            self.settings,
            epochs=new_epochs,
            checkpoint_interval=new_interval,
            gpu=gpu_value,
        )

    @staticmethod
    def next_suffix(output_dir: Path, base: str) -> str:
        n = 1
        while True:
            candidate = base if n == 1 else f"{base}_{n}"
            if not any(output_dir.glob(f"*_{candidate}.json")):
                return candidate
            n += 1


def record_filename(dataset: str, suffix: str) -> str:
    return f"{dataset}_{suffix}.json"


def list_run_records(output_dir: Path, dataset: str) -> list[Path]:
    if not output_dir.is_dir():
        return []
    prefix = f"{dataset}_"
    paths = [
        p
        for p in output_dir.glob(f"{dataset}_*.json")
        if p.name.startswith(prefix) and p.stem[len(prefix) :][:8].isdigit()
    ]
    return sorted(paths, key=lambda p: _suffix_sort_key(p.stem[len(prefix) :]))


def _suffix_sort_key(suffix: str) -> tuple[str, int]:
    parts = suffix.split("_")
    base = "_".join(parts[:2]) if len(parts) >= 2 else suffix
    counter = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
    return base, counter


def dataset_settings_path(dataset_dir: Path) -> Path:
    return dataset_dir / SETTINGS_FILENAME


def load_dataset_settings(dataset_dir: Path) -> Settings | None:
    path = dataset_settings_path(dataset_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        settings = Settings.from_dict(data)
        settings.validate()
        return settings
    except (OSError, json.JSONDecodeError, TypeError, ConfigError):
        return None


def save_dataset_settings(dataset_dir: Path, settings: Settings) -> None:
    settings.validate()
    path = dataset_settings_path(dataset_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(settings.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def newest_run_record(output_dir: Path, dataset: str) -> tuple[RunRecord, Path] | None:
    records = list_run_records(output_dir, dataset)
    if not records:
        return None
    path = records[-1]
    try:
        return RunRecord.load(path), path
    except (OSError, KeyError, ValueError, ConfigError):
        return None
