"""Typed events emitted by the core and consumed by reporters and the TUI."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar


def now_time() -> str:
    from datetime import datetime

    return datetime.now().strftime("%H:%M:%S")


@dataclass(kw_only=True)
class Event:
    timestamp: str = field(default_factory=now_time)
    level: str = "info"
    tag: str = "log"
    type_name: ClassVar[str] = "event"

    @property
    def message(self) -> str:
        return ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "time": self.timestamp,
            "level": self.level,
            "tag": self.tag,
            "type": self.type_name,
            "message": self.message,
        }
        base = {"timestamp", "level", "tag"}
        for item in fields(self):
            if item.name not in base:
                payload[item.name] = getattr(self, item.name)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass(kw_only=True)
class LogEvent(Event):
    type_name: ClassVar[str] = "log"
    message: str = ""


@dataclass(kw_only=True)
class WarningEvent(Event):
    type_name: ClassVar[str] = "warning"
    tag: str = "warn"
    level: str = "warn"
    dataset: str = ""
    message: str = ""


@dataclass(kw_only=True)
class DatasetScanned(Event):
    type_name: ClassVar[str] = "dataset_scanned"
    tag: str = "scan"
    dataset: str
    pairs: int
    tests: int
    width: int
    height: int
    dtype: str

    @property
    def message(self) -> str:
        pair_word = "pair" if self.pairs == 1 else "pairs"
        test_word = "frame" if self.tests == 1 else "frames"
        return (
            f"{self.dataset}: {self.pairs} {pair_word}, {self.tests} test {test_word}, "
            f"{self.width}x{self.height}, exr {self.dtype}"
        )


@dataclass(kw_only=True)
class InputMoved(Event):
    type_name: ClassVar[str] = "input_moved"
    tag: str = "input"
    dataset: str
    count: int

    @property
    def message(self) -> str:
        return f"moved {self.count} EXR files into input/"


@dataclass(kw_only=True)
class ChannelsReported(Event):
    type_name: ClassVar[str] = "channels_reported"
    tag: str = "channels"
    dataset: str
    channels_in: list[str]
    channels_out: list[str]
    norm_in: dict[str, float] = field(default_factory=dict)
    norm_out: dict[str, float] = field(default_factory=dict)

    def lines(self) -> list[str]:
        lines = ["in " + " ".join(self.channels_in), "out " + " ".join(self.channels_out)]
        lines.extend(_norm_line("in", self.norm_in))
        lines.extend(_norm_line("out", self.norm_out))
        return lines

    @property
    def message(self) -> str:
        return "\n".join(self.lines())


def _norm_line(side: str, norms: dict[str, float]) -> list[str]:
    entries = [f"{name} {_fmt_norm(value)}" for name, value in norms.items() if value != 1.0]
    if not entries:
        return []
    return [f"norm {side} " + ", ".join(entries)]


def _fmt_norm(value: float) -> str:
    if value == int(value) and abs(value) < 1e9:
        return str(int(value))
    return f"{value:g}"


def _wrap_tokens(tokens: list[str], max_width: int | None, separator: str = " ") -> list[str]:
    if not tokens:
        return [""]
    if max_width is None:
        return [separator.join(tokens)]
    lines: list[str] = []
    current = ""
    for token in tokens:
        candidate = token if not current else current + separator + token
        if len(candidate) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = token
    if current:
        lines.append(current)
    return lines


def _wrap_paragraph(text: str, max_width: int | None) -> list[str]:
    if max_width is None or len(text) <= max_width:
        return [text]
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_width:
            if current:
                lines.append(current)
                current = ""
            while len(word) > max_width:
                lines.append(word[:max_width])
                word = word[max_width:]
            current = word
        elif not current:
            current = word
        elif len(current) + 1 + len(word) <= max_width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _format_channel_block(
    event: ChannelsReported,
    *,
    prefix_cols: int,
    width: int | None,
) -> list[str]:
    names_width = None if width is None else max(8, width - prefix_cols - 5)
    lines: list[str] = []
    for label, names in (
        ("in  ", event.channels_in),
        ("out ", event.channels_out),
    ):
        wrapped = _wrap_tokens(names, names_width)
        lines.append(f"{label} {wrapped[0]}")
        lines.extend("     " + extra for extra in wrapped[1:])
    for side, norms in (("in", event.norm_in), ("out", event.norm_out)):
        entries = [f"{name} {_fmt_norm(value)}" for name, value in norms.items() if value != 1.0]
        if not entries:
            continue
        label = f"norm {side} "
        entries_width = None if width is None else max(8, width - prefix_cols - len(label))
        wrapped = _wrap_tokens(entries, entries_width, separator=", ")
        lines.append(label + wrapped[0])
        lines.extend(" " * len(label) + extra for extra in wrapped[1:])
    return lines


def format_log_lines(
    event: Event,
    *,
    width: int | None = None,
    prefix_cols: int = 20,
) -> list[str]:
    prefix = f"{event.timestamp}  {event.tag:<9} "
    indent = " " * len(prefix)
    if isinstance(event, ChannelsReported):
        body = _format_channel_block(event, prefix_cols=prefix_cols, width=width)
    else:
        available = None if width is None else max(8, width - prefix_cols)
        body = []
        for line in event.message.splitlines() or [""]:
            body.extend(_wrap_paragraph(line, available))
    output = [prefix + body[0]]
    output.extend(indent + line for line in body[1:])
    return output


@dataclass(kw_only=True)
class ModelSelected(Event):
    type_name: ClassVar[str] = "model_selected"
    tag: str = "model"
    dataset: str
    size: str
    residual: bool
    batch: int
    crop: int

    @property
    def message(self) -> str:
        residual = "on" if self.residual else "off"
        return f"U-Net {self.size}, residual {residual}, batch {self.batch}, crop {self.crop}"


@dataclass(kw_only=True)
class TrainingConfig(Event):
    type_name: ClassVar[str] = "training_config"
    tag: str = "loss"
    dataset: str
    loss_domain: str
    l1: float = 1.0
    l2: float = 0.0
    lr: float = 1e-3
    amp: str = "fp32"

    @property
    def message(self) -> str:
        if self.l2 > 0 and self.l1 > 0:
            loss_label = f"{self.loss_domain} L1+L2"
        elif self.l2 > 0:
            loss_label = f"{self.loss_domain} L2"
        else:
            loss_label = f"{self.loss_domain} L1"
        mantissa, exponent = f"{self.lr:.1e}".split("e")
        return f"{loss_label}, lr {mantissa}e{int(exponent)} cosine, amp {self.amp}"


@dataclass(kw_only=True)
class CheckpointSaved(Event):
    type_name: ClassVar[str] = "checkpoint_saved"
    tag: str = "ckpt"
    dataset: str
    epoch: int
    model_name: str
    path: str = ""
    gpu: int | None = None

    @property
    def message(self) -> str:
        return f"epoch {self.epoch:05d} -> {self.model_name}"


@dataclass(kw_only=True)
class RunStarted(Event):
    type_name: ClassVar[str] = "run_started"
    tag: str = "run"
    dataset: str
    suffix: str
    resumed: bool = False
    gpu: int | None = None

    @property
    def message(self) -> str:
        suffix = " continued" if self.resumed else ""
        return f"{self.dataset} {self.suffix}{suffix}"


@dataclass(kw_only=True)
class JobStarted(Event):
    type_name: ClassVar[str] = "job_started"
    tag: str = "sched"
    dataset: str
    gpu: int | None = None

    @property
    def message(self) -> str:
        target = f"cuda:{self.gpu}" if self.gpu is not None else "training"
        return f"{self.dataset} -> {target}"


@dataclass(kw_only=True)
class ProgressEvent(Event):
    type_name: ClassVar[str] = "progress"
    tag: str = "train"
    dataset: str
    epoch: int
    total_epochs: int
    step: int
    total_steps: int
    loss: float
    psnr: float = 0.0
    baseline_psnr: float = 0.0
    delta: float = 0.0
    lr: float = 1e-3
    speed: float = 0.0
    eta: float = 0.0
    stage: int = 3
    stage_count: int = 3
    stage_label: str = "full res"
    batch: int = 1
    crop: int = 256
    memory_used_gb: float = 0.0
    memory_total_gb: float = 0.0
    gpu: int | None = None

    @property
    def message(self) -> str:
        return ""


@dataclass(kw_only=True)
class EpochFinished(Event):
    type_name: ClassVar[str] = "epoch_finished"
    tag: str = "train"
    dataset: str
    epoch: int
    total_epochs: int
    step: int
    total_steps: int
    loss: float
    psnr: float
    baseline_psnr: float
    delta: float
    l1: float = 0.0
    l2: float = 0.0
    dice: float = 0.0
    perceptual: float = 0.0
    lr: float = 1e-3
    elapsed: float = 0.0
    speed: float = 0.0
    eta: float = 0.0
    stage: int = 3
    stage_count: int = 3
    stage_label: str = "full res"
    batch: int = 1
    crop: int = 256
    memory_used_gb: float = 0.0
    memory_total_gb: float = 0.0
    gpu: int | None = None

    @property
    def message(self) -> str:
        return (
            f"epoch {self.epoch:05d}/{self.total_epochs} step {self.step}/{self.total_steps} "
            f"loss {self.loss:.4f} psnr {self.psnr:.1f} dB "
            f"baseline {self.baseline_psnr:.1f} dB {self.delta:+.1f}"
        )


@dataclass(kw_only=True)
class PreviewSaved(Event):
    type_name: ClassVar[str] = "preview_saved"
    tag: str = "preview"
    dataset: str
    paths: list[str] = field(default_factory=list)
    epoch: int = 0
    gpu: int | None = None

    @property
    def message(self) -> str:
        return f"epoch {self.epoch:05d}: {len(self.paths)} files updated"


@dataclass(kw_only=True)
class RunFinished(Event):
    type_name: ClassVar[str] = "run_finished"
    tag: str = "done"
    dataset: str
    status: str
    reason: str = ""
    final_model: str = ""
    epochs_completed: int = 0
    elapsed: float = 0.0
    psnr: float = 0.0
    baseline_psnr: float = 0.0
    delta: float = 0.0
    gpu: int | None = None

    @property
    def message(self) -> str:
        if self.status == "done":
            return f"{self.dataset}: done, {self.epochs_completed} epochs, psnr {self.psnr:.1f} dB"
        if self.reason:
            return f"{self.dataset}: {self.status}: {self.reason}"
        return f"{self.dataset}: {self.status}"


@dataclass(kw_only=True)
class ErrorEvent(Event):
    type_name: ClassVar[str] = "error_event"
    tag: str = "error"
    level: str = "error"
    dataset: str = ""
    message: str = ""
    hint: str | None = None


_EVENT_TYPES = {cls.type_name: cls for cls in Event.__subclasses__()}


def event_from_dict(data: dict[str, Any]) -> Event:
    type_name = data.get("type")
    cls = _EVENT_TYPES.get(str(type_name))
    if cls is None:
        raise ValueError(f"unknown event type {type_name!r}")
    known = {item.name for item in fields(cls)}
    kwargs: dict[str, Any] = {}
    for name in known:
        if name in data:
            kwargs[name] = data[name]
    if "timestamp" in known and "timestamp" not in kwargs and "time" in data:
        kwargs["timestamp"] = data["time"]
    return cls(**kwargs)
