"""Data-contract constants and pure helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import numpy as np

KINDS = ("in", "gt", "test")
SHOT_FILE_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<kind>in|gt|test)_(?P<frame>\d+)\.exr$", re.IGNORECASE
)

CHANNEL_CLASSES = ("colour", "matte", "data")
DEFAULT_CHANNEL_CLASSES = {"R": "colour", "G": "colour", "B": "colour", "A": "matte"}

LOSS_DOMAINS = ("symlog", "linear")
MODEL_SIZES = ("auto", "S", "M", "L")
DEVICES = ("auto", "cpu", "mps", "cuda")

TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


@dataclass(frozen=True)
class ShotFile:
    prefix: str
    kind: str
    frame: int
    frame_text: str

    @property
    def pair_key(self) -> int:
        return self.frame


def parse_shot_filename(name: str) -> ShotFile | None:
    match = SHOT_FILE_RE.match(name)
    if match is None:
        return None
    frame_text = match.group("frame")
    return ShotFile(
        prefix=match.group("prefix"),
        kind=match.group("kind").lower(),
        frame=int(frame_text),
        frame_text=frame_text,
    )


def classify_channel(name: str, overrides: dict[str, str] | None = None) -> str:
    if overrides and name in overrides:
        return overrides[name]
    return DEFAULT_CHANNEL_CLASSES.get(name, "data")


def format_timestamp(moment: datetime | None = None) -> str:
    return (moment or datetime.now()).strftime(TIMESTAMP_FORMAT)


def symlog(x: np.ndarray, b: float) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x) / b)


def symlog_inverse(y: np.ndarray, b: float) -> np.ndarray:
    return np.sign(y) * np.expm1(np.abs(y)) * b
