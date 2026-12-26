"""Per-channel normalisation statistics for a dataset."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DEFAULT_MAX_SAMPLES = 1_000_000


@dataclass
class NormResult:
    norms: dict[str, float]
    percentiles: dict[str, float]
    warnings: list[str] = field(default_factory=list)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)


def nice_round(value: float) -> float:
    if value <= 0 or not math.isfinite(value):
        return 1.0
    exponent = math.floor(math.log10(value))
    mantissa = value / (10.0**exponent)
    candidates = (1.0, 2.0, 5.0, 10.0)
    best = min(candidates, key=lambda c: abs(mantissa - c))
    if best == 10.0:
        exponent += 1
        best = 1.0
    return float(f"{best}e{exponent}")


def _norm_from_percentile(name: str, p995: float, is_constant: bool) -> tuple[float, str | None]:
    if is_constant:
        return 1.0, f"constant channel {name}: norm 1"
    if p995 <= 4.0:
        return 1.0, None
    return nice_round(1.0 / p995), None


class NormAccumulator:
    def __init__(
        self,
        channels: list[str],
        *,
        max_samples: int = DEFAULT_MAX_SAMPLES,
    ) -> None:
        self.channels = list(channels)
        self.max_samples = max_samples
        self._counts = np.zeros(len(self.channels), dtype=np.int64)
        self._mins = np.full(len(self.channels), np.inf, dtype=np.float64)
        self._maxs = np.full(len(self.channels), -np.inf, dtype=np.float64)
        self._signed_mins = np.full(len(self.channels), np.inf, dtype=np.float64)
        self._signed_maxs = np.full(len(self.channels), -np.inf, dtype=np.float64)
        self._samples: list[list[np.ndarray]] = [[] for _ in self.channels]

    def add_frame(self, frame: np.ndarray) -> None:
        array = np.asarray(frame, dtype=np.float32)
        if array.ndim != 3 or array.shape[2] != len(self.channels):
            raise ValueError(
                f"frame shape {array.shape} does not match channels {len(self.channels)}"
            )
        height, width, count = array.shape
        pixels_per_channel = height * width
        for index in range(count):
            raw = array[:, :, index].reshape(-1)
            values = np.abs(raw)
            if values.size == 0:
                continue
            self._counts[index] += values.size
            prev_min = float(self._mins[index])
            prev_max = float(self._maxs[index])
            self._mins[index] = min(prev_min, float(values.min()))
            self._maxs[index] = max(prev_max, float(values.max()))
            self._signed_mins[index] = min(float(self._signed_mins[index]), float(raw.min()))
            self._signed_maxs[index] = max(float(self._signed_maxs[index]), float(raw.max()))
            budget = max(1024, self.max_samples // 64)
            stride = max(1, pixels_per_channel // budget)
            self._samples[index].append(values[::stride])

    def result(self) -> NormResult:
        norms: dict[str, float] = {}
        percentiles: dict[str, float] = {}
        warnings: list[str] = []
        ranges: dict[str, tuple[float, float]] = {}
        for index, name in enumerate(self.channels):
            if self._counts[index] == 0:
                norms[name] = 1.0
                percentiles[name] = 0.0
                ranges[name] = (0.0, 0.0)
                warnings.append(f"constant channel {name}: norm 1")
                continue
            sample = np.concatenate(self._samples[index]) if self._samples[index] else np.zeros(1)
            if sample.size > self.max_samples:
                step = int(math.ceil(sample.size / self.max_samples))
                sample = sample[::step]
            p995 = float(np.percentile(np.abs(sample), 99.5))
            percentiles[name] = p995
            ranges[name] = (float(self._signed_mins[index]), float(self._signed_maxs[index]))
            is_constant = bool(self._signed_mins[index] == self._signed_maxs[index])
            norm, warning = _norm_from_percentile(name, p995, is_constant)
            norms[name] = norm
            if warning:
                warnings.append(warning)
        return NormResult(norms=norms, percentiles=percentiles, warnings=warnings, ranges=ranges)


def compute_norms(
    frames: list[np.ndarray],
    channels: list[str],
    *,
    max_samples: int = DEFAULT_MAX_SAMPLES,
) -> NormResult:
    accumulator = NormAccumulator(channels, max_samples=max_samples)
    for frame in frames:
        accumulator.add_frame(frame)
    return accumulator.result()


def apply_norm(pixels: np.ndarray, channels: list[str], norms: dict[str, float]) -> np.ndarray:
    scale = np.array([norms.get(name, 1.0) for name in channels], dtype=np.float32)
    return np.asarray(pixels, dtype=np.float32) * scale


def undo_norm(pixels: np.ndarray, channels: list[str], norms: dict[str, float]) -> np.ndarray:
    scale = np.array([norms.get(name, 1.0) for name in channels], dtype=np.float32)
    return np.asarray(pixels, dtype=np.float32) / scale
