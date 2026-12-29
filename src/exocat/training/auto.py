"""Automatic model-size and batch-size selection, memory probing and OOM recovery."""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psutil
import torch

from exocat.config import MAX_BATCH_SIZE, Settings
from exocat.errors import ConfigError
from exocat.models.sizes import channels_for_size
from exocat.models.wrapper import ModelSpec

HEADROOM = 0.85
Measure = Callable[[str, int], int | None]
_GROUP_NORM = 8


@dataclass
class AutoResult:
    model_size: str
    batch_size: int
    probe: dict[str, Any] = field(default_factory=dict)


def available_devices() -> list[str]:
    devices = ["auto", "cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def resolve_device(requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ConfigError("CUDA device is not available on this machine")
        return "cuda"
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ConfigError("MPS device is not available on this machine")
        return "mps"
    if requested == "cpu":
        return "cpu"
    raise ConfigError(f"unknown device {requested!r}")


def available_memory_bytes(device: str) -> int:
    kind = torch.device(device).type
    if kind == "cuda" and torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info()
        return int(free)
    system_available = int(psutil.virtual_memory().available)
    if kind == "mps" and torch.backends.mps.is_available():
        try:
            recommended = int(torch.mps.recommended_max_memory())
        except (AttributeError, RuntimeError):
            recommended = 0
        if recommended > 0:
            return min(recommended, system_available)
    return system_available


def _convblock_params(in_channels: int, out_channels: int) -> int:
    conv1 = in_channels * out_channels * 9 + out_channels
    conv2 = out_channels * out_channels * 9 + out_channels
    norms = 4 * out_channels
    return conv1 + conv2 + norms


def parameter_count(size: str, cin: int, cout: int) -> int:
    channels = channels_for_size(size)
    total = 0
    for index, current in enumerate(channels):
        previous = cin if index == 0 else channels[index - 1]
        total += _convblock_params(previous, current)
    for index in range(len(channels) - 2, -1, -1):
        total += _convblock_params(channels[index + 1] + channels[index], channels[index])
    total += channels[0] * cout + cout
    return total


def estimate_memory_bytes(size: str, batch: int, cin: int, cout: int, crop: int) -> int:
    params = parameter_count(size, cin, cout)
    fixed = params * 16 + 4096
    channels = channels_for_size(size)
    activation_elements = 0.0
    for index, current in enumerate(channels):
        spatial = max(1, (crop + (1 << index) - 1) // (1 << index))
        activation_elements += 14.0 * current * spatial * spatial
    for index in range(len(channels) - 2, -1, -1):
        spatial = max(1, (crop + (1 << index) - 1) // (1 << index))
        activation_elements += 18.0 * channels[index] * spatial * spatial
    activation_bytes = int(activation_elements * batch * 4 * 1.5)
    return int(fixed + activation_bytes)


def is_oom_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    needles = (
        "out of memory",
        "outofmemory",
        "can't allocate memory",
        "cannot allocate memory",
        "alloc failed",
    )
    return any(needle in message for needle in needles)


def reduce_batch(batch: int) -> int:
    return max(1, batch // 2)


def _search_max_batch(
    measure: Measure, size: str, budget: int, max_batch: int = MAX_BATCH_SIZE
) -> int:
    low, high = 1, max(1, min(MAX_BATCH_SIZE, max_batch))
    best = 0
    while low <= high:
        mid = (low + high) // 2
        peak = measure(size, mid)
        if peak is not None and peak <= budget:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    return best


def _measure_actual(
    size: str,
    batch: int,
    cin: int,
    cout: int,
    crop: int,
    device: str,
) -> int | None:
    target_device = torch.device(device)
    spec = ModelSpec(
        size=size,
        cin=cin,
        cout=cout,
        norm_in=[1.0] * cin,
        norm_out=[1.0] * cout,
        residual=False,
        residual_map=[],
    )
    model = spec.build().to(target_device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(batch, cin, crop, crop, device=target_device)
    target = torch.randn(batch, cout, crop, crop, device=target_device)
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(target_device)
    elif target_device.type == "mps":
        torch.mps.empty_cache()
    try:
        output = model.forward_norm(x)  # type: ignore[operator]
        loss = (output - target).abs().mean()
        loss.backward()
        optimizer.step()
        if target_device.type == "cuda":
            peak = float(torch.cuda.max_memory_allocated(target_device))
        elif target_device.type == "mps":
            peak = float(torch.mps.driver_allocated_memory())
        else:
            peak = 0.0
        return int(peak)
    except RuntimeError as exc:
        if is_oom_error(exc):
            return None
        raise
    finally:
        del model, optimizer, x, target
        gc.collect()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()
        elif target_device.type == "mps":
            torch.mps.empty_cache()


def _validate_on_device(
    size: str,
    batch: int,
    budget: int,
    cin: int,
    cout: int,
    crop: int,
    device: str,
) -> tuple[int, int | None]:
    attempts = 0
    while batch >= 1 and attempts < 4:
        attempts += 1
        peak = _measure_actual(size, batch, cin, cout, crop, device)
        if peak is not None and peak <= budget:
            return batch, peak
        if peak is not None and peak > 0 and batch > 1:
            scaled = int(batch * budget / peak * 0.9)
            batch = max(1, min(batch - 1, scaled))
        elif batch > 1:
            batch //= 2
        else:
            return 0, peak
    return 0, None


def _make_probe(
    measure: Measure | None,
    cin: int,
    cout: int,
    crop: int,
) -> Measure:
    if measure is not None:
        return measure

    def analytic(size: str, batch: int) -> int:
        return estimate_memory_bytes(size, batch, cin, cout, crop)

    return analytic


def _candidate(
    settings: Settings,
    probe: Measure,
    budget: int,
    max_batch: int = MAX_BATCH_SIZE,
) -> AutoResult | None:
    explicit_batch = None if settings.batch_size == "auto" else int(settings.batch_size)
    sizes = ["L", "M", "S"] if settings.model_size == "auto" else [settings.model_size]
    for size in sizes:
        minimum = 8 if size == "L" else 4 if size == "M" else 1
        if explicit_batch is not None:
            peak = probe(size, explicit_batch)
            fits = peak is not None and peak <= budget
            if fits or size == "S":
                return AutoResult(size, explicit_batch, {"mode": "batch-set"})
            continue
        batch = _search_max_batch(probe, size, budget, max_batch)
        if batch >= minimum:
            return AutoResult(size, batch, {"mode": "auto"})
        if size == "S":
            return AutoResult("S", max(1, batch), {"mode": "fallback"})
    return None


def resolve_auto(
    settings: Settings,
    *,
    cin: int,
    cout: int,
    crop: int,
    device: str,
    measure: Measure | None = None,
    memory_budget: int | None = None,
    max_batch: int | None = None,
) -> AutoResult:
    settings.validate()
    budget = (
        int(memory_budget)
        if memory_budget is not None
        else int(available_memory_bytes(device) * HEADROOM)
    )
    probe = _make_probe(measure, cin, cout, crop)
    explicit_both = settings.model_size != "auto" and settings.batch_size != "auto"
    if explicit_both:
        return AutoResult(
            settings.model_size,
            int(settings.batch_size),
            {"mode": "explicit", "memory_budget_bytes": budget},
        )
    batch_cap = MAX_BATCH_SIZE if max_batch is None else max(1, min(MAX_BATCH_SIZE, max_batch))
    result = _candidate(settings, probe, budget, batch_cap)
    if result is None:
        fallback_size = "S" if settings.model_size == "auto" else settings.model_size
        fallback_batch = 1 if settings.batch_size == "auto" else int(settings.batch_size)
        result = AutoResult(fallback_size, fallback_batch, {"mode": "fallback"})
    result.probe["memory_budget_bytes"] = budget
    if explicit_both or measure is not None:
        return result
    if torch.device(device).type not in {"cuda", "mps"}:
        return result
    validated_batch, peak = _validate_on_device(
        result.model_size, result.batch_size, budget, cin, cout, crop, device
    )
    minimum = 8 if result.model_size == "L" else 4 if result.model_size == "M" else 1
    if validated_batch >= minimum:
        result.batch_size = validated_batch
        result.probe["measured_peak_bytes"] = peak
        return result
    if settings.model_size == "auto" and result.model_size != "S":
        next_size = "M" if result.model_size == "L" else "S"
        next_settings = Settings(
            **{**settings.to_dict(), "model_size": next_size, "batch_size": "auto"}
        )
        return resolve_auto(
            next_settings,
            cin=cin,
            cout=cout,
            crop=crop,
            device=device,
            measure=None,
            memory_budget=budget,
        )
    result.batch_size = max(1, validated_batch)
    result.probe["measured_peak_bytes"] = peak
    return result
