"""U-Net size table."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSize:
    name: str
    levels: int
    base_channels: int
    channels: tuple[int, ...]
    frame_multiple: int


SIZES: dict[str, ModelSize] = {
    "S": ModelSize("S", 4, 32, (32, 64, 128, 256), 16),
    "M": ModelSize("M", 5, 48, (48, 96, 192, 384, 768), 32),
    "L": ModelSize("L", 6, 64, (64, 128, 256, 512, 1024, 2048), 64),
}


def channels_for_size(name: str) -> tuple[int, ...]:
    return SIZES[name].channels
