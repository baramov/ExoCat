"""OpenImageIO wrapper for scene-linear EXR reading, crops and writing."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

from exocat.errors import DataError

SUPPORTED_DTYPES = ("half", "float")


@dataclass(frozen=True)
class ExrInfo:
    width: int
    height: int
    channels: list[str]
    dtype: str


def _open_input(path: Path) -> oiio.ImageInput:
    try:
        handle = oiio.ImageInput.open(str(path))
    except Exception as exc:  # pragma: no cover - defensive around C++ binding
        raise DataError(f"cannot read EXR file {path.name}: {exc}") from exc
    if handle is None:
        message = oiio.geterror()
        raise DataError(f"cannot read EXR file {path.name}: {message or 'unreadable'}")
    return handle


def read_info(path: Path) -> ExrInfo:
    handle = _open_input(path)
    try:
        format_name = str(handle.format_name()).lower()
        if "exr" not in format_name:
            raise DataError(f"{path.name} is not an EXR file (format: {format_name})")
        spec = handle.spec()
        if spec.width <= 0 or spec.height <= 0 or spec.nchannels <= 0:
            raise DataError(f"EXR file {path.name} has invalid dimensions or channels")
        channels = [str(name) for name in spec.channelnames]
        formats = [str(spec.channelformat(i)) for i in range(spec.nchannels)]
        unique = set(formats)
        if len(unique) != 1:
            raise DataError(
                f"EXR file {path.name} has mixed channel formats: {sorted(unique)}; "
                "half or float is required"
            )
        dtype = formats[0]
        if dtype not in SUPPORTED_DTYPES:
            raise DataError(
                f"EXR file {path.name} has unsupported pixel type {dtype}; half or float is required"
            )
        return ExrInfo(width=spec.width, height=spec.height, channels=channels, dtype=dtype)
    finally:
        handle.close()


def _select_channels(
    path: Path,
    pixels: np.ndarray,
    available: list[str],
    channels: list[str] | None,
) -> np.ndarray:
    if channels is None:
        return pixels
    missing = [name for name in channels if name not in available]
    if missing:
        raise DataError(f"EXR file {path.name} is missing channels: {', '.join(missing)}")
    indices = [available.index(name) for name in channels]
    return np.ascontiguousarray(pixels[:, :, indices])


def read_frame(path: Path, channels: list[str] | None = None) -> np.ndarray:
    handle = _open_input(path)
    try:
        format_name = str(handle.format_name()).lower()
        if "exr" not in format_name:
            raise DataError(f"{path.name} is not an EXR file (format: {format_name})")
        spec = handle.spec()
        available = [str(name) for name in spec.channelnames]
        try:
            pixels = handle.read_image(oiio.FLOAT)
        except Exception as exc:  # pragma: no cover - defensive around C++ binding
            raise DataError(f"cannot read EXR file {path.name}: {exc}") from exc
        if pixels is None:
            message = handle.geterror() or "decode failed"
            raise DataError(f"cannot read EXR file {path.name}: {message}")
        array = np.asarray(pixels, dtype=np.float32)
        if array.ndim == 2:
            array = array[:, :, None]
        return _select_channels(path, array, available, channels)
    finally:
        handle.close()


def read_crop(
    path: Path,
    x: int,
    y: int,
    width: int,
    height: int,
    channels: list[str] | None = None,
) -> np.ndarray:
    if width <= 0 or height <= 0 or x < 0 or y < 0:
        raise DataError(f"invalid crop for {path.name}: x={x} y={y} {width}x{height}")
    buf = oiio.ImageBuf(str(path))
    if buf.has_error:
        raise DataError(f"cannot read EXR file {path.name}: {buf.geterror()}")
    spec = buf.spec()
    if x + width > spec.width or y + height > spec.height:
        raise DataError(
            f"crop {width}x{height} at ({x}, {y}) exceeds {path.name} "
            f"size {spec.width}x{spec.height}"
        )
    available = [str(name) for name in spec.channelnames]
    roi = oiio.ROI(
        spec.x + x,
        spec.x + x + width,
        spec.y + y,
        spec.y + y + height,
        0,
        1,
        0,
        spec.nchannels,
    )
    pixels = buf.get_pixels(oiio.FLOAT, roi)
    if pixels is None:
        raise DataError(f"cannot read crop from {path.name}: {buf.geterror()}")
    array = np.asarray(pixels, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.shape[:2] != (height, width):
        raise DataError(
            f"unexpected crop shape {array.shape[:2]} for {path.name}, expected {(height, width)}"
        )
    return _select_channels(path, array, available, channels)


def _write_with_temp(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}")
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def write_exr(
    path: Path,
    pixels: np.ndarray,
    channel_names: list[str],
    dtype: str = "float",
) -> None:
    if dtype not in SUPPORTED_DTYPES:
        raise DataError(f"unsupported EXR dtype {dtype}; half or float is required")
    array = np.ascontiguousarray(pixels, dtype=np.float32)
    if array.ndim != 3:
        raise DataError(f"EXR pixels must be HxWxC, got shape {array.shape}")
    height, width, count = array.shape
    if count != len(channel_names) or not channel_names:
        raise DataError(
            f"channel name count {len(channel_names)} does not match pixel channels {count}"
        )
    format_desc = oiio.HALF if dtype == "half" else oiio.FLOAT

    def write(target: Path) -> None:
        spec = oiio.ImageSpec(width, height, count, format_desc)
        spec.channelnames = tuple(channel_names)
        out = oiio.ImageOutput.create(str(target))
        if out is None:
            raise DataError(f"cannot create EXR writer for {path.name}: {oiio.geterror()}")
        try:
            if not out.open(str(target), spec):
                raise DataError(f"cannot open EXR {path.name} for writing: {out.geterror()}")
            if not out.write_image(array):
                raise DataError(f"cannot write EXR {path.name}: {out.geterror()}")
        finally:
            out.close()

    _write_with_temp(path, write)


def write_png(path: Path, rgb: np.ndarray) -> None:
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3:
        raise DataError(f"PNG pixels must be HxWx3, got shape {array.shape}")
    image = np.ascontiguousarray(array, dtype=np.uint8)
    height, width, _ = image.shape

    def write(target: Path) -> None:
        spec = oiio.ImageSpec(width, height, 3, oiio.UINT8)
        spec.channelnames = ("R", "G", "B")
        out = oiio.ImageOutput.create(str(target))
        if out is None:
            raise DataError(f"cannot create PNG writer for {path.name}: {oiio.geterror()}")
        try:
            if not out.open(str(target), spec):
                raise DataError(f"cannot open PNG {path.name} for writing: {out.geterror()}")
            if not out.write_image(image):
                raise DataError(f"cannot write PNG {path.name}: {out.geterror()}")
        finally:
            out.close()

    _write_with_temp(path, write)
