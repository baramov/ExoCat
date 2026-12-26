"""Contact sheets on training crops and previews on test frames."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from exocat.data import exr
from exocat.data.dataset import CropLoader, DatasetScan
from exocat.training.metrics import MetricCrop, choose_metric_crops

FIXED_VIEW_B = 0.18
FIXED_VIEW_SCALE = float(np.log1p(4.0 / FIXED_VIEW_B))
DIVIDER_COLOR = (58, 58, 58)


def _srgb_oetf(linear: np.ndarray) -> np.ndarray:
    clipped = np.clip(linear, 0.0, 1.0)
    low = 12.92 * clipped
    high = 1.055 * np.power(np.maximum(clipped, 1e-8), 1.0 / 2.4) - 0.055
    return np.where(clipped <= 0.0031308, low, high)


def apply_fixed_view_transform(rgb: np.ndarray) -> np.ndarray:
    array = np.asarray(rgb, dtype=np.float32)
    mapped = np.sign(array) * np.log1p(np.abs(array) / FIXED_VIEW_B) / FIXED_VIEW_SCALE
    encoded = _srgb_oetf(mapped)
    return np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class ViewTransform:
    kind: str
    label: str = "symlog_srgb"
    colorconfig: str = ""
    display: str = ""
    view: str = ""
    fromspace: str = "ACEScg"

    def apply_rgb(self, rgb: np.ndarray) -> np.ndarray:
        if self.kind == "symlog_srgb":
            return apply_fixed_view_transform(rgb)
        return _apply_ocio(rgb, self)


def _apply_ocio(rgb: np.ndarray, vt: ViewTransform) -> np.ndarray:
    import OpenImageIO as oiio

    array = np.ascontiguousarray(rgb, dtype=np.float32)
    height, width, _ = array.shape
    spec = oiio.ImageSpec(width, height, 3, oiio.FLOAT)
    spec.channelnames = ("R", "G", "B")
    src = oiio.ImageBuf(spec)
    if not src.set_pixels(oiio.ROI(0, width, 0, height, 0, 1, 0, 3), array):
        raise RuntimeError(src.geterror())
    dst = oiio.ImageBuf()
    ok = oiio.ImageBufAlgo.ociodisplay(
        dst,
        src,
        display=vt.display,
        view=vt.view,
        fromspace=vt.fromspace,
        colorconfig=vt.colorconfig,
    )
    if not ok:
        raise RuntimeError(dst.geterror())
    pixels = dst.get_pixels(oiio.UINT8)
    if pixels is None:
        raise RuntimeError(dst.geterror())
    return np.ascontiguousarray(pixels, dtype=np.uint8)


def detect_view_transform() -> ViewTransform:
    fallback = ViewTransform(kind="symlog_srgb")
    try:
        import OpenImageIO as oiio
    except ImportError:  # pragma: no cover - OIIO is a project dependency
        return fallback
    if not oiio.supportsOpenColorIO:
        return fallback
    configs = [os.environ.get("OCIO", ""), "ocio://default"]
    seen: set[str] = set()
    for config in configs:
        if config in seen:
            continue
        seen.add(config)
        try:
            cc = oiio.ColorConfig(config or "ocio://default")
            displays = list(cc.getDisplayNames())
            display = next((d for d in displays if "sRGB" in d), displays[0] if displays else "")
            if not display:
                continue
            views = list(cc.getViewNames(display))
            view = next((v for v in views if "ACES" in v and "HDR" not in v), None)
            if view is None:
                view = next((v for v in views if "ACES" in v), views[0] if views else "")
            if not view:
                continue
            return ViewTransform(
                kind="ocio",
                label=f"ocio:{display}:{view}",
                colorconfig=config or "ocio://default",
                display=display,
                view=view,
                fromspace="ACEScg",
            )
        except Exception:
            continue
    return fallback


def channels_to_rgb(pixels: np.ndarray, channels: list[str]) -> np.ndarray:
    array = np.asarray(pixels, dtype=np.float32)
    height, width, count = array.shape
    result = np.zeros((height, width, 3), dtype=np.float32)
    if all(name in channels for name in ("R", "G", "B")):
        for index, name in enumerate(("R", "G", "B")):
            result[:, :, index] = array[:, :, channels.index(name)]
        return result
    if count == 0:
        return result
    if count == 1:
        result[:, :, :] = array[:, :, :1]
        return result
    for index in range(min(3, count)):
        result[:, :, index] = array[:, :, index]
    return result


def compose_panels(
    panels: list[np.ndarray],
    *,
    divider_width: int = 2,
    divider_color: tuple[int, int, int] = DIVIDER_COLOR,
) -> np.ndarray:
    height = panels[0].shape[0]
    pieces: list[np.ndarray] = []
    divider = np.empty((height, divider_width, 3), dtype=np.uint8)
    divider[:, :, :] = divider_color
    for index, panel in enumerate(panels):
        if index > 0:
            pieces.append(divider)
        pieces.append(panel.astype(np.uint8, copy=False))
    return np.concatenate(pieces, axis=1)


def _display_panel(pixels: np.ndarray, channels: list[str], view: ViewTransform) -> np.ndarray:
    return view.apply_rgb(channels_to_rgb(pixels, channels))


def _model_output_raw(
    model: torch.nn.Module,
    input_frame: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(input_frame.transpose(2, 0, 1))).unsqueeze(0)
    tensor = tensor.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        output = model(tensor)
    return output[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)


def generate_contact_sheet(
    *,
    dataset: DatasetScan,
    loader: CropLoader,
    model: torch.nn.Module,
    epoch: int,
    output_dir: Path,
    suffix: str,
    view: ViewTransform,
    device: torch.device,
    rows: int = 4,
    crops: list[MetricCrop] | None = None,
) -> Path:
    was_training = model.training
    model.eval()
    if crops is None:
        crops = choose_metric_crops(
            len(dataset.pairs),
            dataset.width,
            dataset.height,
            dataset.crop_size,
            seed=dataset.crop_size + 17,
            count=rows,
        )
    selected = crops[:rows]
    sheet_rows: list[np.ndarray] = []
    for crop in selected:
        input_crop, gt_crop = loader.load_pair(crop.frame, crop.x, crop.y, dataset.crop_size)
        output_raw = _model_output_raw(model, input_crop, device)
        panels = [
            _display_panel(input_crop, dataset.channels_in, view),
            _display_panel(gt_crop, dataset.channels_out, view),
            _display_panel(output_raw, dataset.channels_out, view),
        ]
        sheet_rows.append(compose_panels(panels))
    if sheet_rows:
        divider = np.empty((2, sheet_rows[0].shape[1], 3), dtype=np.uint8)
        divider[:, :, :] = DIVIDER_COLOR
        pieces: list[np.ndarray] = []
        for index, row in enumerate(sheet_rows):
            if index > 0:
                pieces.append(divider)
            pieces.append(row)
        sheet = np.concatenate(pieces, axis=0)
    else:
        sheet = np.zeros((8, 8, 3), dtype=np.uint8)
    path = output_dir / f"contact_sheets_{suffix}" / f"epoch_{epoch:05d}.png"
    exr.write_png(path, sheet)
    if was_training:
        model.train()
    return path


def generate_test_previews(
    *,
    dataset: DatasetScan,
    loader: CropLoader,
    model: torch.nn.Module,
    output_dir: Path,
    suffix: str,
    view: ViewTransform,
    device: torch.device,
) -> list[tuple[Path, Path]]:
    if not dataset.test_files:
        return []
    was_training = model.training
    model.eval()
    folder = output_dir / f"previews_{suffix}"
    results: list[tuple[Path, Path]] = []
    for test_path in dataset.test_files:
        input_frame = loader.load_test_frame(test_path)
        output_raw = _model_output_raw(model, input_frame, device)
        input_panel = _display_panel(input_frame, dataset.channels_in, view)
        output_panel = _display_panel(output_raw, dataset.channels_out, view)
        png_path = folder / f"{test_path.stem}.png"
        exr_path = folder / f"{test_path.stem}.exr"
        exr.write_png(png_path, compose_panels([input_panel, output_panel]))
        exr.write_exr(exr_path, output_raw, dataset.channels_out, dtype="float")
        results.append((png_path, exr_path))
    if was_training:
        model.train()
    return results
