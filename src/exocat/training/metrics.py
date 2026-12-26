"""Metric crops, PSNR against baseline, CSV metrics logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from exocat.data.dataset import CropLoader, DatasetScan
from exocat.training.losses import LossComputer

METRICS_COLUMNS = [
    "epoch",
    "step",
    "loss",
    "psnr",
    "baseline_psnr",
    "delta",
    "l1",
    "l2",
    "dice",
    "perceptual",
    "lr",
    "elapsed_s",
]


@dataclass(frozen=True)
class MetricCrop:
    frame: int
    x: int
    y: int


def choose_metric_crops(
    num_pairs: int,
    width: int,
    height: int,
    crop_size: int,
    seed: int,
    count: int = 8,
) -> list[MetricCrop]:
    if num_pairs <= 0:
        return []
    rng = np.random.default_rng(seed)
    selected = min(count, num_pairs)
    frames = rng.choice(num_pairs, size=selected, replace=False)
    crops: list[MetricCrop] = []
    max_x = width - crop_size
    max_y = height - crop_size
    for frame in frames:
        x = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        y = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        crops.append(MetricCrop(frame=int(frame), x=x, y=y))
    return crops


def psnr_db(pred_norm: np.ndarray, target_norm: np.ndarray, peak: float = 1.0) -> float:
    pred = np.asarray(pred_norm, dtype=np.float64)
    target = np.asarray(target_norm, dtype=np.float64)
    mse = np.mean((pred - target) ** 2, axis=(0, 1))
    mse = np.maximum(mse, 1e-12)
    channel_psnr = 10.0 * np.log10((peak * peak) / mse)
    return float(np.mean(channel_psnr))


def baseline_output(
    input_crop: np.ndarray,
    channels_in: list[str],
    channels_out: list[str],
    norm_out: dict[str, float],
) -> np.ndarray:
    height, width, _ = input_crop.shape
    result = np.zeros((height, width, len(channels_out)), dtype=np.float32)
    for index, name in enumerate(channels_out):
        if name in channels_in:
            source = input_crop[:, :, channels_in.index(name)]
            result[:, :, index] = source * float(norm_out.get(name, 1.0))
    return result


def quality_warning(psnr: float, threshold: float | None) -> str | None:
    if threshold is None:
        return None
    if psnr < threshold:
        return f"PSNR {psnr:.1f} dB is below quality threshold {threshold:.1f} dB"
    return None


def evaluate_metrics(
    *,
    model: torch.nn.Module,
    dataset: DatasetScan,
    loader: CropLoader,
    crops: list[MetricCrop],
    criterion: LossComputer,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    norm_out = torch.tensor(
        [dataset.norm_out.get(name, 1.0) for name in dataset.channels_out],
        dtype=torch.float32,
        device=device,
    ).view(1, -1, 1, 1)
    losses: list[float] = []
    l1s: list[float] = []
    l2s: list[float] = []
    dices: list[float] = []
    perceptuals: list[float] = []
    psnrs: list[float] = []
    baselines: list[float] = []
    with torch.no_grad():
        for crop in crops:
            input_crop, gt_crop = loader.load_pair(crop.frame, crop.x, crop.y, dataset.crop_size)
            x = torch.from_numpy(np.ascontiguousarray(input_crop.transpose(2, 0, 1))).unsqueeze(0)
            x = x.to(device)
            gt = torch.from_numpy(np.ascontiguousarray(gt_crop.transpose(2, 0, 1))).unsqueeze(0)
            target_norm = gt.to(device) * norm_out
            pred_norm = model.forward_norm(x)  # type: ignore[operator]
            total, parts = criterion.compute(pred_norm.float(), target_norm.float())
            losses.append(float(total.item()))
            l1s.append(parts["l1"])
            l2s.append(parts["l2"])
            dices.append(parts["dice"])
            perceptuals.append(parts["perceptual"])
            pred_np = pred_norm[0].permute(1, 2, 0).detach().cpu().numpy()
            target_np = target_norm[0].permute(1, 2, 0).detach().cpu().numpy()
            psnrs.append(psnr_db(pred_np, target_np))
            baseline_np = baseline_output(
                input_crop, dataset.channels_in, dataset.channels_out, dataset.norm_out
            )
            baselines.append(psnr_db(baseline_np, target_np))
    if was_training:
        model.train()
    if not crops:
        return {
            "loss": 0.0,
            "psnr": 0.0,
            "baseline_psnr": 0.0,
            "delta": 0.0,
            "l1": 0.0,
            "l2": 0.0,
            "dice": 0.0,
            "perceptual": 0.0,
        }
    psnr = float(np.mean(psnrs))
    baseline = float(np.mean(baselines))
    return {
        "loss": float(np.mean(losses)),
        "psnr": psnr,
        "baseline_psnr": baseline,
        "delta": psnr - baseline,
        "l1": float(np.mean(l1s)),
        "l2": float(np.mean(l2s)),
        "dice": float(np.mean(dices)),
        "perceptual": float(np.mean(perceptuals)),
    }


def append_metrics_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_COLUMNS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)
