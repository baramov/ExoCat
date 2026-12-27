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


class MetricEvaluator:
    def __init__(
        self,
        *,
        dataset: DatasetScan,
        loader: CropLoader,
        crops: list[MetricCrop],
        device: torch.device,
    ) -> None:
        self.count = len(crops)
        if not crops:
            self.x: torch.Tensor | None = None
            self.target_norm: torch.Tensor | None = None
            self.baseline_psnr = 0.0
            return
        norm_out_values = [float(dataset.norm_out.get(name, 1.0)) for name in dataset.channels_out]
        inputs: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        baselines: list[float] = []
        for crop in crops:
            input_crop, gt_crop = loader.load_pair(crop.frame, crop.x, crop.y, dataset.crop_size)
            inputs.append(np.ascontiguousarray(input_crop.transpose(2, 0, 1)))
            targets.append(np.ascontiguousarray(gt_crop.transpose(2, 0, 1)))
            baseline_np = baseline_output(
                input_crop, dataset.channels_in, dataset.channels_out, dataset.norm_out
            )
            target_norm_np = gt_crop * np.asarray(norm_out_values, dtype=np.float32)
            baselines.append(psnr_db(baseline_np, target_norm_np))
        x = torch.from_numpy(np.stack(inputs)).float().to(device)
        target = torch.from_numpy(np.stack(targets)).float().to(device)
        norm_out = torch.tensor(norm_out_values, dtype=torch.float32, device=device).view(
            1, -1, 1, 1
        )
        self.x = x
        self.target_norm = target * norm_out
        self.baseline_psnr = float(np.mean(baselines))

    def evaluate(
        self,
        *,
        model: torch.nn.Module,
        criterion: LossComputer,
    ) -> dict[str, float]:
        if self.x is None or self.target_norm is None:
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
        was_training = model.training
        model.eval()
        with torch.no_grad():
            pred_norm = model.forward_norm(self.x)  # type: ignore[operator]
            total, parts = criterion.compute(pred_norm.float(), self.target_norm.float())
            pred_np = pred_norm.detach().to(torch.float32).cpu().numpy()
            target_np = self.target_norm.detach().to(torch.float32).cpu().numpy()
        if was_training:
            model.train()
        diff = pred_np.astype(np.float64) - target_np.astype(np.float64)
        mse = np.maximum(np.mean(diff * diff, axis=(2, 3)), 1e-12)
        channel_psnr = 10.0 * np.log10(1.0 / mse)
        psnr = float(np.mean(channel_psnr))
        baseline = self.baseline_psnr
        return {
            "loss": float(total.item()),
            "psnr": psnr,
            "baseline_psnr": baseline,
            "delta": psnr - baseline,
            "l1": parts["l1"],
            "l2": parts["l2"],
            "dice": parts["dice"],
            "perceptual": parts["perceptual"],
        }


def evaluate_metrics(
    *,
    model: torch.nn.Module,
    dataset: DatasetScan,
    loader: CropLoader,
    crops: list[MetricCrop],
    criterion: LossComputer,
    device: torch.device,
) -> dict[str, float]:
    evaluator = MetricEvaluator(dataset=dataset, loader=loader, crops=crops, device=device)
    return evaluator.evaluate(model=model, criterion=criterion)


def append_metrics_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_COLUMNS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)
