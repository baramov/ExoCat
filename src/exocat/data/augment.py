"""Pair-preserving spatial and exposure augmentations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpatialChoice:
    flip_h: bool
    flip_v: bool
    rot90: bool

    @classmethod
    def sample(cls, rng: np.random.Generator) -> SpatialChoice:
        return cls(
            flip_h=bool(rng.random() < 0.5),
            flip_v=bool(rng.random() < 0.5),
            rot90=bool(rng.random() < 0.5),
        )


def apply_spatial(
    input_crop: np.ndarray,
    gt_crop: np.ndarray,
    flip_h: bool,
    flip_v: bool,
    rot90: bool,
) -> tuple[np.ndarray, np.ndarray]:
    def transform(array: np.ndarray) -> np.ndarray:
        result = array
        if flip_v:
            result = result[::-1, :, :]
        if flip_h:
            result = result[:, ::-1, :]
        if rot90:
            result = np.rot90(result, 1, axes=(0, 1))
        return np.ascontiguousarray(result)

    return transform(input_crop), transform(gt_crop)


def sample_exposure_factor(rng: np.random.Generator) -> float:
    if rng.random() >= 0.5:
        return 1.0
    stops = float(rng.uniform(-1.0, 1.0))
    return float(2.0**stops)


def apply_exposure(
    input_crop: np.ndarray,
    gt_crop: np.ndarray,
    *,
    colour_in: list[bool],
    colour_out: list[bool],
    factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    if factor == 1.0:
        return input_crop, gt_crop
    result_in = np.array(input_crop, copy=True)
    result_gt = np.array(gt_crop, copy=True)
    mask_in = np.asarray(colour_in, dtype=bool)
    mask_out = np.asarray(colour_out, dtype=bool)
    result_in[:, :, mask_in] *= factor
    result_gt[:, :, mask_out] *= factor
    return result_in, result_gt


def augment_pair(
    input_crop: np.ndarray,
    gt_crop: np.ndarray,
    *,
    colour_in: list[bool],
    colour_out: list[bool],
    rng: np.random.Generator,
    enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if not enabled:
        return input_crop, gt_crop
    spatial = SpatialChoice.sample(rng)
    out_in, out_gt = apply_spatial(
        input_crop, gt_crop, spatial.flip_h, spatial.flip_v, spatial.rot90
    )
    factor = sample_exposure_factor(rng)
    return apply_exposure(out_in, out_gt, colour_in=colour_in, colour_out=colour_out, factor=factor)
