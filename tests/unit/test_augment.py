import numpy as np
import pytest

from exocat.data import augment

pytestmark = pytest.mark.unit


def pair_frames(h=8, w=8):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    inp = np.stack([x, y, np.full_like(x, 2.0), np.full_like(x, 5.0)], axis=-1)
    gt = np.stack([x * 10, y * 10, np.full_like(x, 20.0), np.full_like(x, 50.0)], axis=-1)
    return inp, gt


def test_disabled_augmentation_returns_identical_arrays():
    inp, gt = pair_frames()
    rng = np.random.default_rng(1)
    out_in, out_gt = augment.augment_pair(
        inp,
        gt,
        colour_in=[True, True, True, False],
        colour_out=[True, True, True, False],
        rng=rng,
        enabled=False,
    )
    assert np.array_equal(out_in, inp)
    assert np.array_equal(out_gt, gt)


def test_spatial_transform_is_applied_identically_to_input_and_gt():
    inp, gt = pair_frames()
    out_in, out_gt = augment.apply_spatial(inp, gt, flip_h=True, flip_v=False, rot90=True)
    assert np.array_equal(out_in, np.rot90(inp[:, ::-1, :], 1, axes=(0, 1)))
    assert np.array_equal(out_gt, np.rot90(gt[:, ::-1, :], 1, axes=(0, 1)))


@pytest.mark.parametrize("flip_h", [False, True])
@pytest.mark.parametrize("flip_v", [False, True])
@pytest.mark.parametrize("rot90", [False, True])
def test_all_spatial_combinations_preserve_pixels_and_shape(flip_h, flip_v, rot90):
    inp, gt = pair_frames()
    out_in, out_gt = augment.apply_spatial(inp, gt, flip_h, flip_v, rot90)
    assert out_in.shape == inp.shape
    assert out_gt.shape == gt.shape
    assert sorted(out_in.reshape(-1, 4).tolist()) == sorted(inp.reshape(-1, 4).tolist())
    assert np.array_equal(out_in[:, :, 3], out_gt[:, :, 3] / 10.0)


def test_exposure_applies_to_colour_channels_only_and_scales_both_frames():
    inp, gt = pair_frames()
    scaled_in, scaled_gt = augment.apply_exposure(
        inp,
        gt,
        colour_in=[True, True, True, False],
        colour_out=[True, True, True, False],
        factor=2.0,
    )
    assert np.array_equal(scaled_in[:, :, :3], inp[:, :, :3] * 2.0)
    assert np.array_equal(scaled_in[:, :, 3], inp[:, :, 3])
    assert np.array_equal(scaled_gt[:, :, :3], gt[:, :, :3] * 2.0)
    assert np.array_equal(scaled_gt[:, :, 3], gt[:, :, 3])


def test_augment_pair_is_deterministic_with_seed_and_can_change_pixels():
    inp, gt = pair_frames(16, 16)
    changed = False
    for seed in range(10):
        out_in, _ = augment.augment_pair(
            inp,
            gt,
            colour_in=[True, True, True, False],
            colour_out=[True, True, True, False],
            rng=np.random.default_rng(seed),
            enabled=True,
        )
        if not np.array_equal(out_in, inp):
            changed = True
            break
    assert changed
    a = augment.augment_pair(
        inp,
        gt,
        colour_in=[True, True, True, False],
        colour_out=[True, True, True, False],
        rng=np.random.default_rng(42),
        enabled=True,
    )
    b = augment.augment_pair(
        inp,
        gt,
        colour_in=[True, True, True, False],
        colour_out=[True, True, True, False],
        rng=np.random.default_rng(42),
        enabled=True,
    )
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_exposure_factor_stays_within_one_stop():
    for seed in range(50):
        rng = np.random.default_rng(seed)
        factor = augment.sample_exposure_factor(rng)
        assert factor == 1.0 or 0.5 <= factor <= 2.0


def test_augment_keeps_spatial_pair_alignment_with_exposure_off():
    inp, gt = pair_frames()
    for seed in range(5):
        rng = np.random.default_rng(seed)
        spatial = augment.SpatialChoice.sample(rng)
        out_in, out_gt = augment.apply_spatial(
            inp, gt, spatial.flip_h, spatial.flip_v, spatial.rot90
        )
        undo_in = np.rot90(out_in, -1, axes=(0, 1)) if spatial.rot90 else out_in
        undo_gt = np.rot90(out_gt, -1, axes=(0, 1)) if spatial.rot90 else out_gt
        if spatial.flip_v:
            undo_in = undo_in[::-1]
            undo_gt = undo_gt[::-1]
        if spatial.flip_h:
            undo_in = undo_in[:, ::-1]
            undo_gt = undo_gt[:, ::-1]
        assert np.array_equal(undo_in, inp)
        assert np.array_equal(undo_gt, gt)
