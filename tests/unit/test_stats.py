import numpy as np
import pytest

from exocat.data import stats

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("p995", "expected"),
    [
        (100.0, 0.01),
        (10.0, 0.1),
        (4.5, 0.2),
        (5.0, 0.2),
        (25.0, 0.05),
        (250.0, 0.005),
        (7.0, 0.1),
    ],
)
def test_nice_norm_rounds_to_round_numbers(p995, expected):
    assert stats.nice_round(1.0 / p995) == pytest.approx(expected)


def test_norm_is_one_when_percentile_not_greater_than_four():
    frame = np.linspace(-4.0, 4.0, 100, dtype=np.float32).reshape(10, 10, 1)
    result = stats.compute_norms([frame], ["depth.Z"])
    assert result.norms == {"depth.Z": 1.0}
    assert result.warnings == []
    assert result.percentiles["depth.Z"] == pytest.approx(3.98, abs=0.05)


def test_norm_uses_995_percentile_of_absolute_values():
    values = np.linspace(-100.0, 100.0, 10000, dtype=np.float32).reshape(100, 100, 1)
    result = stats.compute_norms([values], ["depth.Z"])
    assert result.percentiles["depth.Z"] == pytest.approx(99.5, rel=1e-2)
    assert result.norms["depth.Z"] == pytest.approx(0.01)


def test_norm_is_per_channel_and_spans_all_frames():
    f1 = np.stack(
        [np.full((4, 4), 1.0, dtype=np.float32), np.full((4, 4), 500.0, dtype=np.float32)],
        axis=-1,
    )
    f2 = np.stack(
        [np.full((4, 4), 3.0, dtype=np.float32), np.full((4, 4), 1000.0, dtype=np.float32)],
        axis=-1,
    )
    result = stats.compute_norms([f1, f2], ["R", "depth.Z"])
    assert result.norms["R"] == 1.0
    assert result.norms["depth.Z"] == pytest.approx(0.001)


def test_constant_channel_gets_one_and_warning():
    frame = np.zeros((4, 4, 2), dtype=np.float32)
    frame[..., 0] = 12.5
    result = stats.compute_norms([frame], ["R", "G"])
    assert result.norms == {"R": 1.0, "G": 1.0}
    assert len(result.warnings) == 2
    assert "constant channel R" in result.warnings[0]


def test_subsampled_accumulator_matches_direct_on_small_frames():
    rng = np.random.default_rng(0)
    frames = [rng.normal(0, 20, size=(8, 8, 2)).astype(np.float32) for _ in range(3)]
    direct = stats.compute_norms(frames, ["R", "G"])
    acc = stats.NormAccumulator(["R", "G"], max_samples=10000)
    for frame in frames:
        acc.add_frame(frame)
    sampled = acc.result()
    assert sampled.norms == direct.norms


def test_apply_and_undo_norm_per_channel():
    arr = np.ones((2, 2, 3), dtype=np.float32)
    norms = {"R": 0.5, "G": 1.0, "B": 0.25}
    scaled = stats.apply_norm(arr, ["R", "G", "B"], norms)
    assert scaled[0, 0].tolist() == [0.5, 1.0, 0.25]
    restored = stats.undo_norm(scaled, ["R", "G", "B"], norms)
    assert np.allclose(restored, arr)


def test_missing_norm_for_channel_defaults_to_one():
    arr = np.ones((2, 2, 2), dtype=np.float32)
    scaled = stats.apply_norm(arr, ["R", "G"], {"R": 0.5})
    assert scaled[0, 0].tolist() == [0.5, 1.0]


def test_nice_round_rejects_non_positive_and_non_finite():
    assert stats.nice_round(0.0) == 1.0
    assert stats.nice_round(-2.0) == 1.0
    assert stats.nice_round(float("nan")) == 1.0
    assert stats.nice_round(float("inf")) == 1.0


def test_accumulator_rejects_mismatched_frame_and_handles_empty_slices():
    accumulator = stats.NormAccumulator(["R", "G"])
    with pytest.raises(ValueError, match="does not match channels 2"):
        accumulator.add_frame(np.zeros((4, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match channels 2"):
        accumulator.add_frame(np.zeros((4, 4), dtype=np.float32))
    empty = stats.NormAccumulator(["R"])
    empty.add_frame(np.zeros((0, 4, 1), dtype=np.float32))
    result = empty.result()
    assert result.norms == {"R": 1.0}
    assert result.percentiles == {"R": 0.0}
    assert result.ranges == {"R": (0.0, 0.0)}
    assert result.warnings == ["constant channel R: norm 1"]


def test_result_caps_samples_to_max_samples():
    frame = np.random.default_rng(1).normal(0, 50, size=(100, 100, 1)).astype(np.float32)
    result = stats.compute_norms([frame], ["R"], max_samples=50)
    assert result.percentiles["R"] > 0
    assert result.norms["R"] > 0
