import numpy as np
import pytest

from exocat.contract import (
    DEFAULT_CHANNEL_CLASSES,
    classify_channel,
    parse_shot_filename,
    symlog,
    symlog_inverse,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("plate_in_1001.exr", ("plate", "in", 1001, "1001")),
        ("my_shot_v2_gt_0010.exr", ("my_shot_v2", "gt", 10, "0010")),
        ("test_test_42.EXR", ("test", "test", 42, "42")),
        ("a_b_in_007_in_7.exr", ("a_b_in_007", "in", 7, "7")),
    ],
)
def test_parse_shot_filename_recognises_markers(name, expected):
    parsed = parse_shot_filename(name)
    assert parsed is not None
    assert (parsed.prefix, parsed.kind, parsed.frame, parsed.frame_text) == expected


@pytest.mark.parametrize(
    "name",
    [
        "plate_in_1001.tif",
        "plate_in_1001.exr.bak",
        "_in_1001.exr",
        "plate_exr_1001.exr",
        "plate_in_abc.exr",
        "plate_in_-5.exr",
        "plate_in_.exr",
    ],
)
def test_parse_shot_filename_rejects_non_matching_names(name):
    assert parse_shot_filename(name) is None


def test_classify_channel_defaults():
    assert classify_channel("R") == "colour"
    assert classify_channel("G") == "colour"
    assert classify_channel("B") == "colour"
    assert classify_channel("A") == "matte"
    assert classify_channel("depth.Z") == "data"
    assert classify_channel("mask.a") == "data"
    assert classify_channel("custom") == "data"


def test_classify_channel_overrides():
    assert classify_channel("A", {"A": "data"}) == "data"
    assert classify_channel("depth.Z", {"depth.Z": "matte"}) == "matte"
    assert classify_channel("R", {"R": "colour"}) == "colour"


def test_default_channel_classes_are_complete_for_rgba():
    assert DEFAULT_CHANNEL_CLASSES == {"R": "colour", "G": "colour", "B": "colour", "A": "matte"}


def test_symlog_roundtrip_and_formula():
    x = np.array([-4.0, -0.18, 0.0, 0.18, 2.0, 10.0], dtype=np.float64)
    y = symlog(x, 0.18)
    assert np.allclose(y, np.sign(x) * np.log1p(np.abs(x) / 0.18))
    assert np.allclose(symlog_inverse(y, 0.18), x)
    assert np.allclose(symlog(np.array([-1.0, 1.0]), 1.0), [-np.log1p(1.0), np.log1p(1.0)])
