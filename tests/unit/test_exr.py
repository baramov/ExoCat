import numpy as np
import OpenImageIO as oiio
import pytest

from exocat.data import exr
from exocat.errors import DataError

pytestmark = pytest.mark.pipeline


def make_pixels(h=8, w=10, c=3):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = y[..., None] * 10 + x[..., None] + np.arange(c, dtype=np.float32) * 0.25
    return base.astype(np.float32)


def test_write_and_read_info_float_exr(tmp_path):
    path = tmp_path / "plate_in_1001.exr"
    pixels = make_pixels()
    exr.write_exr(path, pixels, ["R", "G", "B"], dtype="float")
    info = exr.read_info(path)
    assert info.width == 10
    assert info.height == 8
    assert info.channels == ["R", "G", "B"]
    assert info.dtype == "float"


def test_write_and_read_half_exr_preserves_order_and_unclamped_values(tmp_path):
    path = tmp_path / "plate_gt_1001.exr"
    pixels = np.zeros((6, 5, 4), dtype=np.float32)
    pixels[..., 0] = -5.5
    pixels[..., 1] = 100.25
    pixels[..., 2] = 0.1234
    pixels[..., 3] = 2.0
    exr.write_exr(path, pixels, ["R", "G", "B", "A"], dtype="half")
    info = exr.read_info(path)
    assert info.channels == ["R", "G", "B", "A"]
    assert info.dtype == "half"
    read = exr.read_frame(path)
    assert read.dtype == np.float32
    assert read.shape == (6, 5, 4)
    assert np.allclose(read[..., 0], -5.5, atol=1e-3)
    assert np.allclose(read[..., 1], 100.25, atol=0.1)
    assert read[0, 0, 2] == pytest.approx(0.1234, abs=1e-3)


def test_arbitrary_channel_names_are_preserved(tmp_path):
    path = tmp_path / "a_in_1001.exr"
    pixels = make_pixels(c=5)
    names = ["R", "G", "B", "depth.Z", "mask.a"]
    exr.write_exr(path, pixels, names, dtype="float")
    info = exr.read_info(path)
    assert info.channels == names
    read = exr.read_frame(path)
    assert np.allclose(read, pixels)


def test_read_crop_returns_subregion_of_frame(tmp_path):
    path = tmp_path / "a_in_1001.exr"
    pixels = make_pixels(h=12, w=14, c=3)
    exr.write_exr(path, pixels, ["R", "G", "B"], dtype="float")
    crop = exr.read_crop(path, x=3, y=2, width=5, height=4)
    assert crop.shape == (4, 5, 3)
    assert np.array_equal(crop, pixels[2:6, 3:8, :])


def test_read_crop_with_channel_subset_and_order(tmp_path):
    path = tmp_path / "a_in_1001.exr"
    pixels = make_pixels(h=6, w=6, c=4)
    exr.write_exr(path, pixels, ["R", "G", "B", "A"], dtype="float")
    crop = exr.read_crop(path, x=1, y=1, width=2, height=2, channels=["A", "R"])
    assert np.array_equal(crop, pixels[1:3, 1:3, [3, 0]])


def test_read_crop_out_of_bounds_raises(tmp_path):
    path = tmp_path / "a_in_1001.exr"
    exr.write_exr(path, make_pixels(h=4, w=4), ["R", "G", "B"], dtype="float")
    with pytest.raises(DataError):
        exr.read_crop(path, x=2, y=0, width=4, height=2)
    with pytest.raises(DataError):
        exr.read_crop(path, x=-1, y=0, width=2, height=2)


def test_missing_channel_raises_with_file_name(tmp_path):
    path = tmp_path / "a_in_1001.exr"
    exr.write_exr(path, make_pixels(), ["R", "G", "B"], dtype="float")
    with pytest.raises(DataError) as info:
        exr.read_frame(path, channels=["R", "depth.Z"])
    assert "a_in_1001.exr" in info.value.message
    assert "depth.Z" in info.value.message


def test_unreadable_or_non_exr_file_raises(tmp_path):
    corrupt = tmp_path / "bad_in_1001.exr"
    corrupt.write_bytes(b"not an exr")
    with pytest.raises(DataError) as info:
        exr.read_info(corrupt)
    assert "bad_in_1001.exr" in info.value.message
    png = tmp_path / "image.png"
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    exr.write_png(png, arr)
    with pytest.raises(DataError):
        exr.read_info(png)


def test_write_png_roundtrip(tmp_path):
    path = tmp_path / "preview.png"
    arr = np.zeros((5, 6, 3), dtype=np.uint8)
    arr[..., 0] = 255
    arr[1, 2] = [10, 20, 30]
    exr.write_png(path, arr)
    inp = oiio.ImageInput.open(str(path))
    assert inp is not None
    read = inp.read_image(oiio.UINT8)
    inp.close()
    assert read.shape == (5, 6, 3)
    assert read[1, 2].tolist() == [10, 20, 30]
    assert read[0, 0].tolist() == [255, 0, 0]


def test_write_exr_rejects_wrong_shape_or_names(tmp_path):
    path = tmp_path / "a_in_1001.exr"
    with pytest.raises(DataError):
        exr.write_exr(path, np.zeros((4, 4, 3), dtype=np.float32), ["R", "G"], dtype="float")
    with pytest.raises(DataError):
        exr.write_exr(path, np.zeros((4, 4, 2), dtype=np.float32), ["R", "G"], dtype="int8")
