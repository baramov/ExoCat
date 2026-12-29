"""Unit tests for EXR/PNG error handling at the OpenImageIO boundary."""

import numpy as np
import pytest

from exocat.data import exr
from exocat.errors import DataError

pytestmark = pytest.mark.unit


class FakeSpec:
    def __init__(self, width=4, height=4, channels=("R",), formats=("float",)):
        self.width = width
        self.height = height
        self.x = 0
        self.y = 0
        self.channelnames = channels
        self.nchannels = len(channels)
        self._formats = formats

    def channelformat(self, index):
        return self._formats[index]


class FakeHandle:
    def __init__(self, format_name="openexr", spec=None, pixels=None, read_error=None):
        self._format_name = format_name
        self._spec = spec or FakeSpec()
        self._pixels = pixels
        self._read_error = read_error
        self.closed = False

    def format_name(self):
        return self._format_name

    def spec(self):
        return self._spec

    def read_image(self, *_args):
        if isinstance(self._read_error, Exception):
            raise self._read_error
        if self._read_error is not None:
            self.geterror = lambda: self._read_error
        return self._pixels

    def geterror(self):
        return self._read_error or "decode failed"

    def close(self):
        self.closed = True


def test_open_input_raises_when_oiio_cannot_open(tmp_path, monkeypatch):
    monkeypatch.setattr(exr.oiio.ImageInput, "open", lambda path: None)
    monkeypatch.setattr(exr.oiio, "geterror", lambda: "no such file")
    with pytest.raises(DataError, match="no such file"):
        exr._open_input(tmp_path / "bad.exr")


def test_read_info_rejects_non_exr_invalid_specs_and_bad_formats(monkeypatch):
    cases = [
        (FakeHandle(format_name="png"), "not an EXR file"),
        (FakeHandle(spec=FakeSpec(width=0)), "invalid dimensions"),
        (
            FakeHandle(spec=FakeSpec(channels=("R", "G"), formats=("half", "float"))),
            "mixed channel formats",
        ),
        (FakeHandle(spec=FakeSpec(channels=("R",), formats=("uint8",))), "unsupported pixel type"),
    ]
    for handle, message in cases:
        monkeypatch.setattr(exr, "_open_input", lambda path, h=handle: h)
        with pytest.raises(DataError, match=message):
            exr.read_info(__import__("pathlib").Path("bad_in_1001.exr"))
        assert handle.closed


def test_read_frame_handles_non_exr_none_and_2d_pixels(monkeypatch):
    path = __import__("pathlib").Path("frame_in_1001.exr")
    bad = FakeHandle(format_name="png")
    monkeypatch.setattr(exr, "_open_input", lambda p: bad)
    with pytest.raises(DataError, match="not an EXR file"):
        exr.read_frame(path)
    assert bad.closed

    none_pixels = FakeHandle(pixels=None, read_error="decode failed")
    monkeypatch.setattr(exr, "_open_input", lambda p: none_pixels)
    with pytest.raises(DataError, match="decode failed"):
        exr.read_frame(path)
    assert none_pixels.closed

    graded = FakeHandle(
        spec=FakeSpec(channels=("Y",), formats=("half",)),
        pixels=np.arange(12, dtype=np.float32).reshape(3, 4),
    )
    monkeypatch.setattr(exr, "_open_input", lambda p: graded)
    frame = exr.read_frame(path)
    assert frame.shape == (3, 4, 1)
    assert graded.closed


class FakeImageBuf:
    def __init__(self, *, has_error=False, error="", spec=None, pixels=None):
        self.has_error = has_error
        self._error = error
        self._spec = spec or FakeSpec(
            width=10, height=10, channels=("R", "G"), formats=("float", "float")
        )
        self._pixels = pixels

    def geterror(self):
        return self._error

    def spec(self):
        return self._spec

    def get_pixels(self, *_args):
        return self._pixels


def test_read_crop_validates_arguments_and_buffer_errors(tmp_path, monkeypatch):
    path = tmp_path / "frame_in_1001.exr"
    for args in [(-1, 0, 2, 2), (0, -1, 2, 2), (0, 0, 0, 2), (0, 0, 2, 0)]:
        with pytest.raises(DataError, match="invalid crop"):
            exr.read_crop(path, *args)
    monkeypatch.setattr(
        exr.oiio, "ImageBuf", lambda name: FakeImageBuf(has_error=True, error="broken")
    )
    with pytest.raises(DataError, match="broken"):
        exr.read_crop(path, 0, 0, 2, 2)
    monkeypatch.setattr(
        exr.oiio,
        "ImageBuf",
        lambda name: FakeImageBuf(pixels=None, error="pixels failed"),
    )
    with pytest.raises(DataError, match="pixels failed"):
        exr.read_crop(path, 0, 0, 2, 2)
    monkeypatch.setattr(
        exr.oiio,
        "ImageBuf",
        lambda name: FakeImageBuf(pixels=np.zeros((3, 2, 2), dtype=np.float32)),
    )
    with pytest.raises(DataError, match="unexpected crop shape"):
        exr.read_crop(path, 0, 0, 2, 2)


def test_write_exr_rejects_invalid_dtype_and_handles_writer_errors(tmp_path, monkeypatch):
    path = tmp_path / "out.exr"
    with pytest.raises(DataError, match="unsupported EXR dtype"):
        exr.write_exr(path, np.zeros((2, 2, 1), np.float32), ["R"], dtype="uint8")
    with pytest.raises(DataError, match="HxWxC"):
        exr.write_exr(path, np.zeros((2, 2), np.float32), ["R"])

    monkeypatch.setattr(exr.oiio.ImageOutput, "create", lambda target: None)
    with pytest.raises(DataError, match="cannot create EXR writer"):
        exr.write_exr(path, np.zeros((2, 2, 1), np.float32), ["R"])
    assert not path.exists()

    class FakeOut:
        def __init__(self, open_ok=True, write_ok=True):
            self.open_ok = open_ok
            self.write_ok = write_ok
            self.closed = False

        def open(self, *_args):
            return self.open_ok

        def geterror(self):
            return "writer error"

        def write_image(self, _array):
            return self.write_ok

        def close(self):
            self.closed = True

    for out, message in [
        (FakeOut(open_ok=False), "cannot open EXR"),
        (FakeOut(write_ok=False), "cannot write EXR"),
    ]:
        monkeypatch.setattr(exr.oiio.ImageOutput, "create", lambda target, o=out: o)
        with pytest.raises(DataError, match=message):
            exr.write_exr(path, np.zeros((2, 2, 1), np.float32), ["R"])
        assert out.closed
        assert not path.exists()


def test_write_png_rejects_bad_shape_and_reports_writer_errors(tmp_path, monkeypatch):
    path = tmp_path / "out.png"
    with pytest.raises(DataError, match="HxWx3"):
        exr.write_png(path, np.zeros((2, 2), np.uint8))
    with pytest.raises(DataError, match="HxWx3"):
        exr.write_png(path, np.zeros((2, 2, 4), np.uint8))
    monkeypatch.setattr(exr.oiio.ImageOutput, "create", lambda target: None)
    with pytest.raises(DataError, match="cannot create PNG writer"):
        exr.write_png(path, np.zeros((2, 2, 3), np.uint8))

    class FakeOut:
        closed = False

        def open(self, *_args):
            return False

        def geterror(self):
            return "png open failed"

        def write_image(self, _array):
            return True

        def close(self):
            self.closed = True

    out = FakeOut()
    monkeypatch.setattr(exr.oiio.ImageOutput, "create", lambda target: out)
    with pytest.raises(DataError, match="png open failed"):
        exr.write_png(path, np.zeros((2, 2, 3), np.uint8))
    assert out.closed
    assert not path.exists()
