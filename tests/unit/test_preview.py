import numpy as np
import OpenImageIO as oiio
import pytest
import torch

from exocat.config import Settings
from exocat.data import exr
from exocat.data.dataset import CropLoader, DatasetScan
from exocat.models.wrapper import ModelSpec
from exocat.training import preview

pytestmark = pytest.mark.pipeline


def test_fixed_view_transform_monotonic_and_uint8_range():
    rgb = np.zeros((6, 2, 3), dtype=np.float32)
    rgb[:, 0, 0] = np.linspace(-1.0, 10.0, 6)
    rgb[:, 1, 1] = 0.18
    rgb[:, 1, 2] = 4.0
    out = preview.apply_fixed_view_transform(rgb)
    assert out.dtype == np.uint8
    assert out.shape == (6, 2, 3)
    assert out[0, 0, 0] == 0
    assert out[-1, 0, 0] == 255
    assert out[0, 1, 2] == 255
    assert out[3, 1, 1] > 100


def test_channels_to_rgb_maps_rgb_and_falls_back_to_first_channels():
    pixels = np.zeros((2, 2, 4), dtype=np.float32)
    pixels[..., 0] = 1.0
    pixels[..., 1] = 2.0
    pixels[..., 2] = 3.0
    pixels[..., 3] = 4.0
    rgb = preview.channels_to_rgb(pixels, ["R", "G", "B", "A"])
    assert rgb.shape == (2, 2, 3)
    assert rgb[0, 0].tolist() == [1.0, 2.0, 3.0]

    reordered = preview.channels_to_rgb(pixels, ["B", "G", "R", "A"])
    assert reordered[0, 0].tolist() == [3.0, 2.0, 1.0]

    depth_only = pixels[..., :1]
    gray = preview.channels_to_rgb(depth_only, ["depth.Z"])
    assert gray.shape == (2, 2, 3)
    assert np.allclose(gray, 1.0)


def test_detect_view_transform_prefers_ocio_when_available():
    vt = preview.detect_view_transform()
    if oiio.supportsOpenColorIO:
        assert vt.kind == "ocio"
        assert "ocio" in vt.label
    else:
        assert vt.kind == "symlog_srgb"
    rgb = np.full((4, 4, 3), 0.18, dtype=np.float32)
    out = vt.apply_rgb(rgb)
    assert out.shape == (4, 4, 3)
    assert out.dtype == np.uint8
    assert out.max() > 0


def test_symlog_view_transform_is_used_when_requested():
    vt = preview.ViewTransform(kind="symlog_srgb")
    rgb = np.full((4, 4, 3), 0.18, dtype=np.float32)
    assert np.array_equal(vt.apply_rgb(rgb), preview.apply_fixed_view_transform(rgb))
    assert vt.label == "symlog_srgb"


def test_compose_panels_shape_and_divider():
    a = np.full((4, 5, 3), 10, dtype=np.uint8)
    b = np.full((4, 3, 3), 200, dtype=np.uint8)
    composed = preview.compose_panels([a, b], divider_width=2, divider_color=(58, 58, 58))
    assert composed.shape == (4, 5 + 2 + 3, 3)
    assert composed[0, 5].tolist() == [58, 58, 58]
    assert composed[0, 7].tolist() == [200, 200, 200]


def write_dataset(tmp_path, with_test=True):
    root = tmp_path / "_work" / "shot"
    root.mkdir(parents=True)
    for i in range(2):
        inp = np.zeros((16, 16, 3), dtype=np.float32)
        inp[..., 0] = 0.2 + i
        inp[..., 1] = 0.4 + i
        inp[..., 2] = 0.6 + i
        gt = inp * 2.0
        exr.write_exr(root / f"shot_in_{1001 + i}.exr", inp, ["R", "G", "B"], dtype="float")
        exr.write_exr(root / f"shot_gt_{1001 + i}.exr", gt, ["R", "G", "B"], dtype="float")
    if with_test:
        test = np.full((16, 16, 3), 0.3, dtype=np.float32)
        exr.write_exr(root / "shot_test_1050.exr", test, ["R", "G", "B"], dtype="float")
    return root


def zero_identity_model():
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=3,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[1.0, 1.0, 1.0],
        residual=True,
        residual_map=[0, 1, 2],
    )
    model = spec.build().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    return model


def test_generate_contact_sheet_and_test_previews(tmp_path):
    root = write_dataset(tmp_path)
    scan = DatasetScan.scan("shot", root, settings=Settings(crop_size=8))
    loader = CropLoader(scan)
    model = zero_identity_model()
    output = root / "output"
    vt = preview.detect_view_transform()
    sheet = preview.generate_contact_sheet(
        dataset=scan,
        loader=loader,
        model=model,
        epoch=10,
        output_dir=output,
        suffix="20261226_183520",
        view=vt,
        device=torch.device("cpu"),
        rows=2,
    )
    assert sheet.exists()
    assert sheet.relative_to(output).as_posix() == "contact_sheets_20261226_183520/epoch_00010.png"
    inp = oiio.ImageInput.open(str(sheet))
    assert inp is not None
    info = inp.read_image(oiio.UINT8)
    inp.close()
    assert info.shape[2] == 3
    assert info.shape[0] >= 16
    assert info.shape[1] == 8 * 3 + 2 * 2

    previews = preview.generate_test_previews(
        dataset=scan,
        loader=loader,
        model=model,
        output_dir=output,
        suffix="20261226_183520",
        view=vt,
        device=torch.device("cpu"),
    )
    assert len(previews) == 1
    png_path, exr_path = previews[0]
    assert png_path.name == "shot_test_1050.png"
    assert exr_path.name == "shot_test_1050.exr"
    assert png_path.exists() and exr_path.exists()
    assert png_path.parent.name == "previews_20261226_183520"
    png_in = oiio.ImageInput.open(str(png_path))
    png = png_in.read_image(oiio.UINT8)
    png_in.close()
    assert png.shape == (16, 16 * 2 + 2, 3)
    out_info = exr.read_info(exr_path)
    assert out_info.channels == ["R", "G", "B"]
    read = exr.read_frame(exr_path)
    expected = loader.load_test_frame(scan.test_files[0])
    assert np.allclose(read, expected, atol=1e-6)


def test_no_test_frames_returns_no_previews(tmp_path):
    root = write_dataset(tmp_path, with_test=False)
    scan = DatasetScan.scan("shot", root, settings=Settings(crop_size=8))
    loader = CropLoader(scan)
    model = zero_identity_model()
    result = preview.generate_test_previews(
        dataset=scan,
        loader=loader,
        model=model,
        output_dir=root / "output",
        suffix="s1",
        view=preview.ViewTransform(kind="symlog_srgb"),
        device=torch.device("cpu"),
    )
    assert result == []


def test_detect_view_transform_falls_back_without_ocio(monkeypatch):
    monkeypatch.setattr(oiio, "supportsOpenColorIO", False)
    vt = preview.detect_view_transform()
    assert vt.kind == "symlog_srgb"


def test_detect_view_transform_handles_config_enumeration_branches(monkeypatch):
    monkeypatch.setattr(preview.os, "environ", {"OCIO": "ocio://default"})
    monkeypatch.setattr(oiio, "supportsOpenColorIO", True)
    calls = []

    class Config:
        def getDisplayNames(self):
            return ["sRGB", "Other"]

        def getViewNames(self, display):
            return ["ACES 1.0 SDR-video", "ACES 1.0 HDR-video"]

    def make_config(name):
        calls.append(name)
        return Config()

    monkeypatch.setattr(oiio, "ColorConfig", make_config)
    vt = preview.detect_view_transform()
    assert calls == ["ocio://default"]
    assert vt.kind == "ocio"
    assert vt.label == "ocio:sRGB:ACES 1.0 SDR-video"


def test_detect_view_transform_handles_empty_configs_and_fallbacks(monkeypatch):
    monkeypatch.setattr(preview.os, "environ", {"OCIO": "ocio://default"})
    monkeypatch.setattr(oiio, "supportsOpenColorIO", True)

    class EmptyConfig:
        def getDisplayNames(self):
            return []

        def getViewNames(self, display):
            return []

    monkeypatch.setattr(oiio, "ColorConfig", lambda name: EmptyConfig())
    assert preview.detect_view_transform().kind == "symlog_srgb"

    class NoViewsConfig:
        def getDisplayNames(self):
            return ["sRGB"]

        def getViewNames(self, display):
            return []

    monkeypatch.setattr(oiio, "ColorConfig", lambda name: NoViewsConfig())
    assert preview.detect_view_transform().kind == "symlog_srgb"

    class GenericViewConfig:
        def getDisplayNames(self):
            return ["sRGB"]

        def getViewNames(self, display):
            return ["View"]

    monkeypatch.setattr(oiio, "ColorConfig", lambda name: GenericViewConfig())
    vt = preview.detect_view_transform()
    assert vt.kind == "ocio"
    assert vt.view == "View"

    class ViewerConfig:
        def getDisplayNames(self):
            return ["sRGB"]

        def getViewNames(self, display):
            return ["ACES HDR only"]

    monkeypatch.setattr(oiio, "ColorConfig", lambda name: ViewerConfig())
    vt = preview.detect_view_transform()
    assert vt.kind == "ocio"
    assert vt.view == "ACES HDR only"

    def broken_config(name):
        raise RuntimeError("broken config")

    monkeypatch.setattr(oiio, "ColorConfig", broken_config)
    assert preview.detect_view_transform().kind == "symlog_srgb"


def test_channels_to_rgb_handles_zero_and_two_channels():
    empty = np.zeros((2, 2, 0), dtype=np.float32)
    assert np.allclose(preview.channels_to_rgb(empty, []), 0.0)
    two = np.stack([np.full((2, 2), 0.5, np.float32), np.full((2, 2), 0.75, np.float32)], axis=-1)
    rgb = preview.channels_to_rgb(two, ["Y", "depth"])
    assert np.allclose(rgb[..., 0], 0.5)
    assert np.allclose(rgb[..., 1], 0.75)
    assert np.allclose(rgb[..., 2], 0.0)


def test_apply_ocio_reports_buffer_and_display_errors(monkeypatch):
    class FakeSpec:
        def __init__(self, *args, **kwargs):
            self.channelnames = None

    class FakeBuf:
        mode = "ok"

        def __init__(self, spec=None):
            self._pixels = np.zeros((2, 2, 3), dtype=np.uint8)

        def set_pixels(self, roi, array):
            return FakeBuf.mode != "set"

        def geterror(self):
            return f"error-{FakeBuf.mode}"

        def get_pixels(self, fmt):
            if FakeBuf.mode == "get":
                return None
            return self._pixels

    class Algo:
        @staticmethod
        def ociodisplay(dst, src, **kwargs):
            return FakeBuf.mode != "display"

    monkeypatch.setattr(oiio, "ImageSpec", FakeSpec)
    monkeypatch.setattr(oiio, "ImageBuf", FakeBuf)
    monkeypatch.setattr(oiio, "ROI", lambda *args: args)
    monkeypatch.setattr(oiio, "ImageBufAlgo", Algo)
    vt = preview.ViewTransform(
        kind="ocio", label="x", colorconfig="cfg", display="sRGB", view="View"
    )
    rgb = np.zeros((2, 2, 3), dtype=np.float32)
    for mode, message in [
        ("set", "error-set"),
        ("display", "error-display"),
        ("get", "error-get"),
    ]:
        FakeBuf.mode = mode
        with pytest.raises(RuntimeError, match=message):
            preview._apply_ocio(rgb, vt)
    FakeBuf.mode = "ok"
    out = preview._apply_ocio(rgb, vt)
    assert out.shape == (2, 2, 3)
    assert out.dtype == np.uint8


def test_generate_contact_sheet_handles_empty_crops(tmp_path):
    out = tmp_path / "out"
    model = torch.nn.Linear(1, 1)

    path = preview.generate_contact_sheet(
        dataset=None,
        loader=None,
        model=model,
        epoch=3,
        output_dir=out,
        suffix="run",
        view=preview.ViewTransform(kind="symlog_srgb"),
        device=torch.device("cpu"),
        crops=[],
    )
    assert path.is_file()
    assert path.parent.name == "contact_sheets_run"
    assert path.name == "epoch_00003.png"
    assert model.training is True
