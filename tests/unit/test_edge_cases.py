"""Additional unit tests for small edge branches across modules."""

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exocat import contract, events
from exocat.config import Settings
from exocat.data import cache, dataset, exr, shots
from exocat.errors import ConfigError, DataError
from exocat.export import torchscript, verify
from exocat.models.wrapper import ModelSpec
from exocat.ui import logo, plain, theme

pytestmark = pytest.mark.unit


def test_event_messages_and_formatting_edges():
    base = events.Event()
    assert base.message == ""
    channels = events.ChannelsReported(
        dataset="shot",
        channels_in=["R", "G"],
        channels_out=["Z", "A"],
        norm_in={"R": 2.0},
        norm_out={"Z": 0.5},
    )
    assert "in R G" in channels.message
    assert "norm in R 2" in channels.message
    assert events._fmt_norm(2.0) == "2"
    assert events._fmt_norm(0.25) == "0.25"
    assert events._wrap_tokens([], None) == [""]
    assert events._wrap_tokens(["a", "b"], None) == ["a b"]
    started_l2 = events.TrainingConfig(
        dataset="shot", loss_domain="linear", l1=0.0, l2=1.0, lr=1e-3, amp="fp32"
    )
    assert "linear L2" in started_l2.message
    started_l1l2 = events.TrainingConfig(
        dataset="shot", loss_domain="symlog", l1=1.0, l2=1.0, lr=1e-3, amp="fp32"
    )
    assert "symlog L1+L2" in started_l1l2.message
    run = events.RunStarted(dataset="shot", suffix="s1", resumed=True)
    assert run.message == "shot s1 continued"
    unfinished = events.RunFinished(dataset="shot", status="cancelled")
    assert unfinished.message == "shot: cancelled"


def test_contract_pair_key_and_shots_edge_cases(tmp_path):
    parsed = contract.parse_shot_filename("shot_in_1001.exr")
    assert parsed is not None
    assert parsed.pair_key == parsed.frame
    assert shots.list_exr_files(tmp_path / "missing") == []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert shots.list_exr_files(empty) == []
    warnings = []
    result = shots._dedupe_side(
        "shot",
        "in",
        [Path("ignored.exr"), Path("shot_in_1001.exr")],
        warnings,
    )
    assert set(result) == {1001}
    assert warnings == []


def test_logo_empty_menu_and_plain_short_line_and_write_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(logo, "START_MENU_ITEMS", [])
    lines = logo.render_start_lines(
        version="v1.0.0", mode="idle", device="cpu", torch_version="2.16", dataset_count=0
    )
    assert lines
    assert logo._render_menu(0, False) == []

    output = io.StringIO()
    reporter = plain.PlainReporter(json_mode=False, no_color=True, color=True)
    reporter._write = lambda text: output.write(text)
    assert reporter._colorize("short", events.LogEvent(message="short")) == "short"
    reporter.write_raw("hello")
    assert "hello" in output.getvalue()
    json_reporter = plain.PlainReporter(json_mode=True, no_color=True, color=True)
    json_reporter._write = lambda text: output.write(text)
    json_reporter.write_raw("hidden")
    assert "hidden" not in output.getvalue()


def test_theme_fit_middle_short_width_ellipsis_clipping():
    assert theme.fit_middle("abcdef", 1, ellipsis="…") == "…"
    assert theme.fit_middle("abcdef", 0) == ""


def test_wrapper_l_residual_branch_covers_residual_map_cast(monkeypatch):
    from exocat.models import wrapper

    class Stub(torch.nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.cout = cout

        def forward(self, x):
            return torch.zeros(x.shape[0], self.cout, x.shape[2], x.shape[3], dtype=x.dtype)

    monkeypatch.setattr(wrapper, "UNetL", Stub)
    spec = ModelSpec("L", 3, 3, [1.0] * 3, [2.0] * 3, True, [2, 0, 1])
    model = spec.build().eval()
    x = torch.ones(1, 3, 5, 7)
    with torch.no_grad():
        y = model(x)
    expected = x[:, [2, 0, 1]] / 2.0
    assert torch.allclose(y, expected)


def test_exr_two_dimensional_crop_and_write_failure_cleanup(tmp_path, monkeypatch):
    class Spec:
        x = 0
        y = 0
        width = 4
        height = 4
        channelnames = ("Y",)
        nchannels = 1

    class Buf:
        has_error = False

        def spec(self):
            return Spec()

        def get_pixels(self, *_args):
            return np.zeros((4, 4), dtype=np.float32)

        def geterror(self):
            return ""

    monkeypatch.setattr(exr.oiio, "ImageBuf", lambda name: Buf())
    crop = exr.read_crop(tmp_path / "a.exr", 0, 0, 4, 4)
    assert crop.shape == (4, 4, 1)

    def failing_writer(target):
        target.write_bytes(b"partial")
        raise DataError("writer failed")

    with pytest.raises(DataError, match="writer failed"):
        exr._write_with_temp(tmp_path / "out.bin", failing_writer)
    assert [p for p in tmp_path.iterdir() if "tmp" in p.name] == []

    class FakeOut:
        def open(self, *_args):
            return True

        def geterror(self):
            return "write error"

        def write_image(self, _array):
            return False

        def close(self):
            pass

    monkeypatch.setattr(exr.oiio.ImageOutput, "create", lambda target: FakeOut())
    with pytest.raises(DataError, match="cannot write PNG"):
        exr.write_png(tmp_path / "out.png", np.zeros((2, 2, 3), np.uint8))


def test_verify_torchscript_loader_fallback_and_resource_and_device_errors(tmp_path, monkeypatch):
    fake_payload = torch.nn.Identity()
    fake_serialization = SimpleNamespace(load=lambda path, map_location: fake_payload)
    monkeypatch.setitem(sys.modules, "torch.jit._serialization", fake_serialization)
    monkeypatch.setattr(torch.jit, "load", None, raising=False)
    assert verify._torchscript_load(tmp_path / "m.pt", "cpu") is fake_payload
    monkeypatch.setattr(verify.sys, "platform", "linux")
    assert verify._resource_peak_mb() > 0

    spec = ModelSpec("S", 3, 3, [1.0] * 3, [1.0] * 3, False, [])
    x_cpu = torch.zeros(1, 3, 4, 4)

    def broken(path, device):
        raise RuntimeError("cannot load")

    monkeypatch.setattr(verify, "_torchscript_load", broken)
    failure = verify._device_case(tmp_path / "m.pt", spec, "cpu", "fp32", x_cpu, None)
    assert failure["ok"] is False
    assert "cannot load" in failure["error"]


def test_verify_size_gate_cuda_branch(monkeypatch):
    spec = ModelSpec("S", 3, 3, [1.0] * 3, [1.0] * 3, False, [])
    monkeypatch.setattr(verify, "_accelerator", lambda: "cuda")
    monkeypatch.setattr(verify, "_size_shapes", lambda spec: [(4, 5)])
    monkeypatch.setattr(
        verify,
        "_torchscript_load",
        lambda path, device: SimpleNamespace(eval=lambda: None, __call__=lambda x: x),
    )

    # SimpleNamespace is not callable; use a tiny callable.
    class Module:
        def eval(self):
            return self

        def __call__(self, x):
            return x

    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: Module())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024 * 1024)
    original_zeros = torch.zeros

    def cpu_zeros(*args, device=None, **kwargs):
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(verify.torch, "zeros", cpu_zeros)
    result = verify._size_gate(Path("m.pt"), spec)
    assert result["ok"] is True
    assert result["sizes"][0]["peak_memory_mb"] == pytest.approx(1.0)


def test_torchscript_find_tool_root_fallback_and_cache_corrupt_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(torchscript, "EXPORT_PROJECT_DIR", Path("does-not-exist"))
    monkeypatch.chdir(tmp_path)
    assert torchscript.find_tool_root() == tmp_path.resolve()

    cache_obj = cache.FrameCache(tmp_path)
    cache_obj.cache_dir.mkdir(parents=True)
    cache_obj.manifest_path.write_text("{not json")
    assert cache_obj.load_manifest() is None


def test_dataset_cached_input_and_shots_edges(tmp_path):
    work = tmp_path / "_work"
    dataset_dir = work / "shot01"
    dataset_dir.mkdir(parents=True)
    inp = np.ones((4, 4, 3), dtype=np.float32)
    gt = np.ones((4, 4, 4), dtype=np.float32)
    exr.write_exr(dataset_dir / "plate_in_1001.exr", inp, ["R", "G", "B"])
    exr.write_exr(dataset_dir / "plate_gt_1001.exr", gt, ["R", "G", "B", "A"])
    scan = dataset.DatasetScan.scan("shot01", dataset_dir, settings=Settings(crop_size=2))
    cache_obj = cache.FrameCache(dataset_dir)
    files = [scan.pairs[0].input_path, scan.pairs[0].gt_path]
    cache_obj.prepare(files)
    loader = dataset.CropLoader(scan, cache_obj)
    loaded = loader.load_input_frame(scan.pairs[0].input_path)
    assert loaded.shape == (4, 4, 3)


def test_scheduler_has_active_and_dist_empty_epoch():
    from exocat.training import dist
    from exocat.training.scheduler import ScheduledJob, Scheduler

    sched = Scheduler([ScheduledJob("a", "auto")], [0])
    events_out = sched.schedule()
    assert events_out
    assert sched.has_active is True
    assert dist.epoch_batch_indices(0, 2, 1, seed=1, epoch=0) == []


def test_config_parser_direct_edges():
    from exocat import config

    assert config._parse_bool("off", "ema") is False
    with pytest.raises(ConfigError):
        config._parse_float("none", "x", allow_none=False)
    assert config._parse_float(0.5, "x") == 0.5
    assert config._parse_float(2, "x") == 2.0
    assert config._parse_int(" 3 ", "x") == 3
    with pytest.raises(ConfigError):
        config._parse_int(True, "x")
    assert config._parse_value("batch_size", "AUTO", "auto") == "auto"
