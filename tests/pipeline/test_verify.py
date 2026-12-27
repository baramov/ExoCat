import numpy as np
import pytest

from exocat import cli
from exocat.config import Settings
from exocat.data import exr
from exocat.export.verify import verify_dataset
from exocat.training import loop

pytestmark = pytest.mark.pipeline


def create_dataset(root):
    dataset = root / "_work" / "shot01"
    dataset.mkdir(parents=True)
    x = np.linspace(0.0, 0.5, 16, dtype=np.float32)
    inp = np.empty((16, 16, 3), dtype=np.float32)
    for c in range(3):
        inp[:, :, c] = 0.2 * (1 + x[None, :] * (1 + 0.1 * c))
    gt = np.empty((16, 16, 4), dtype=np.float32)
    for c in range(4):
        gt[:, :, c] = 0.4 * (1 + x[None, :] * (1 + 0.1 * c))
    exr.write_exr(dataset / "shot_in_1001.exr", inp, ["R", "G", "B"], dtype="float")
    exr.write_exr(dataset / "shot_gt_1001.exr", gt, ["R", "G", "B", "A"], dtype="float")
    exr.write_exr(
        dataset / "shot_test_1050.exr",
        np.full((16, 16, 3), 0.3, dtype=np.float32),
        ["R", "G", "B"],
        dtype="float",
    )
    return dataset


def train(tmp_path):
    dataset = create_dataset(tmp_path)
    settings = Settings(
        epochs=1,
        checkpoint_interval=1,
        model_size="S",
        batch_size=1,
        crop_size=8,
        device="cpu",
        augmentations=False,
        resolution_stages=False,
        loss_domain="linear",
    )
    result = loop.train_dataset("shot01", dataset, settings)
    assert result.status == "done", result.message
    return dataset


def test_verify_gates_pass_on_fixture_without_size_matrix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = train(tmp_path)
    result = verify_dataset("shot01", dataset, skip_size_matrix=True)
    assert result["ok"] is True, result
    assert result["torch"].startswith("2.7.1")
    parity = result["parity"]
    assert parity["ok"] is True
    assert parity["crops"] >= 20
    assert parity["max_delta_crops"] <= 1e-4
    assert parity["max_delta_full"] <= 1e-4
    assert parity["full_shape"] == [16, 16]
    devices = result["devices"]
    assert devices["cpu_fp32"]["ok"] is True
    assert devices["cpu_fp32"]["output_dtype"] == "float32"
    for key in ("gpu_fp32", "gpu_fp16"):
        case = devices[key]
        assert case.get("skipped") or case["ok"] is True
    if not devices["gpu_fp16"].get("skipped"):
        assert devices["gpu_fp16"]["output_dtype"] == "float16"
        assert "max_delta_vs_fp32" in devices["gpu_fp16"]
    assert result["contract"]["ok"] is True
    assert result["contract"]["batch"] == 1
    assert result["contract"]["cin"] == 3
    assert result["contract"]["cout"] == 4
    assert result["sizes"]["skipped"] is True
    assert not (tmp_path / "_temporary").exists()


def test_cli_verify_reports_missing_model(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    create_dataset(tmp_path)
    code = cli.main(["verify", "shot01"])
    out = capsys.readouterr().out
    assert code == 1
    assert "no run record" in out


def test_size_shapes_cover_required_cases():
    from exocat.export.verify import _size_shapes
    from exocat.models.wrapper import ModelSpec

    spec = ModelSpec("S", 3, 4, [1.0] * 3, [1.0] * 4, False, [])
    shapes = _size_shapes(spec)
    assert (37, 53) in shapes
    assert (16, 32) in shapes
    assert (1, 1) in shapes
    assert (1080, 2048) in shapes
    assert (2160, 3840) in shapes
