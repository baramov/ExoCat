import numpy as np
import pytest

from exocat import cli
from exocat.config import Settings
from exocat.data import exr
from exocat.predict import predict_dataset
from exocat.training import loop

pytestmark = pytest.mark.pipeline


def create_dataset(root, with_test=True):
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
    if with_test:
        exr.write_exr(
            dataset / "shot_test_1050.exr",
            np.full((16, 16, 3), 0.3, dtype=np.float32),
            ["R", "G", "B"],
            dtype="float",
        )
    return dataset


def settings():
    return Settings(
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


def test_predict_runs_final_model_on_test_frames(tmp_path):
    dataset = create_dataset(tmp_path)
    result = loop.train_dataset("shot01", dataset, settings())
    assert result.status == "done", result.message
    prediction = predict_dataset("shot01", dataset)
    assert len(prediction.files) == 1
    out = prediction.files[0]
    assert out.name == "shot_out_1050.exr"
    assert out.parent.parent == dataset / "output"
    info = exr.read_info(out)
    assert info.channels == ["R", "G", "B", "A"]
    assert info.width == 16 and info.height == 16
    pixels = exr.read_frame(out)
    assert np.isfinite(pixels).all()


def test_predict_falls_back_to_input_frames_without_tests(tmp_path):
    dataset = create_dataset(tmp_path, with_test=False)
    result = loop.train_dataset("shot01", dataset, settings())
    assert result.status == "done", result.message
    prediction = predict_dataset("shot01", dataset)
    assert [p.name for p in prediction.files] == ["shot_out_1001.exr"]


def test_predict_cli_reports_missing_model(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    create_dataset(tmp_path)
    code = cli.main(["predict", "shot01"])
    out = capsys.readouterr().out
    assert code == 1
    assert "no run record" in out
