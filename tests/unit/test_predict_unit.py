"""Unit tests for predict helpers and CLI reporting.

Seams: predict_dataset errors and run_predict_cli reporter events, plus frame inference
shape/channel/size validation with a fake TorchScript module.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exocat import predict
from exocat.data import exr
from exocat.errors import ConfigError, DatasetError
from exocat.events import ErrorEvent, LogEvent

pytestmark = pytest.mark.unit


def test_unique_folder_increments_and_output_name_falls_back():
    output = Path("/tmp/out")
    assert predict._unique_folder(output, "base").name == "predict_base"
    assert predict._output_name(Path("shot_test_1050.exr")) == "shot_out_1050.exr"
    assert predict._output_name(Path("oddname.exr")) == "oddname_out.exr"


def test_resolve_device_falls_back_to_cpu_when_requested_accelerator_is_missing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert predict._resolve_device("cuda", "cpu").type == "cpu"
    assert predict._resolve_device("mps", "cpu").type == "cpu"
    assert predict._resolve_device(None, "cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert predict._resolve_device("cuda", "cpu").type == "cuda"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert predict._resolve_device("mps", "cpu").type == "mps"


def test_load_scripted_wraps_load_errors_and_calls_eval(monkeypatch):
    evaluated = []

    class Module:
        def eval(self):
            evaluated.append(True)
            return self

    monkeypatch.setattr(predict, "_torchscript_load", lambda path, device: Module())
    assert predict._load_scripted(Path("model.pt"), torch.device("cpu")) is not None
    assert evaluated == [True]

    def broken(path, device):
        raise RuntimeError("corrupt")

    monkeypatch.setattr(predict, "_torchscript_load", broken)
    with pytest.raises(ConfigError, match="cannot load exported model model.pt: corrupt"):
        predict._load_scripted(Path("model.pt"), torch.device("cpu"))


def test_infer_frame_writes_prediction_and_validates_model_output(tmp_path):
    folder = tmp_path / "predict"
    folder.mkdir()
    frame = np.arange(4 * 5 * 2, dtype=np.float32).reshape(4, 5, 2)

    class Loader:
        def load_input_frame(self, source):
            return frame

    scan = SimpleNamespace(channels_out=["R", "G"])
    source = Path("shot_test_0001.exr")

    def fake_scripted(tensor):
        return torch.ones(1, 2, 4, 5, dtype=torch.float32)

    output = predict._infer_frame(
        "shot01",
        fake_scripted,
        Loader(),
        scan,
        source,
        torch.device("cpu"),
        folder,
    )
    assert output == folder / "shot_out_0001.exr"
    info = exr.read_info(output)
    assert info.channels == ["R", "G"]
    assert (info.width, info.height) == (5, 4)
    pixels = exr.read_frame(output)
    assert np.allclose(pixels, 1.0)
    assert "shot" in output.name

    bad_outputs = [
        torch.ones(2, 2, 4, 5),
        torch.ones(1, 2, 4, 3),
        torch.ones(1, 1, 4, 5),
        torch.ones(1, 2, 4),
    ]
    for bad in bad_outputs:
        with pytest.raises(DatasetError, match="shot01"):
            predict._infer_frame(
                "shot01",
                lambda tensor, result=bad: result,
                Loader(),
                scan,
                source,
                torch.device("cpu"),
                folder,
            )


def test_predict_dataset_errors_for_missing_model_and_changed_channels(tmp_path, monkeypatch):
    output_dir = tmp_path / "shot01" / "output"
    output_dir.mkdir(parents=True)
    settings = SimpleNamespace(channel_classes={}, residual=False)
    record = SimpleNamespace(
        suffix="run_01",
        settings=settings,
        device="cpu",
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B"],
    )
    monkeypatch.setattr(predict, "newest_run_record", lambda output, name: None)
    with pytest.raises(ConfigError, match="no run record found"):
        predict.predict_dataset("shot01", tmp_path / "shot01")

    monkeypatch.setattr(
        predict, "newest_run_record", lambda output, name: (record, output / "r.json")
    )
    monkeypatch.setattr(predict.checkpoint, "final_model_path", lambda output, suffix: None)
    with pytest.raises(ConfigError, match="no exported model found"):
        predict.predict_dataset("shot01", tmp_path / "shot01")

    model = output_dir / "model.pt"
    model.write_bytes(b"pt")
    monkeypatch.setattr(predict.checkpoint, "final_model_path", lambda output, suffix: model)
    scan = SimpleNamespace(channels_in=["R"], channels_out=["R", "G", "B"])
    monkeypatch.setattr(predict.DatasetScan, "scan", lambda *a, **k: scan)
    with pytest.raises(DatasetError, match="dataset channels differ"):
        predict.predict_dataset("shot01", tmp_path / "shot01")


def test_predict_dataset_writes_frames_with_fake_model(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "shot01"
    output_dir = dataset_dir / "output"
    output_dir.mkdir(parents=True)
    model = output_dir / "model.pt"
    model.write_bytes(b"pt")
    settings = SimpleNamespace(channel_classes={}, residual=False)
    record = SimpleNamespace(
        suffix="run_01",
        settings=settings,
        device="cpu",
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B"],
    )
    monkeypatch.setattr(
        predict, "newest_run_record", lambda output, name: (record, output / "r.json")
    )
    monkeypatch.setattr(predict.checkpoint, "final_model_path", lambda output, suffix: model)
    scan = SimpleNamespace(
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B"],
        test_files=[],
        pairs=[SimpleNamespace(input_path=Path("shot_in_0001.exr"))],
    )
    monkeypatch.setattr(predict.DatasetScan, "scan", lambda *a, **k: scan)

    class Loader:
        def __init__(self, scan_arg):
            pass

        def load_input_frame(self, source):
            return np.zeros((4, 4, 3), dtype=np.float32)

    monkeypatch.setattr(predict, "CropLoader", Loader)
    monkeypatch.setattr(predict, "_torchscript_load", lambda path, device: LazyModel())
    result = predict.predict_dataset("shot01", dataset_dir)
    assert result.folder.parent == output_dir
    assert [path.name for path in result.files] == ["shot_out_0001.exr"]


class LazyModel:
    def eval(self):
        return self

    def __call__(self, tensor):
        return torch.zeros(1, 3, tensor.shape[2], tensor.shape[3])


def test_run_predict_cli_reports_errors_and_successes(tmp_path, monkeypatch):
    events = []
    reporter = events.append
    assert predict.run_predict_cli("../bad", reporter=reporter, work_dir=tmp_path) == 1
    assert isinstance(events[-1], ErrorEvent)
    assert "not found in _work" in events[-1].message

    events.clear()
    assert predict.run_predict_cli("missing", reporter=reporter, work_dir=tmp_path) == 1
    assert isinstance(events[-1], ErrorEvent)

    (tmp_path / "shot01").mkdir()
    events.clear()

    def raise_config(dataset, dataset_dir):
        raise ConfigError("broken", hint="fix it")

    monkeypatch.setattr(predict, "predict_dataset", raise_config)
    assert predict.run_predict_cli("shot01", reporter=reporter, work_dir=tmp_path) == 1
    assert events[-1].message == "broken"
    assert events[-1].hint == "fix it"

    events.clear()
    monkeypatch.setattr(
        predict,
        "predict_dataset",
        lambda dataset, dataset_dir: predict.PredictResult(
            folder=Path("output/predict_x"), files=[Path("output/predict_x/shot_out_0001.exr")]
        ),
    )
    assert predict.run_predict_cli("shot01", reporter=reporter, work_dir=tmp_path) == 0
    messages = [event.message for event in events if isinstance(event, LogEvent)]
    assert messages == [
        "predict_x/shot_out_0001.exr",
        "1 frames written to output/predict_x",
    ]
