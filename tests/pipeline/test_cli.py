import json

import numpy as np
import pytest

from exocat import cli
from exocat.config import RunRecord
from exocat.data import exr

pytestmark = pytest.mark.pipeline


def create_dataset(root, pairs=1, out_channels=("R", "G", "B", "A"), inp_channels=("R", "G", "B")):
    dataset = root / "_work" / "shot01"
    dataset.mkdir(parents=True)
    x = np.linspace(0.0, 0.5, 16, dtype=np.float32)
    for i in range(pairs):
        inp = np.empty((16, 16, len(inp_channels)), dtype=np.float32)
        for c in range(len(inp_channels)):
            inp[:, :, c] = 0.2 * (1 + x[None, :] * (1 + 0.1 * c)) + 0.01 * i
        gt = np.empty((16, 16, len(out_channels)), dtype=np.float32)
        for c in range(len(out_channels)):
            gt[:, :, c] = 0.4 * (1 + x[None, :] * (1 + 0.1 * c)) + 0.01 * i
        exr.write_exr(dataset / f"shot_in_{1001 + i}.exr", inp, list(inp_channels), dtype="float")
        exr.write_exr(dataset / f"shot_gt_{1001 + i}.exr", gt, list(out_channels), dtype="float")
    test = np.full((16, 16, len(inp_channels)), 0.3, dtype=np.float32)
    exr.write_exr(dataset / "shot_test_1050.exr", test, list(inp_channels), dtype="float")
    return dataset


TRAIN_FLAGS = [
    "train",
    "--only",
    "shot01",
    "--epochs",
    "1",
    "--checkpoint-interval",
    "1",
    "--model-size",
    "S",
    "--batch-size",
    "1",
    "--crop-size",
    "8",
    "--device",
    "cpu",
    "--gpu",
    "0",
    "--no-augmentations",
    "--no-resolution-stages",
    "--loss-domain",
    "linear",
]


def test_doctor_reports_environment(capsys):
    code = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "exocat 1.0.0" in out
    assert "torch" in out
    assert "openimageio" in out
    assert "export pin torch 2.7.1 ok" in out
    assert "datasets in _work" in out


def test_doctor_json_mode_is_json_lines(capsys):
    code = cli.main(["--json", "doctor"])
    out = capsys.readouterr().out
    assert code == 0
    payloads = [json.loads(line) for line in out.strip().splitlines()]
    assert all("type" in payload for payload in payloads)
    assert any("export pin" in payload["message"] for payload in payloads)


def test_inspect_does_not_move_files_and_prints_channels(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dataset = create_dataset(tmp_path)
    code = cli.main(["inspect"])
    out = capsys.readouterr().out
    assert code == 0
    assert not (dataset / "input").exists()
    assert "scan      shot01: 1 pair, 1 test frame" in out
    assert "channels  in   R G B" in out
    assert "out  R G B A" in out
    assert "ranges" in out


def test_train_cli_only_and_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dataset = create_dataset(tmp_path)
    code = cli.main(TRAIN_FLAGS)
    out = capsys.readouterr().out
    assert code == 0, out
    assert (dataset / "input").exists()
    assert "scan      shot01" in out
    assert "model     U-Net S" in out
    assert "ckpt      epoch 00001" in out
    assert "summary   1 done, 0 failed, 0 skipped, 0 stopped" in out
    output = dataset / "output"
    records = list(output.glob("shot01_*.json"))
    assert len(records) == 1
    record = RunRecord.load(records[0])
    assert record.settings.epochs == 1
    assert record.settings.device == "cpu"
    assert record.settings.gpu == 0
    assert record.gpu is None
    assert list(output.glob("model_epoch_00001_*.pt"))

    code = cli.main(
        ["resume", "shot01", "--epochs", "2", "--checkpoint-interval", "1", "--gpu", "1"]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "resume" in out
    assert "summary   1 done" in out
    record = RunRecord.load(records[0])
    assert record.settings.epochs == 2
    assert record.settings.gpu == 1
    assert record.resume_history[0]["gpu"] == {"from": 0, "to": 1}
    assert list(output.glob("model_epoch_00002_*.pt"))
    from exocat.config import load_dataset_settings

    saved = load_dataset_settings(dataset)
    assert saved is not None and saved.gpu == 1


def test_train_cli_failed_dataset_reports_reason_and_nonzero_exit(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "_work" / "bad"
    dataset.mkdir(parents=True)
    inp = np.full((16, 16, 3), 0.5, dtype=np.float32)
    gt = np.full((16, 16, 4), 0.5, dtype=np.float32)
    exr.write_exr(dataset / "a_in_1001.exr", inp, ["R", "G", "B"], dtype="float")
    exr.write_exr(dataset / "a_gt_1001.exr", gt, ["R", "G", "B", "A"], dtype="float")
    exr.write_exr(
        dataset / "a_in_1002.exr",
        np.full((16, 16, 4), 0.5, dtype=np.float32),
        ["R", "G", "B", "A"],
        dtype="float",
    )
    exr.write_exr(dataset / "a_gt_1002.exr", gt, ["R", "G", "B", "A"], dtype="float")
    code = cli.main(
        [
            "train",
            "--only",
            "bad",
            "--model-size",
            "S",
            "--batch-size",
            "1",
            "--crop-size",
            "8",
            "--device",
            "cpu",
        ]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "summary   0 done, 1 failed" in out
    assert "failed bad:" in out
    assert "channel set differs" in out


def test_train_cli_empty_dataset_skipped_and_json_lines(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "_work" / "empty").mkdir(parents=True)
    code = cli.main(["--json", "train"])
    out = capsys.readouterr().out
    assert code == 0
    payloads = [json.loads(line) for line in out.strip().splitlines()]
    assert all("time" in payload for payload in payloads)
    assert any(
        payload["type"] == "run_finished" and payload["status"] == "skipped" for payload in payloads
    )


def test_train_cli_warns_and_disables_missing_perceptual_weights(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dataset = create_dataset(tmp_path)
    code = cli.main([*TRAIN_FLAGS, "--perceptual-loss"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "perceptual loss disabled" in out
    assert "vgg16-397923af.pth" in out
    records = list((dataset / "output").glob("shot01_*.json"))
    assert len(records) == 1
    record = RunRecord.load(records[0])
    assert record.settings.perceptual_loss is False


def test_train_cli_rejects_invalid_gpu(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    create_dataset(tmp_path)
    code = cli.main(["train", "--only", "shot01", "--gpu", "first", "--device", "cpu"])
    out = capsys.readouterr().out
    assert code == 1
    assert "gpu must be" in out
    code = cli.main(["train", "--only", "shot01", "--gpu=-1", "--device", "cpu"])
    out = capsys.readouterr().out
    assert code == 1
    assert "non-negative integer" in out


def test_train_cli_only_missing_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = cli.main(["train", "--only", "missing"])
    out = capsys.readouterr().out
    assert code == 1
    assert "not found" in out


def test_no_command_without_tui_prints_hint(capsys):
    code = cli.main(["--no-tui"])
    out = capsys.readouterr().out
    assert code == 0
    assert "use one of" in out


def test_resume_rejects_path_like_dataset_name(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    create_dataset(tmp_path)
    code = cli.main(["resume", "../shot01"])
    out = capsys.readouterr().out
    assert code == 1
    assert "not found" in out
