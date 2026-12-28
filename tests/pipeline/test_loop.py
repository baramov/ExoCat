import json
import re
import threading

import numpy as np
import pytest

from exocat.config import RunRecord, Settings
from exocat.data import exr
from exocat.events import EpochFinished, WarningEvent
from exocat.models.wrapper import ExoCatModelS
from exocat.training import checkpoint, loop

pytestmark = pytest.mark.pipeline


def make_dataset(tmp_path, pairs=2):
    root = tmp_path / "_work" / "shot01"
    root.mkdir(parents=True)
    for i in range(pairs):
        inp = np.zeros((16, 16, 3), dtype=np.float32)
        inp[..., 0] = 0.2 + 0.1 * i
        inp[..., 1] = 0.4
        inp[..., 2] = 0.6
        gt = np.zeros((16, 16, 4), dtype=np.float32)
        gt[..., :3] = inp * 0.8
        gt[..., 3] = 0.5
        exr.write_exr(root / f"shot_in_{1001 + i}.exr", inp, ["R", "G", "B"], dtype="float")
        exr.write_exr(root / f"shot_gt_{1001 + i}.exr", gt, ["R", "G", "B", "A"], dtype="float")
    test = np.full((16, 16, 3), 0.3, dtype=np.float32)
    exr.write_exr(root / "shot_test_1050.exr", test, ["R", "G", "B"], dtype="float")
    return root


def fast_settings(**overrides):
    base = Settings(
        epochs=2,
        checkpoint_interval=1,
        model_size="S",
        batch_size=2,
        crop_size=8,
        device="cpu",
        augmentations=False,
        resolution_stages=False,
        loss_domain="linear",
        ema=False,
        cache=False,
    )
    return Settings(**{**base.to_dict(), **overrides})


def collect_events():
    events = []
    return events, events.append


def test_train_dataset_disables_missing_perceptual_weights_with_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = make_dataset(tmp_path, pairs=1)
    events, emit = collect_events()
    result = loop.train_dataset(
        "shot01", root, fast_settings(epochs=1, perceptual_loss=True), emit=emit
    )
    assert result.status == "done", result.message
    assert result.run_record is not None
    record = RunRecord.load(result.run_record)
    assert record.settings.perceptual_loss is False
    warnings = [event.message for event in events if isinstance(event, WarningEvent)]
    assert any("perceptual loss disabled" in message for message in warnings)
    log_text = (root / "output" / f"train_{result.run_suffix}.log").read_text()
    assert "perceptual loss disabled" in log_text


def test_train_dataset_writes_checkpoints_models_metrics_and_log(tmp_path):
    root = make_dataset(tmp_path)
    events, emit = collect_events()
    result = loop.train_dataset(
        "shot01", root, fast_settings(epochs=3, checkpoint_interval=2), emit=emit
    )
    assert result.status == "done", result.message
    assert result.epochs_completed == 3
    assert result.final_model is not None
    assert re.fullmatch(r"model_epoch_00003_\d{8}_\d{6}\.pt", result.final_model.name)
    assert result.final_model.is_file()
    assert result.run_record is not None and result.run_record.is_file()
    record = RunRecord.load(result.run_record)
    assert record.status == "completed"
    assert record.epochs_completed == 3
    assert record.settings.epochs == 3
    assert record.channels_in == ["R", "G", "B"]
    assert record.channels_out == ["R", "G", "B", "A"]
    output = root / "output"
    ckpts = sorted(p.name for p in output.glob("checkpoint_epoch_*.json"))
    assert len(ckpts) == 1
    assert ckpts[0].startswith("checkpoint_epoch_00003_")
    assert len(list(output.glob("checkpoint_epoch_*.safetensors"))) == 1
    models = sorted(p.name for p in output.glob("model_epoch_*.pt"))
    assert len(models) == 2
    assert models[0].startswith("model_epoch_00002_")
    assert models[1].startswith("model_epoch_00003_")
    metrics_csv = output / f"metrics_{result.run_suffix}.csv"
    lines = metrics_csv.read_text().strip().splitlines()
    assert len(lines) == 3
    assert lines[1].startswith("1,")
    assert lines[2].startswith("3,")
    log_text = (output / f"train_{result.run_suffix}.log").read_text()
    assert "scan" in log_text and "channels" in log_text and "ckpt" in log_text
    assert "model_epoch_00002_" in log_text
    assert record.extra["latest_model"] == result.final_model.name
    sheets_folder = output / record.extra["contact_sheets_folder"]
    assert len(list(sheets_folder.glob("epoch_*.png"))) == 2
    previews = output / record.extra["previews_folder"]
    assert (previews / "shot_test_1050.png").is_file()
    assert (previews / "shot_test_1050.exr").is_file()
    types = [type(e).__name__ for e in events]
    assert "DatasetScanned" in types
    assert "ChannelsReported" in types
    assert "EpochFinished" in types
    assert "CheckpointSaved" in types
    assert "RunFinished" in types
    assert result.metrics is not None and np.isfinite(result.metrics["psnr"])
    final_ckpt = output / ckpts[0]
    meta = json.loads(final_ckpt.read_text())
    assert meta["model"]["size"] == "S"
    assert meta["settings"]["epochs"] == 3
    assert meta["run_suffix"] == result.run_suffix


def test_soft_stop_saves_checkpoint_and_resume_extends_run(tmp_path):
    root = make_dataset(tmp_path)
    stop = threading.Event()
    events = []

    def emit(event):
        events.append(event)
        if isinstance(event, EpochFinished) and event.epoch == 1:
            stop.set()

    result = loop.train_dataset(
        "shot01", root, fast_settings(epochs=3, checkpoint_interval=1), emit=emit, stop_event=stop
    )
    assert result.status == "stopped"
    assert result.epochs_completed == 1
    assert result.final_model is not None
    record = RunRecord.load(result.run_record)
    assert record.status == "stopped"
    assert record.epochs_completed == 1
    suffix = result.run_suffix

    resumed = loop.resume_dataset("shot01", root, epochs=3)
    assert resumed.status == "done", resumed.message
    assert resumed.run_suffix == suffix
    assert resumed.epochs_completed == 3
    final_record = RunRecord.load(resumed.run_record)
    assert final_record.settings.epochs == 3
    assert len(final_record.resume_history) == 1
    assert final_record.resume_history[0]["epochs"] == {"from": 3, "to": 3}
    assert final_record.status == "completed"
    final_model = checkpoint.final_model_path(root / "output", suffix)
    assert final_model is not None
    assert re.fullmatch(r"model_epoch_00003_\d{8}_\d{6}\.pt", final_model.name)
    metrics_lines = (root / "output" / f"metrics_{suffix}.csv").read_text().strip().splitlines()
    assert len(metrics_lines) == 4
    checkpoints = sorted((root / "output").glob("checkpoint_epoch_*.json"))
    assert len(checkpoints) == 1
    assert checkpoints[0].name.startswith("checkpoint_epoch_00003_")
    assert json.loads(checkpoints[0].read_text())["run_suffix"] == suffix
    models = sorted((root / "output").glob("model_epoch_*.pt"))
    assert [int(p.name.split("_")[2]) for p in models] == [1, 2, 3]


def test_resume_rejects_epoch_not_above_current(tmp_path):
    root = make_dataset(tmp_path)
    result = loop.train_dataset("shot01", root, fast_settings(epochs=1, checkpoint_interval=1))
    assert result.status == "done"
    bad = loop.resume_dataset("shot01", root, epochs=1)
    assert bad.status == "failed"
    assert bad.error is not None
    record = RunRecord.load(result.run_record)
    assert record.settings.epochs == 1


def test_cache_option_builds_cache_and_scans(tmp_path):
    root = make_dataset(tmp_path, pairs=1)
    events, emit = collect_events()
    result = loop.train_dataset(
        "shot01",
        root,
        fast_settings(epochs=1, checkpoint_interval=1, batch_size=1, cache=True),
        emit=emit,
    )
    assert result.status == "done", result.message
    assert (root / "_cache" / "manifest.json").is_file()
    messages = [e.message for e in events if getattr(e, "tag", "") == "cache"]
    assert any("GB required" in m for m in messages)


def test_ema_run_exports_ema_weights(tmp_path):
    root = make_dataset(tmp_path, pairs=1)
    result = loop.train_dataset(
        "shot01",
        root,
        fast_settings(epochs=1, checkpoint_interval=1, batch_size=2, ema=True),
    )
    assert result.status == "done", result.message
    ckpt = next((root / "output").glob("checkpoint_epoch_00001_*.json"))
    meta = json.loads(ckpt.read_text())
    assert meta["ema"]["enabled"] is True
    assert meta["export_prefix"] == "ema."
    from safetensors.torch import load_file

    tensors = load_file(str(ckpt.with_suffix(".safetensors")))
    assert any(k.startswith("ema.") for k in tensors)
    assert result.final_model is not None and result.final_model.is_file()


def test_oom_reduces_batch_and_completes(tmp_path, monkeypatch):
    root = make_dataset(tmp_path, pairs=2)
    original = ExoCatModelS.forward_norm
    calls = {"n": 0}

    def flaky_forward(self, x):
        calls["n"] += 1
        if x.shape[0] > 1 and calls["n"] == 1:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 1 GB)")
        return original(self, x)

    monkeypatch.setattr(ExoCatModelS, "forward_norm", flaky_forward)
    events, emit = collect_events()
    result = loop.train_dataset(
        "shot01", root, fast_settings(epochs=1, checkpoint_interval=1, batch_size=2), emit=emit
    )
    assert result.status == "done", result.message
    record = RunRecord.load(result.run_record)
    assert record.settings.batch_size == 1
    assert any(isinstance(e, WarningEvent) and "batch reduced 2 -> 1" in e.message for e in events)


def test_artifacts_use_timestamp_at_save_time(tmp_path, monkeypatch):
    from exocat.training import session as session_module

    root = make_dataset(tmp_path)
    monkeypatch.setattr(loop, "format_timestamp", lambda: "20261227_125500")
    stamps = iter(["20261227_130001", "20261227_131502", "20261227_132003"])
    monkeypatch.setattr(session_module, "format_timestamp", lambda: next(stamps))
    result = loop.train_dataset("shot01", root, fast_settings(epochs=2, checkpoint_interval=1))
    assert result.status == "done", result.message
    output = root / "output"
    assert result.run_suffix == "20261227_125500"
    assert (output / "metrics_20261227_125500.csv").is_file()
    assert (output / "train_20261227_125500.log").is_file()
    models = sorted(p.name for p in output.glob("model_epoch_*.pt"))
    assert models == [
        "model_epoch_00001_20261227_130001.pt",
        "model_epoch_00002_20261227_132003.pt",
    ]
    checkpoints = sorted(output.glob("checkpoint_epoch_*.json"))
    assert len(checkpoints) == 1
    assert checkpoints[0].name == "checkpoint_epoch_00002_20261227_132003.json"
    record = RunRecord.load(result.run_record)
    assert record.extra["previews_folder"] == "previews_20261227_131502"
    assert record.extra["contact_sheets_folder"] == "contact_sheets_20261227_131502"
    assert record.extra["latest_model"] == "model_epoch_00002_20261227_132003.pt"
    assert (output / "contact_sheets_20261227_131502" / "epoch_00001.png").is_file()
    assert (output / "contact_sheets_20261227_131502" / "epoch_00002.png").is_file()
    assert (output / "previews_20261227_131502" / "shot_test_1050.png").is_file()
    assert result.final_model is not None
    assert result.final_model.name == "model_epoch_00002_20261227_132003.pt"
