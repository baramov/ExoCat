import copy
import json

import pytest
import torch
from safetensors.torch import load_file

from exocat.config import Settings
from exocat.models.wrapper import ModelSpec
from exocat.training import checkpoint

pytestmark = pytest.mark.unit


def make_spec(size="S", residual=True):
    return ModelSpec(
        size=size,
        cin=3,
        cout=3 if residual else 4,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[1.0] * (3 if residual else 4),
        residual=residual,
        residual_map=[0, 1, 2] if residual else [],
    )


def trained_objects(ema=True):
    torch.manual_seed(0)
    spec = make_spec()
    model = spec.build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(1, 3, 8, 8)
    for _ in range(2):
        optimizer.zero_grad()
        loss = model.forward_norm(x).pow(2).mean()
        loss.backward()
        optimizer.step()
    ema_model = copy.deepcopy(model) if ema else None
    if ema_model is not None:
        with torch.no_grad():
            for p in ema_model.parameters():
                p.mul_(0.9)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    scaler._scale = torch.tensor(1234.0)
    ema_state = {"enabled": ema, "decay": 0.999, "started": True, "updates": 3}
    return spec, model, ema_model, optimizer, scaler, ema_state


def test_save_and_restore_checkpoint_roundtrip(tmp_path):
    spec, model, ema_model, optimizer, scaler, ema_state = trained_objects(ema=True)
    json_path, weights_path = checkpoint.save_checkpoint(
        output_dir=tmp_path,
        suffix="20261226_183520",
        epoch=100,
        step=400,
        settings=Settings(epochs=500, checkpoint_interval=100),
        spec=spec,
        model=model,
        ema_model=ema_model,
        optimizer=optimizer,
        scaler=scaler,
        ema_state=ema_state,
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B"],
        norm_in={"R": 1.0, "G": 1.0, "B": 1.0},
        norm_out={"R": 1.0, "G": 1.0, "B": 1.0},
        amp={"enabled": True, "dtype": "fp16", "device_type": "cpu"},
        versions={"exocat": "1.0.0", "torch": torch.__version__},
    )
    assert json_path.name == "checkpoint_epoch_00100_20261226_183520.json"
    assert weights_path.name == "checkpoint_epoch_00100_20261226_183520.safetensors"
    meta = json.loads(json_path.read_text())
    assert meta["run_suffix"] == "20261226_183520"
    assert meta["epoch"] == 100
    assert meta["step"] == 400
    assert meta["seed"] == 1337
    assert meta["model"]["size"] == "S"
    assert meta["export_prefix"] == "ema."
    assert meta["ema"]["enabled"] is True
    assert meta["channels"]["out"] == ["R", "G", "B"]
    tensors = load_file(str(weights_path))
    assert any(k.startswith("model.") for k in tensors)
    assert any(k.startswith("ema.") for k in tensors)
    assert any(k.startswith("optimizer.") for k in tensors)

    restored = checkpoint.restore_checkpoint(json_path, device="cpu")
    for key, value in model.state_dict().items():
        assert torch.equal(restored.model.state_dict()[key], value)
    assert restored.ema_model is not None
    for key, value in ema_model.state_dict().items():
        assert torch.equal(restored.ema_model.state_dict()[key], value)
    original_params = list(model.parameters())
    restored_params = list(restored.optimizer.param_groups[0]["params"])
    for index, param in enumerate(original_params):
        state = optimizer.state[param]
        restored_state = restored.optimizer.state[restored_params[index]]
        assert torch.equal(state["exp_avg"], restored_state["exp_avg"])
        assert torch.equal(state["exp_avg_sq"], restored_state["exp_avg_sq"])
    assert restored.epoch == 100
    assert restored.step == 400
    assert restored.settings == Settings(epochs=500, checkpoint_interval=100)
    assert restored.ema_state["started"] is True
    assert restored.scaler.state_dict()["scale"] == pytest.approx(1234.0)


def test_checkpoint_without_ema_and_direct_output_uses_model_prefix(tmp_path):
    spec, model, _, optimizer, scaler, _ = trained_objects(ema=False)
    json_path, weights_path = checkpoint.save_checkpoint(
        output_dir=tmp_path,
        suffix="s1",
        epoch=1,
        step=1,
        settings=Settings(),
        spec=spec,
        model=model,
        ema_model=None,
        optimizer=optimizer,
        scaler=scaler,
        ema_state={"enabled": False, "decay": 0.999, "started": False, "updates": 0},
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B"],
        norm_in={"R": 1.0, "G": 1.0, "B": 1.0},
        norm_out={"R": 1.0, "G": 1.0, "B": 1.0},
        amp={"enabled": False, "dtype": "fp32", "device_type": "cpu"},
        versions={},
    )
    meta = json.loads(json_path.read_text())
    assert meta["export_prefix"] == "model."
    restored = checkpoint.restore_checkpoint(json_path, device="cpu")
    assert restored.ema_model is None
    assert restored.scaler is not None


def test_latest_checkpoint_selects_highest_epoch_for_suffix(tmp_path):
    assert checkpoint.latest_checkpoint(tmp_path, "s1") is None
    for epoch in (10, 50, 20):
        (tmp_path / f"checkpoint_epoch_{epoch:05d}_s1.json").write_text("{}")
        (tmp_path / f"checkpoint_epoch_{epoch:05d}_s1.safetensors").write_text("x")
    (tmp_path / "checkpoint_epoch_09999_other.json").write_text("{}")
    (tmp_path / "checkpoint_epoch_09999_other.safetensors").write_text("x")
    found = checkpoint.latest_checkpoint(tmp_path, "s1")
    assert found is not None
    assert found[0].name == "checkpoint_epoch_00050_s1.json"


def test_final_model_selects_highest_epoch_and_suffix(tmp_path):
    assert checkpoint.final_model_path(tmp_path, "s1") is None
    for epoch in (10, 50, 20):
        (tmp_path / f"model_epoch_{epoch:05d}_s1.pt").write_text("x")
    (tmp_path / "model_epoch_09999_other.pt").write_text("x")
    final = checkpoint.final_model_path(tmp_path, "s1")
    assert final is not None
    assert final.name == "model_epoch_00050_s1.pt"


def test_save_is_atomic_and_no_temp_files_left(tmp_path):
    spec, model, _, optimizer, scaler, _ = trained_objects(ema=False)
    checkpoint.save_checkpoint(
        output_dir=tmp_path,
        suffix="s1",
        epoch=1,
        step=1,
        settings=Settings(),
        spec=spec,
        model=model,
        ema_model=None,
        optimizer=optimizer,
        scaler=scaler,
        ema_state={"enabled": False, "decay": 0.999, "started": False, "updates": 0},
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B"],
        norm_in={"R": 1.0, "G": 1.0, "B": 1.0},
        norm_out={"R": 1.0, "G": 1.0, "B": 1.0},
        amp={"enabled": False, "dtype": "fp32", "device_type": "cpu"},
        versions={},
    )
    leftovers = [p for p in tmp_path.iterdir() if "tmp" in p.name]
    assert leftovers == []


def test_prune_checkpoints_keeps_only_latest_pair_for_suffix(tmp_path):
    for epoch in (10, 50, 20):
        for ext in ("json", "safetensors"):
            (tmp_path / f"checkpoint_epoch_{epoch:05d}_s1.{ext}").write_text("x")
    for ext in ("json", "safetensors"):
        (tmp_path / f"checkpoint_epoch_00050_other.{ext}").write_text("x")
    (tmp_path / "model_epoch_00050_s1.pt").write_text("x")
    checkpoint.prune_checkpoints(tmp_path, "s1", keep_epoch=50)
    kept = sorted(p.name for p in tmp_path.glob("checkpoint_epoch_*.json"))
    assert kept == ["checkpoint_epoch_00050_other.json", "checkpoint_epoch_00050_s1.json"]
    assert (tmp_path / "checkpoint_epoch_00050_s1.safetensors").is_file()
    assert not (tmp_path / "checkpoint_epoch_00010_s1.safetensors").exists()
    assert not (tmp_path / "checkpoint_epoch_00020_s1.json").exists()
    assert (tmp_path / "model_epoch_00050_s1.pt").is_file()


def test_latest_and_prune_support_per_save_timestamp_names(tmp_path):
    for name, run_suffix, epoch in (
        ("20261227_120000", "run1", 10),
        ("20261227_120010", "run1", 20),
        ("20261227_120005", "run2", 5),
    ):
        json_path = tmp_path / f"checkpoint_epoch_{epoch:05d}_{name}.json"
        json_path.write_text(json.dumps({"epoch": epoch, "run_suffix": run_suffix}))
        json_path.with_suffix(".safetensors").write_text("x")
    found = checkpoint.latest_checkpoint(tmp_path, "run1")
    assert found is not None
    assert found[0].name == "checkpoint_epoch_00020_20261227_120010.json"
    checkpoint.prune_checkpoints(tmp_path, "run1", keep_epoch=20)
    kept = sorted(p.name for p in tmp_path.glob("checkpoint_epoch_*.json"))
    assert kept == [
        "checkpoint_epoch_00005_20261227_120005.json",
        "checkpoint_epoch_00020_20261227_120010.json",
    ]
    assert isinstance(checkpoint.final_model_path(tmp_path, "run1"), type(None))


def test_final_model_path_uses_record_latest_model(tmp_path):
    model_name = "model_epoch_00020_20261227_120010.pt"
    (tmp_path / model_name).write_text("x")
    (tmp_path / "shot01_run1.json").write_text(
        json.dumps({"dataset": "shot01", "suffix": "run1", "latest_model": model_name})
    )
    found = checkpoint.final_model_path(tmp_path, "run1")
    assert found is not None
    assert found.name == model_name


def test_atomic_writers_clean_temporary_files_when_replace_fails(tmp_path, monkeypatch):
    def fail_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(checkpoint.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        checkpoint._atomic_write_json(tmp_path / "data.json", {"a": 1})
    assert [p for p in tmp_path.iterdir() if "tmp" in p.name] == []
    with pytest.raises(OSError, match="replace failed"):
        checkpoint._atomic_save_tensors(tmp_path / "weights.safetensors", {"a": torch.zeros(1)})
    assert [p for p in tmp_path.iterdir() if "tmp" in p.name] == []


def test_device_type_and_missing_module_state(tmp_path):
    assert checkpoint._device_type("cuda") == "cuda"
    assert checkpoint._device_type("cuda:1") == "cuda"
    assert checkpoint._device_type("mps") == "mps"
    assert checkpoint._device_type("cpu") == "cpu"
    spec = make_spec()
    assert checkpoint._load_module_state(spec, {}, "model.", "cpu") is None
    optimizer = checkpoint._restore_optimizer(spec.build(), {"optimizer": {}}, {}, "cpu")
    assert isinstance(optimizer, torch.optim.AdamW)


def test_restore_checkpoint_rejects_missing_model_weights(tmp_path):
    from safetensors.torch import save_file

    spec = make_spec()
    json_path = tmp_path / "checkpoint_epoch_00001_s1.json"
    json_path.write_text(
        json.dumps(
            {
                "model": spec.to_dict(),
                "settings": Settings().to_dict(),
                "epoch": 1,
                "step": 1,
                "ema": {"enabled": False},
                "amp": {"enabled": False},
            }
        )
    )
    save_file({"ema.weight": torch.zeros(1)}, str(json_path.with_suffix(".safetensors")))
    with pytest.raises(Exception) as info:
        checkpoint.restore_checkpoint(json_path, device="cpu")
    assert "has no model weights" in str(info.value)


def test_prune_and_latest_ignore_malformed_or_incomplete_files(tmp_path):
    checkpoint.prune_checkpoints(tmp_path / "missing", "s1", keep_epoch=1)
    (tmp_path / "checkpoint_epoch_bad_s1.json").write_text("{}")
    (tmp_path / "checkpoint_epoch_00010_s1.json").write_text("{}")
    (tmp_path / "checkpoint_epoch_00020_s1.json").write_text("{}")
    (tmp_path / "checkpoint_epoch_00020_s1.safetensors").write_text("x")
    checkpoint.prune_checkpoints(tmp_path, "s1", keep_epoch=20)
    assert not (tmp_path / "checkpoint_epoch_00010_s1.json").exists()
    assert (tmp_path / "checkpoint_epoch_bad_s1.json").exists()
    found = checkpoint.latest_checkpoint(tmp_path, "s1")
    assert found is not None
    assert found[0].name == "checkpoint_epoch_00020_s1.json"


def test_final_model_path_skips_corrupt_records_and_missing_targets(tmp_path):
    assert checkpoint.final_model_path(tmp_path / "missing", "s1") is None
    (tmp_path / "shot01_run.json").write_text("{broken")
    (tmp_path / "shot01_other.json").write_text(json.dumps({"suffix": "other"}))
    (tmp_path / "shot01_run2.json").write_text(
        json.dumps({"suffix": "run2", "latest_model": "missing.pt"})
    )
    assert checkpoint.final_model_path(tmp_path, "run2") is None
    (tmp_path / "model_epoch_00001_run2.pt").write_text("x")
    assert checkpoint.final_model_path(tmp_path, "run2").name == "model_epoch_00001_run2.pt"


def test_load_weights_from_checkpoint_validates_prefix_and_returns_spec(tmp_path):
    from safetensors.torch import save_file

    spec = make_spec()
    model = spec.build()
    weights = tmp_path / "weights.safetensors"
    save_file(
        {f"model.{key}": value.contiguous() for key, value in model.state_dict().items()},
        str(weights),
    )
    metadata = tmp_path / "checkpoint.json"
    metadata.write_text(json.dumps({"model": spec.to_dict(), "export_prefix": "model."}))
    loaded, loaded_spec, returned_metadata = checkpoint.load_weights_from_checkpoint(
        metadata, weights
    )
    assert loaded_spec == spec
    assert returned_metadata["export_prefix"] == "model."
    with torch.no_grad():
        x = torch.randn(1, 3, 8, 8)
        assert torch.equal(loaded(x), model.eval()(x))

    metadata.write_text(json.dumps({"model": spec.to_dict(), "export_prefix": "missing."}))
    with pytest.raises(Exception) as info:
        checkpoint.load_weights_from_checkpoint(metadata, weights)
    assert "no weights with prefix 'missing.'" in str(info.value)
    loaded_ema, _, _ = checkpoint.load_weights_from_checkpoint(metadata, weights, prefix="model.")
    assert loaded_ema is not None
