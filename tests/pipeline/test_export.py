import json

import pytest
import torch
from safetensors.torch import save_file

from exocat.export import torchscript
from exocat.models.wrapper import ModelSpec

pytestmark = pytest.mark.pipeline


def make_checkpoint(tmp_path, size="S", cin=3, cout=3, residual=True):
    torch.manual_seed(7)
    spec = ModelSpec(
        size=size,
        cin=cin,
        cout=cout,
        norm_in=[1.0] * cin,
        norm_out=[0.5] * cout,
        residual=residual,
        residual_map=list(range(cout)) if residual else [],
    )
    model = spec.build().eval()
    state = {
        f"model.{key}": value.detach().contiguous() for key, value in model.state_dict().items()
    }
    weights = tmp_path / "checkpoint_00001.safetensors"
    save_file(state, str(weights))
    metadata = {
        "model": spec.to_dict(),
        "settings": {"crop_size": 16},
        "export_prefix": "model.",
    }
    meta_path = tmp_path / "checkpoint_00001.json"
    meta_path.write_text(json.dumps(metadata))
    out = tmp_path / "model_epoch_00001.pt"
    return meta_path, weights, out, spec


def test_export_scripts_and_passes_light_check_in_torch_2_7_1(tmp_path):
    meta_path, weights, out, _ = make_checkpoint(tmp_path)
    result = torchscript.export_checkpoint(meta_path, weights, out)
    assert out.is_file()
    assert result["ok"] is True
    assert result["torch"].startswith("2.7.1")
    assert result["max_delta"] <= 1e-4
    assert result["size"] == "S"


def test_export_uses_ema_prefix_when_configured(tmp_path):
    meta_path, weights, out, spec = make_checkpoint(tmp_path)
    torch.manual_seed(11)
    ema_model = spec.build().eval()
    state = {
        f"ema.{key}": value.detach().contiguous() for key, value in ema_model.state_dict().items()
    }
    from safetensors.torch import load_file

    existing = load_file(str(weights))
    existing.update(state)
    save_file(existing, str(weights))
    metadata = json.loads(meta_path.read_text())
    metadata["export_prefix"] = "ema."
    meta_path.write_text(json.dumps(metadata))
    result = torchscript.export_checkpoint(meta_path, weights, out)
    assert result["ok"] is True


def test_export_fails_cleanly_with_missing_weights(tmp_path):
    meta_path, weights, out, _ = make_checkpoint(tmp_path)
    metadata = json.loads(meta_path.read_text())
    metadata["export_prefix"] = "missing."
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(Exception) as info:
        torchscript.export_checkpoint(meta_path, weights, out)
    assert "export" in str(info.value).lower()
