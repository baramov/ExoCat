import io
import pickle
import zipfile
from pathlib import Path

import pytest
import torch

from exocat.training import losses

pytestmark = pytest.mark.unit


def test_symlog_torch_matches_numpy_formula_and_is_differentiable():
    x = torch.tensor([-4.0, -0.18, 0.0, 0.18, 2.0, 10.0], requires_grad=True)
    y = losses.symlog_torch(x, 0.18)
    expected = torch.sign(x.detach()) * torch.log1p(torch.abs(x.detach()) / 0.18)
    assert torch.allclose(y, expected)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_domain_transform_selects_symlog_or_linear():
    x = torch.tensor([1.0, -1.0])
    assert torch.allclose(losses.domain_transform(x, "linear", 0.18), x)
    assert torch.allclose(losses.domain_transform(x, "symlog", 0.18), losses.symlog_torch(x, 0.18))


def test_loss_computer_zero_for_identical_predictions():
    loss = losses.LossComputer(
        domain="symlog",
        symlog_b=0.18,
        matte_mask_out=[False, False, False, True],
    )
    x = torch.rand(2, 4, 8, 8)
    total, parts = loss.compute(x, x)
    assert total.item() == pytest.approx(0.0, abs=1e-6)
    assert parts["l1"] == pytest.approx(0.0, abs=1e-6)
    assert parts["dice"] == pytest.approx(0.0, abs=1e-5)


def test_matte_channels_use_linear_domain_and_soft_dice():
    pred = torch.zeros(1, 2, 4, 4)
    target = torch.ones(1, 2, 4, 4)
    loss = losses.LossComputer(
        domain="symlog",
        symlog_b=0.18,
        matte_mask_out=[False, True],
    )
    total, parts = loss.compute(pred, target)
    default_loss = torch.sign(torch.tensor(1.0)) * torch.log1p(torch.tensor(1.0) / 0.18)
    expected_l1 = (default_loss + 1.0) / 2.0
    assert parts["l1"] == pytest.approx(float(expected_l1), rel=1e-5)
    assert parts["dice"] == pytest.approx(1.0, abs=1e-4)
    assert total.item() == pytest.approx(parts["l1"] + parts["dice"], rel=1e-5)


def test_data_channels_use_domain_and_matte_does_not():
    pred = torch.full((1, 2, 2, 2), 0.0)
    target = torch.full((1, 2, 2, 2), 2.0)
    symlog_loss = losses.LossComputer(domain="symlog", symlog_b=0.18, matte_mask_out=[False, False])
    linear_loss = losses.LossComputer(domain="linear", symlog_b=0.18, matte_mask_out=[False, False])
    _, symlog_parts = symlog_loss.compute(pred, target)
    _, linear_parts = linear_loss.compute(pred, target)
    assert linear_parts["l1"] == pytest.approx(2.0)
    assert symlog_parts["l1"] == pytest.approx(
        float(losses.symlog_torch(torch.tensor(2.0), 0.18)), rel=1e-5
    )


def test_loss_is_differentiable_for_all_channel_types():
    loss = losses.LossComputer(
        domain="linear",
        symlog_b=0.18,
        matte_mask_out=[False, True],
    )
    pred = torch.rand(1, 2, 6, 6, requires_grad=True)
    target = torch.rand(1, 2, 6, 6)
    total, _ = loss.compute(pred, target)
    total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0


def test_soft_dice_loss_values():
    pred = torch.zeros(1, 1, 4, 4)
    target = torch.ones(1, 1, 4, 4)
    assert losses.soft_dice_loss(pred, target).item() == pytest.approx(1.0, abs=1e-4)
    assert losses.soft_dice_loss(target, target).item() == pytest.approx(0.0, abs=1e-5)


def test_fixed_view_transform_shape_and_monotonic():
    x = torch.tensor([-1.0, 0.0, 0.18, 1.0, 4.0, 100.0])
    y = losses.view_transform_torch(x)
    assert torch.all(y >= 0) and torch.all(y <= 1)
    valid = y[1:]
    assert torch.all(valid[1:] >= valid[:-1])
    assert y[5].item() == pytest.approx(1.0, abs=1e-3)
    x_grad = torch.tensor([0.5], requires_grad=True)
    losses.view_transform_torch(x_grad).sum().backward()
    assert x_grad.grad is not None and x_grad.grad.item() > 0


class FakeFeatures(torch.nn.Module):
    def forward(self, x):
        return (x, x * 2.0, x * 0.5, x + 1.0)


def test_perceptual_loss_with_injected_features_is_differentiable():
    module = losses.PerceptualLoss(
        weights_path="",
        device="cpu",
        features=FakeFeatures(),
    )
    pred = torch.rand(1, 3, 8, 8, requires_grad=True)
    target = torch.rand(1, 3, 8, 8)
    value = module(pred, target)
    assert value.item() >= 0
    value.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_perceptual_loss_buffers_follow_requested_device():
    module = losses.PerceptualLoss(
        weights_path="",
        device="meta",
        features=FakeFeatures(),
    )
    assert module.mean.device.type == "meta"
    assert module.std.device.type == "meta"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_perceptual_loss_runs_on_mps_with_same_device_buffers():
    module = losses.PerceptualLoss(
        weights_path="",
        device="mps",
        features=FakeFeatures(),
    )
    pred = torch.rand(1, 3, 8, 8, device="mps")
    target = torch.rand(1, 3, 8, 8, device="mps")
    assert module.mean.device.type == "mps"
    value = module(pred, target)
    assert torch.isfinite(value).all()


def test_perceptual_loss_pads_or_truncates_colour_channels_to_three():
    module = losses.PerceptualLoss(
        weights_path="",
        device="cpu",
        features=FakeFeatures(),
    )
    for channels in (1, 2, 4):
        pred = torch.rand(1, channels, 4, 4)
        target = torch.rand(1, channels, 4, 4)
        assert torch.isfinite(module(pred, target))


def test_perceptual_loss_rejects_empty_channels():
    module = losses.PerceptualLoss(weights_path="", device="cpu", features=FakeFeatures())
    with pytest.raises(ValueError):
        module(torch.zeros(1, 0, 4, 4), torch.zeros(1, 0, 4, 4))


def test_perceptual_loss_with_missing_weights_file_raises_config_error(tmp_path):
    with pytest.raises(Exception) as info:
        losses.PerceptualLoss(weights_path=str(tmp_path / "missing.pth"), device="cpu")
    assert "VGG16" in str(info.value)


def test_load_weights_payload_accepts_legacy_torchvision_format(tmp_path):
    path = tmp_path / "vgg16.pth"
    payload = {
        "features.0.weight": torch.zeros(64, 3, 3, 3),
        "features.0.bias": torch.zeros(64),
    }
    torch.save(payload, path, _use_new_zipfile_serialization=False)
    assert not zipfile.is_zipfile(path)
    loaded = losses._load_weights_payload(str(path))
    assert torch.equal(loaded["features.0.weight"], payload["features.0.weight"])
    assert torch.equal(loaded["features.0.bias"], payload["features.0.bias"])


def test_restricted_legacy_unpickler_blocks_unknown_objects():
    data = pickle.dumps(Path)
    with pytest.raises(pickle.UnpicklingError):
        losses._RestrictedLegacyUnpickler(io.BytesIO(data)).load()


def test_loss_computer_includes_perceptual_weight():
    perceptual = losses.PerceptualLoss(weights_path="", device="cpu", features=FakeFeatures())
    loss = losses.LossComputer(
        domain="linear",
        symlog_b=0.18,
        matte_mask_out=[False, False, False],
        perceptual=perceptual,
    )
    pred = torch.rand(1, 3, 4, 4)
    target = torch.rand(1, 3, 4, 4)
    total, parts = loss.compute(pred, target)
    assert parts["perceptual"] > 0
    assert total.item() == pytest.approx(parts["l1"] + parts["perceptual"] * 0.1, rel=1e-5)


def fake_torchvision(monkeypatch):
    import torchvision

    features = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3, padding=1),
        *[torch.nn.Identity() for _ in range(22)],
    )

    class FakeVgg:
        pass

    model = FakeVgg()
    model.features = features
    monkeypatch.setattr(torchvision.models, "vgg16", lambda weights=None: model)
    return features


def test_load_weights_payload_reads_zip_checkpoint(tmp_path):
    path = tmp_path / "weights.pth"
    torch.save({"features.0.weight": torch.zeros(64, 3, 3, 3)}, path)
    assert zipfile.is_zipfile(path)
    loaded = losses._load_weights_payload(str(path))
    assert "features.0.weight" in loaded


def test_load_vgg16_features_accepts_state_wrapper_and_module_prefix(tmp_path, monkeypatch):
    fake_torchvision(monkeypatch)
    path = tmp_path / "vgg.pth"
    torch.save(
        {
            "state_dict": {
                "module.features.0.weight": torch.zeros(64, 3, 3, 3),
                "module.features.0.bias": torch.zeros(64),
            }
        },
        path,
    )
    module = losses.load_vgg16_features(str(path))
    assert isinstance(module, losses._VGGFeatures)
    outputs = module(torch.randn(1, 3, 8, 8))
    assert len(outputs) == 4
    assert outputs[0].shape == (1, 64, 8, 8)


def test_load_vgg16_features_accepts_clean_keys_without_prefix(tmp_path, monkeypatch):
    fake_torchvision(monkeypatch)
    path = tmp_path / "vgg.pth"
    torch.save(
        {
            "0.weight": torch.zeros(64, 3, 3, 3),
            "0.bias": torch.zeros(64),
        },
        path,
    )
    assert isinstance(losses.load_vgg16_features(str(path)), losses._VGGFeatures)


def test_load_vgg16_features_rejects_invalid_payloads(tmp_path, monkeypatch):
    fake_torchvision(monkeypatch)
    not_dict = tmp_path / "tensor.pth"
    torch.save(torch.zeros(1), not_dict)
    with pytest.raises(Exception) as info:
        losses.load_vgg16_features(str(not_dict))
    assert "does not contain a state dict" in str(info.value)

    garbage = tmp_path / "garbage.pth"
    garbage.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception) as info:
        losses.load_vgg16_features(str(garbage))
    assert "cannot load VGG16 weights" in str(info.value)

    missing = tmp_path / "missing.pth"
    torch.save({"features.1.weight": torch.zeros(1)}, missing)
    with pytest.raises(Exception) as info:
        losses.load_vgg16_features(str(missing))
    assert "no features.0 weights" in str(info.value)

    wrong_shape = tmp_path / "wrong.pth"
    torch.save(
        {
            "features.0.weight": torch.zeros(32, 3, 3, 3),
            "features.0.bias": torch.zeros(64),
        },
        wrong_shape,
    )
    with pytest.raises(Exception) as info:
        losses.load_vgg16_features(str(wrong_shape))
    assert "unexpected conv1_1 shape" in str(info.value)


def test_perceptual_loss_accepts_tensor_feature_output():
    class TensorFeatures(torch.nn.Module):
        def forward(self, x):
            return x

    module = losses.PerceptualLoss(weights_path="", device="cpu", features=TensorFeatures())
    value = module(torch.rand(1, 3, 4, 4), torch.rand(1, 3, 4, 4))
    assert value.item() >= 0


def test_loss_computer_compute_loss_matches_compute_with_matte_and_perceptual(monkeypatch):
    perceptual = losses.PerceptualLoss(weights_path="", device="cpu", features=FakeFeatures())
    loss = losses.LossComputer(
        domain="linear",
        symlog_b=0.18,
        matte_mask_out=[False, True],
        colour_mask_out=[True, False],
        perceptual=perceptual,
    )
    pred = torch.tensor([[[[1.0]], [[0.0]]]])
    target = torch.tensor([[[[0.0]], [[1.0]]]])
    total_loss = loss.compute_loss(pred, target)
    total, parts = loss.compute(pred, target)
    assert total_loss.item() == pytest.approx(total.item(), rel=1e-6)
    assert parts["perceptual"] > 0

    monkeypatch.setattr(losses, "L2_WEIGHT", 0.5)
    with_l2 = loss.compute_loss(pred, target)
    assert with_l2.item() > total_loss.item()


def test_loss_computer_without_matte_has_zero_dice():
    loss = losses.LossComputer(domain="linear", symlog_b=0.18, matte_mask_out=[False, False])
    pred = torch.zeros(1, 2, 2, 2)
    target = torch.ones(1, 2, 2, 2)
    total, parts = loss.compute(pred, target)
    assert parts["dice"] == 0.0
    assert total.item() == pytest.approx(1.0)
