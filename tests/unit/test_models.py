import pytest
import torch

from exocat.models.sizes import SIZES, channels_for_size
from exocat.models.unet import UNetM, UNetS
from exocat.models.wrapper import ModelSpec, create_model

pytestmark = pytest.mark.unit


def test_size_table_matches_plan():
    assert SIZES["S"].levels == 4
    assert SIZES["S"].base_channels == 32
    assert SIZES["S"].channels == (32, 64, 128, 256)
    assert SIZES["S"].frame_multiple == 16
    assert SIZES["M"].levels == 5
    assert SIZES["M"].base_channels == 48
    assert SIZES["M"].channels == (48, 96, 192, 384, 768)
    assert SIZES["M"].frame_multiple == 32
    assert SIZES["L"].levels == 6
    assert SIZES["L"].base_channels == 64
    assert SIZES["L"].channels == (64, 128, 256, 512, 1024, 2048)
    assert SIZES["L"].frame_multiple == 64
    assert channels_for_size("M") == (48, 96, 192, 384, 768)


def zero_model(spec: ModelSpec):
    model = create_model(spec)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return model.eval()


def test_unet_s_forward_shape():
    net = UNetS(3, 4).eval()
    with torch.no_grad():
        out = net(torch.randn(2, 3, 16, 16))
    assert out.shape == (2, 4, 16, 16)


def test_unet_m_forward_shape():
    net = UNetM(4, 1).eval()
    with torch.no_grad():
        out = net(torch.randn(1, 4, 16, 16))
    assert out.shape == (1, 1, 16, 16)


def test_wrapper_zero_unet_residual_is_identity_and_handles_odd_sizes():
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=3,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[1.0, 1.0, 1.0],
        residual=True,
        residual_map=[0, 1, 2],
    )
    model = zero_model(spec)
    for shape in [(1, 3, 5, 7), (1, 3, 1, 1), (1, 3, 16, 16), (1, 3, 17, 9)]:
        x = torch.randn(*shape)
        with torch.no_grad():
            y = model(x)
        assert y.shape == x.shape
        assert torch.allclose(y, x, atol=1e-6)


def test_wrapper_bakes_norm_and_residual_channel_map():
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=3,
        norm_in=[2.0, 2.0, 2.0],
        norm_out=[0.5, 0.5, 0.5],
        residual=True,
        residual_map=[2, 1, 0],
    )
    model = zero_model(spec)
    x = torch.tensor([[[[1.0]], [[2.0]], [[3.0]]]], requires_grad=False).reshape(1, 3, 1, 1)
    with torch.no_grad():
        y = model(x)
    expected = (x * 2.0)[:, [2, 1, 0], :, :] / 0.5
    assert torch.allclose(y, expected)


def test_wrapper_residual_map_tolerates_float_buffer_dtype():
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=3,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[1.0, 1.0, 1.0],
        residual=True,
        residual_map=[2, 1, 0],
    )
    model = zero_model(spec)
    model.residual_map = model.residual_map.float()
    x = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        y = model(x)
    expected = x[:, [2, 1, 0], :, :]
    assert torch.allclose(y, expected)


def test_wrapper_direct_prediction_without_residual_returns_denormalised_network_output():
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=4,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[0.5, 0.5, 0.5, 0.5],
        residual=False,
        residual_map=[],
    )
    model = zero_model(spec)
    x = torch.randn(1, 3, 5, 5)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 4, 5, 5)
    assert torch.equal(y, torch.zeros_like(y))


def test_wrapper_output_dtype_matches_input_dtype_fp16_cpu():
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=3,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[1.0, 1.0, 1.0],
        residual=True,
        residual_map=[0, 1, 2],
    )
    model = create_model(spec).eval()
    x = torch.randn(1, 3, 4, 4, dtype=torch.float16)
    with torch.no_grad():
        y = model(x)
    assert y.dtype == torch.float16


def test_wrapper_output_dtype_matches_input_dtype_fp32():
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=3,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[1.0, 1.0, 1.0],
        residual=False,
        residual_map=[],
    )
    model = create_model(spec).eval()
    x = torch.randn(1, 3, 4, 4, dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    assert y.dtype == torch.float32
    assert y.shape == (1, 3, 4, 4)


def test_wrapper_validates_input_shape_and_channels():
    spec = ModelSpec("S", 3, 4, [1, 1, 1], [1, 1, 1, 1], False, [])
    model = create_model(spec).eval()
    with pytest.raises(ValueError):
        model(torch.randn(3, 4, 4))
    with pytest.raises(ValueError):
        model(torch.randn(1, 2, 4, 4))


def test_model_spec_roundtrip_and_build():
    spec = ModelSpec("M", 3, 3, [1.0, 1.0, 1.0], [0.1, 0.1, 0.2], True, [0, 1, 2])
    assert ModelSpec.from_dict(spec.to_dict()) == spec
    model = spec.build()
    assert model.frame_multiple == 32
    assert model.residual == 1
    assert model.cin == 3 and model.cout == 3


def test_create_model_rejects_unknown_size():
    with pytest.raises(ValueError):
        create_model(ModelSpec("X", 1, 1, [1.0], [1.0], False, []))


@pytest.mark.slow
def test_large_model_forward_shape():
    from exocat.models.unet import UNetL

    net = UNetL(2, 2).eval()
    with torch.no_grad():
        out = net(torch.randn(1, 2, 32, 32))
    assert out.shape == (1, 2, 32, 32)


def test_model_spec_validate_rejects_bad_lengths_and_maps():
    with pytest.raises(ValueError, match="norm_in length"):
        ModelSpec("S", 3, 3, [1.0, 1.0], [1.0, 1.0, 1.0], False, []).validate()
    with pytest.raises(ValueError, match="norm_out length"):
        ModelSpec("S", 3, 3, [1.0, 1.0, 1.0], [1.0, 1.0], False, []).validate()
    with pytest.raises(ValueError, match="residual_map length"):
        ModelSpec("S", 3, 3, [1.0] * 3, [1.0] * 3, True, [0, 1]).validate()
    with pytest.raises(ValueError, match="out-of-range"):
        ModelSpec("S", 3, 3, [1.0] * 3, [1.0] * 3, True, [0, 1, 5]).validate()
    with pytest.raises(ValueError, match="out-of-range"):
        ModelSpec("S", 3, 3, [1.0] * 3, [1.0] * 3, True, [-1, 1, 2]).validate()
    spec = ModelSpec.from_dict(
        {
            "size": "S",
            "cin": 3,
            "cout": 3,
            "norm_in": [1, 1, 1],
            "norm_out": [1, 1, 1],
            "residual": False,
        }
    )
    assert spec.residual_map == []


class StubUnet(torch.nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.cin = cin
        self.cout = cout

    def forward(self, x):
        return torch.zeros(x.shape[0], self.cout, x.shape[2], x.shape[3], dtype=x.dtype)


@pytest.mark.parametrize(
    ("size", "module_name", "residual", "residual_map", "norm_out"),
    [
        ("M", "UNetM", True, [1, 0, 1], [2.0, 2.0, 2.0]),
        ("L", "UNetL", False, [], [2.0, 2.0, 2.0]),
    ],
)
def test_wrapper_m_and_l_validate_inputs_pad_and_apply_residual(
    monkeypatch, size, module_name, residual, residual_map, norm_out
):
    from exocat.models import wrapper

    monkeypatch.setattr(wrapper, module_name, StubUnet)
    spec = ModelSpec(size, 3, 3, [1.0] * 3, norm_out, residual, residual_map)
    model = create_model(spec).eval()
    expected_multiple = 32 if size == "M" else 64
    assert model.frame_multiple == expected_multiple
    with pytest.raises(ValueError, match="4D"):
        model(torch.randn(3, 4, 4))
    with pytest.raises(ValueError, match="channel count mismatch"):
        model(torch.randn(1, 2, expected_multiple, expected_multiple))
    x = torch.ones(1, 3, 5, 7)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 5, 7)
    expected = x[:, residual_map, :, :] / 2.0 if residual else torch.zeros_like(x)
    assert torch.allclose(y, expected)
