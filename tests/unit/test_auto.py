import pytest
import torch

from exocat.config import Settings
from exocat.errors import ConfigError
from exocat.models.wrapper import ModelSpec
from exocat.training import auto

pytestmark = pytest.mark.unit


def linear_probe(fixed, per):
    def measure(size, batch):
        if size not in fixed:
            return None
        return fixed[size] + per[size] * batch

    return measure


def test_auto_picks_l_when_batch_eight_fits():
    measure = linear_probe({"L": 1000, "M": 500, "S": 100}, {"L": 100, "M": 100, "S": 50})
    result = auto.resolve_auto(
        Settings(model_size="auto", batch_size="auto"),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=1800,
    )
    assert result.model_size == "L"
    assert result.batch_size == 8


def test_auto_picks_m_when_l_cannot_reach_eight():
    measure = linear_probe({"L": 1000, "M": 500, "S": 100}, {"L": 100, "M": 100, "S": 50})
    result = auto.resolve_auto(
        Settings(),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=1500,
    )
    assert result.model_size == "M"
    assert result.batch_size == 10


def test_auto_falls_back_to_s_when_m_cannot_reach_four():
    measure = linear_probe({"L": 1000, "M": 500, "S": 100}, {"L": 100, "M": 100, "S": 50})
    result = auto.resolve_auto(
        Settings(),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=600,
    )
    assert result.model_size == "S"
    assert result.batch_size == 10


def test_auto_batch_is_capped_at_32():
    measure = linear_probe({"L": 1, "M": 1, "S": 1}, {"L": 1, "M": 1, "S": 1})
    result = auto.resolve_auto(
        Settings(),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=10_000_000,
    )
    assert result.model_size == "L"
    assert result.batch_size == 32


def test_explicit_size_with_auto_batch_probes_only_that_size():
    calls = []

    def measure(size, batch):
        calls.append((size, batch))
        return 100 + 10 * batch

    result = auto.resolve_auto(
        Settings(model_size="S", batch_size="auto"),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=1000,
    )
    assert result.model_size == "S"
    assert result.batch_size == 32
    assert {size for size, _ in calls} == {"S"}


def test_explicit_size_and_batch_skip_probe():
    def measure(size, batch):
        raise AssertionError("probe should not be called")

    result = auto.resolve_auto(
        Settings(model_size="M", batch_size=4),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=1,
    )
    assert result.model_size == "M"
    assert result.batch_size == 4


def test_explicit_batch_with_auto_size_picks_largest_fitting_size():
    measure = linear_probe({"L": 1000, "M": 500, "S": 100}, {"L": 100, "M": 100, "S": 50})
    result = auto.resolve_auto(
        Settings(model_size="auto", batch_size=6),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=1400,
    )
    assert result.model_size == "M"
    assert result.batch_size == 6


def test_auto_falls_back_to_single_batch_when_nothing_fits():
    measure = linear_probe({}, {})
    result = auto.resolve_auto(
        Settings(),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=1,
    )
    assert result.model_size == "S"
    assert result.batch_size == 1


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory. Tried to allocate 1 GiB",
        "MPS backend out of memory (MPS allocated: 1 GB)",
        "OutOfMemoryError: HIP out of memory",
        "DefaultCPUAllocator: can't allocate memory",
    ],
)
def test_is_oom_error_detects_common_messages(message):
    assert auto.is_oom_error(RuntimeError(message)) is True


def test_is_oom_error_ignores_unrelated_errors():
    assert auto.is_oom_error(RuntimeError("shape mismatch")) is False


def test_reduce_batch_halves_and_never_below_one():
    assert auto.reduce_batch(8) == 4
    assert auto.reduce_batch(3) == 1
    assert auto.reduce_batch(1) == 1


def test_resolve_device_auto_returns_available_device():
    assert auto.resolve_device("auto") in {"cpu", "mps", "cuda"}
    assert auto.resolve_device("cpu") == "cpu"


def test_available_devices_reflects_host(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert auto.available_devices() == ["auto", "cpu"]
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert auto.available_devices() == ["auto", "cpu", "mps"]
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert auto.available_devices() == ["auto", "cpu", "cuda"]


def test_resolve_device_rejects_unavailable_device(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ConfigError):
        auto.resolve_device("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ConfigError):
        auto.resolve_device("mps")


def test_estimate_memory_grows_with_batch_crop_and_channels():
    base = auto.estimate_memory_bytes("S", 1, 3, 3, 64)
    assert auto.estimate_memory_bytes("S", 2, 3, 3, 64) > base
    assert auto.estimate_memory_bytes("S", 1, 3, 3, 128) > base
    assert auto.estimate_memory_bytes("S", 1, 6, 3, 64) >= base
    assert auto.estimate_memory_bytes("M", 1, 3, 3, 64) > base


@pytest.mark.parametrize("size", ["S", "M"])
def test_parameter_count_matches_built_model(size):
    spec = ModelSpec(size, 3, 4, [1.0] * 3, [1.0] * 4, False, [])
    model = spec.build()
    actual = sum(p.numel() for p in model.parameters())
    assert auto.parameter_count(size, 3, 4) == actual


def test_estimate_memory_has_fifteen_percent_headroom_formula():
    assert auto.HEADROOM == 0.85


def test_auto_batch_is_capped_by_dataset_pairs():
    measure = linear_probe({"L": 1, "M": 1, "S": 1}, {"L": 1, "M": 1, "S": 1})
    result = auto.resolve_auto(
        Settings(),
        cin=3,
        cout=4,
        crop=16,
        device="cpu",
        measure=measure,
        memory_budget=10_000_000,
        max_batch=7,
    )
    assert result.model_size == "M"
    assert result.batch_size == 7
