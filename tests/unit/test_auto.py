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


def test_resolve_device_branches_with_mocked_hardware(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert auto.resolve_device("auto") == "mps"
    assert auto.resolve_device("mps") == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert auto.resolve_device("auto") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert auto.resolve_device("auto") == "cpu"
    with pytest.raises(ConfigError, match="unknown device"):
        auto.resolve_device("tpu")


def test_available_memory_bytes_covers_cpu_cuda_and_mps(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(auto.psutil, "virtual_memory", lambda: SimpleNamespace(available=10_000))
    assert auto.available_memory_bytes("cpu") == 10_000

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (4_000, 8_000))
    assert auto.available_memory_bytes("cuda") == 4_000

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 5_000, raising=False)
    assert auto.available_memory_bytes("mps") == 5_000
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 20_000, raising=False)
    assert auto.available_memory_bytes("mps") == 10_000

    def unavailable():
        raise RuntimeError("no recommendation")

    monkeypatch.setattr(torch.mps, "recommended_max_memory", unavailable, raising=False)
    assert auto.available_memory_bytes("mps") == 10_000


def test_measure_actual_uses_cpu_peak_and_translates_errors(monkeypatch):
    import torch

    class TinyModel(torch.nn.Module):
        def __init__(self, failure=None):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.failure = failure

        def forward_norm(self, x):
            if self.failure is not None:
                raise self.failure
            return x * self.weight

    state = {"model": TinyModel()}
    monkeypatch.setattr(auto.ModelSpec, "build", lambda spec: state["model"])
    monkeypatch.setattr(auto, "ModelSpec", auto.ModelSpec)
    peak = auto._measure_actual("S", 1, 2, 2, 4, "cpu")
    assert peak == 0

    state["model"] = TinyModel(RuntimeError("CUDA out of memory"))
    assert auto._measure_actual("S", 1, 2, 2, 4, "cpu") is None

    state["model"] = TinyModel(RuntimeError("unexpected shape"))
    with pytest.raises(RuntimeError, match="unexpected shape"):
        auto._measure_actual("S", 1, 2, 2, 4, "cpu")


def test_validate_on_device_fits_scales_halves_and_gives_up(monkeypatch):
    scripted = []

    def run_sequence(values, batch, budget):
        iterator = iter(values)
        calls = []

        def fake_measure(size, current_batch, cin, cout, crop, device):
            calls.append(current_batch)
            return next(iterator)

        monkeypatch.setattr(auto, "_measure_actual", fake_measure)
        result = auto._validate_on_device("S", batch, budget, 3, 3, 16, "cpu")
        scripted.append((result, calls))

    run_sequence([50], 4, 100)
    run_sequence([200, 50], 8, 100)
    run_sequence([None, 40], 8, 100)
    run_sequence([None], 1, 100)
    run_sequence([500], 1, 100)
    run_sequence([None, None, None, None], 16, 100)
    assert scripted[0] == ((4, 50), [4])
    assert scripted[1] == ((3, 50), [8, 3])
    assert scripted[2] == ((4, 40), [8, 4])
    assert scripted[3] == ((0, None), [1])
    assert scripted[4] == ((0, 500), [1])
    assert scripted[5] == ((0, None), [16, 8, 4, 2])


def test_resolve_auto_returns_measured_batch_and_peak(monkeypatch):
    monkeypatch.setattr(auto, "available_memory_bytes", lambda device: 1_000_000)
    monkeypatch.setattr(
        auto,
        "_candidate",
        lambda settings, probe, budget, max_batch=32: auto.AutoResult("M", 4, {"mode": "auto"}),
    )
    monkeypatch.setattr(auto, "_validate_on_device", lambda *args: (4, 12_345))
    result = auto.resolve_auto(
        Settings(model_size="M", batch_size="auto"),
        cin=3,
        cout=3,
        crop=16,
        device="mps",
    )
    assert result.model_size == "M"
    assert result.batch_size == 4
    assert result.probe["measured_peak_bytes"] == 12_345
    assert result.probe["memory_budget_bytes"] == 850_000


def test_resolve_auto_downgrades_size_when_measurement_misses_minimum(monkeypatch):
    monkeypatch.setattr(auto, "available_memory_bytes", lambda device: 1_000_000)
    seen = []
    validations = []

    def fake_candidate(settings, probe, budget, max_batch=32):
        seen.append(settings.model_size)
        if settings.model_size == "auto":
            return auto.AutoResult("L", 8, {"mode": "auto"})
        return auto.AutoResult("M", 4, {"mode": "auto"})

    def fake_validate(size, batch, budget, cin, cout, crop, device):
        validations.append((size, batch))
        if size == "L":
            return 1, 999
        return 4, 444

    monkeypatch.setattr(auto, "_candidate", fake_candidate)
    monkeypatch.setattr(auto, "_validate_on_device", fake_validate)
    result = auto.resolve_auto(
        Settings(model_size="auto", batch_size="auto"),
        cin=3,
        cout=3,
        crop=16,
        device="mps",
    )
    assert seen == ["auto", "M"]
    assert validations == [("L", 8), ("M", 4)]
    assert result.model_size == "M"
    assert result.batch_size == 4
    assert result.probe["measured_peak_bytes"] == 444


def test_resolve_auto_keeps_explicit_size_with_measured_small_batch(monkeypatch):
    monkeypatch.setattr(auto, "available_memory_bytes", lambda device: 1_000_000)
    monkeypatch.setattr(
        auto,
        "_candidate",
        lambda settings, probe, budget, max_batch=32: auto.AutoResult("M", 2, {"mode": "auto"}),
    )
    monkeypatch.setattr(auto, "_validate_on_device", lambda *args: (2, 100))
    result = auto.resolve_auto(
        Settings(model_size="M", batch_size="auto"),
        cin=3,
        cout=3,
        crop=16,
        device="mps",
    )
    assert result.model_size == "M"
    assert result.batch_size == 2
    assert result.probe["measured_peak_bytes"] == 100


def test_resolve_auto_uses_analytic_probe_when_no_measure_and_falls_back_defensively(monkeypatch):
    monkeypatch.setattr(auto, "available_memory_bytes", lambda device: 10_000)
    result = auto.resolve_auto(
        Settings(model_size="S", batch_size="auto"),
        cin=3,
        cout=3,
        crop=16,
        device="cpu",
        memory_budget=10**12,
    )
    assert result.model_size == "S"
    assert result.batch_size == 32
    assert result.probe["mode"] == "auto"

    monkeypatch.setattr(auto, "_candidate", lambda *args, **kwargs: None)
    fallback = auto.resolve_auto(
        Settings(model_size="auto", batch_size="auto"),
        cin=3,
        cout=3,
        crop=16,
        device="cpu",
        memory_budget=50_000,
    )
    assert fallback.model_size == "S"
    assert fallback.batch_size == 1
    assert fallback.probe["mode"] == "fallback"
    assert fallback.probe["memory_budget_bytes"] == 50_000
