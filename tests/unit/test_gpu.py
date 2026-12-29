import json

import pytest

from exocat import gpu
from exocat.data import shots
from exocat.errors import ConfigError

pytestmark = pytest.mark.unit


def test_global_config_defaults_to_all_available_gpus(tmp_path):
    assert gpu.load_enabled_gpus(tmp_path, [0, 1, 2]) == [0, 1, 2]
    assert gpu.load_enabled_gpus(tmp_path, []) == []


def test_global_config_save_load_and_intersection(tmp_path):
    saved = gpu.save_enabled_gpus(tmp_path, [2, 0], [0, 1, 2])
    assert saved == [0, 2]
    assert json.loads((tmp_path / ".exocat.json").read_text()) == {"enabled_gpus": [0, 2]}
    assert gpu.load_enabled_gpus(tmp_path, [0, 1, 2]) == [0, 2]
    assert gpu.load_enabled_gpus(tmp_path, [0, 1]) == [0]
    assert gpu.load_enabled_gpus(tmp_path, [1, 3]) == [1, 3]
    assert gpu.load_enabled_gpus(tmp_path, [1]) == [1]


def test_global_config_corrupt_or_invalid_falls_back_to_all(tmp_path):
    path = tmp_path / ".exocat.json"
    path.write_text("{oops")
    assert gpu.load_enabled_gpus(tmp_path, [0, 1]) == [0, 1]
    path.write_text("[]")
    assert gpu.load_enabled_gpus(tmp_path, [0, 1]) == [0, 1]
    path.write_text('{"enabled_gpus": "0"}')
    assert gpu.load_enabled_gpus(tmp_path, [0, 1]) == [0, 1]
    path.write_text('{"enabled_gpus": [0, true]}')
    assert gpu.load_enabled_gpus(tmp_path, [0, 1]) == [0, 1]
    path.write_text('{"enabled_gpus": []}')
    assert gpu.load_enabled_gpus(tmp_path, [0, 1]) == [0, 1]


def test_global_config_all_disabled_guard(tmp_path):
    with pytest.raises(ConfigError):
        gpu.save_enabled_gpus(tmp_path, [], [0, 1])
    with pytest.raises(ConfigError):
        gpu.save_enabled_gpus(tmp_path, [5], [0, 1])
    with pytest.raises(ConfigError):
        gpu.save_enabled_gpus(tmp_path, [0], [])
    gpu.save_enabled_gpus(tmp_path, [1], [0, 1])
    assert gpu.load_enabled_gpus(tmp_path, [0, 1]) == [1]


def test_toggle_gpu_keeps_at_least_one_enabled():
    assert gpu.toggle_gpu_enabled([0, 1], 0) == [1]
    assert gpu.toggle_gpu_enabled([1], 1) == [1]
    assert gpu.toggle_gpu_enabled([1], 0) == [0, 1]


def test_detect_cuda_gpus_reads_names_and_memory(monkeypatch):
    import torch

    class Props:
        def __init__(self, memory):
            self.total_memory = memory

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"GPU-{index}")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: Props((index + 1) * 8 * 10**9),
    )
    infos = gpu.detect_cuda_gpus()
    assert [(info.index, info.name, info.memory_gb) for info in infos] == [
        (0, "GPU-0", 8.0),
        (1, "GPU-1", 16.0),
    ]


def test_detect_cuda_gpus_when_unavailable(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert gpu.detect_cuda_gpus() == []


def test_hidden_global_config_is_not_a_dataset(tmp_path):
    (tmp_path / ".exocat.json").write_text('{"enabled_gpus": [0]}')
    (tmp_path / "shot01").mkdir()
    assert [path.name for path in shots.list_datasets(tmp_path)] == ["shot01"]


def test_device_label_shows_physical_gpu_for_cuda():
    assert gpu.device_label("cuda", 1) == "cuda:1"
    assert gpu.device_label("cuda", "auto") == "cuda"
    assert gpu.device_label("cuda:2", 1) == "cuda:2"
    assert gpu.device_label("mps", 1) == "mps"
    assert gpu.device_label("cpu", None) == "cpu"


def test_detect_cuda_gpus_handles_query_errors_and_bad_properties(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda index: (_ for _ in ()).throw(RuntimeError("query failed")),
    )
    infos = gpu.detect_cuda_gpus()
    assert len(infos) == 1
    assert infos[0].name == "CUDA GPU"
    assert infos[0].memory_gb == 0.0

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: (_ for _ in ()).throw(RuntimeError("driver error")),
    )
    assert gpu.detect_cuda_gpus() == []


def test_load_global_config_returns_saved_enabled_list(tmp_path):
    assert gpu.load_global_config(tmp_path).enabled_gpus == []
    gpu.save_enabled_gpus(tmp_path, [1], [0, 1])
    assert gpu.load_global_config(tmp_path).enabled_gpus == [1]


def test_read_raw_enabled_rejects_missing_and_non_list_entries(tmp_path):
    assert gpu._read_raw_enabled(tmp_path) is None
    (tmp_path / ".exocat.json").write_text('{"enabled_gpus": [true]}')
    assert gpu._read_raw_enabled(tmp_path) is None
